//! Public prover for the indexed product. No committed witness table.
use super::*;

#[derive(Default)]
struct RowFold {
    totals: BTreeMap<DiagonalGroups, [F; MAX_GROUPS]>,
    rows: Vec<i32>,
}

impl RegisteredTile<'_> {
    /// Open all cohorts in order. Supply one complete row-major diagonal
    /// matrix per position, in reply, cohort and then position order.
    /// Each matrix may borrow its range of a larger product panel.
    pub fn prove_indexed_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        products: &[impl AsRef<[i32]>],
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let limits = opening_limits(limits)?;
        let a = self.anchor;
        // First fold rows with a common mask. The degree-28 convolution
        // then runs once per schedule, independently of the tile height.
        let started = profile::start();
        if products.len() > MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * MAX_POSITIONS {
            return Err(invalid("extra indexed products"));
        }
        // Both folds must read the same slices, even for a custom AsRef.
        let products: Vec<_> = products.iter().map(AsRef::as_ref).collect();
        let (batch, _, partials) = self.indexed_batch(
            replies,
            &limits,
            |fold: &mut RowFold, p, lambda, s, members, weights| {
                let RowFold { totals, rows } = fold;
                let d = s.width();
                let full = products
                    .get(p)
                    .filter(|v| v.len() == a.rows * d)
                    .ok_or_else(|| invalid("wrong indexed product shape"))?;
                rows.clear();
                for &o in members {
                    rows.extend_from_slice(&full[o * d..(o + 1) * d]);
                }
                if rows
                    .iter()
                    .any(|v| v.unsigned_abs() as usize > 2 * a.k * 127 * 127)
                {
                    return Err(invalid("indexed product exceeds integer bound"));
                }
                let (folded, _) = joint::fold_rows_with_max(weights, rows, d);
                let sum = totals.entry(s).or_insert([F::ZERO; MAX_GROUPS]);
                for (dst, v) in sum.iter_mut().zip(folded) {
                    *dst += lambda * v;
                }
                Ok(())
            },
        )?;
        if batch.positions.len() != products.len() {
            return Err(invalid("extra indexed products"));
        }
        let mut parts = partials.into_iter();
        let mut totals = parts.next().expect("nonempty session").totals;
        for part in parts {
            for (s, values) in part.totals {
                let sum = totals.entry(s).or_insert([F::ZERO; MAX_GROUPS]);
                for (dst, v) in sum.iter_mut().zip(values) {
                    *dst += v;
                }
            }
        }
        let mut q = [F::ZERO; COEFFICIENTS];
        for (s, sum) in totals {
            let mask = batch.mask(s);
            for (i, &v) in sum[..s.width()].iter().enumerate() {
                for (j, &m) in mask.iter().enumerate() {
                    q[i + j] += v * m;
                }
            }
        }
        profile::add(profile::ROW_FOLD, started);
        source.open(
            a,
            backend,
            successor_salts,
            &limits,
            (OPENING, batch.word_count()),
            |_| batch.prove(a, &products, q, backend),
        )
    }
}

fn table(n: usize) -> Result<Vec<F>, OboroError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| invalid("indexed product allocation failed"))?;
    out.resize(n, F::ZERO);
    Ok(out)
}

impl Batch<'_> {
    fn prove(
        mut self,
        a: &Bf16ProjectionAnchor,
        products: &[&[i32]],
        q: [F; COEFFICIENTS],
        backend: &dyn GpuKernelBackend,
    ) -> Result<(Prepared, Vec<F>), OboroError> {
        let mut message = Vec::with_capacity(self.word_count());
        message.extend(q);
        let mut check = self.start(&q)?;
        let z = powers(check.z, MAX_GROUPS);
        let n = 1 << self.rounds;
        let started = profile::start();
        let positions: Vec<_> = self
            .positions
            .iter()
            .zip(products)
            .map(|(p, full)| oboro_cuda::IndexedQuadPosition {
                ranks: &p.ranks,
                ids: &p.ids,
                lambda: p.lambda,
                products: full,
            })
            .collect();
        let mut device =
            backend.indexed_quad_session(&self.alpha, &z, &check.multipliers, &positions)?;
        let mut tables = Vec::new();
        if device.is_none() {
            tables = table(2 * n)?;
            let (left, right) = tables.split_at_mut(n);
            let mut digits = [M31::ZERO; MAX_GROUPS];
            let mut scaled = Vec::new();
            let mut values = Vec::with_capacity(a.rows);
            for (p, (position, full)) in self.positions.iter().zip(products).enumerate() {
                let d = position.grid.len() + a.weight_grid.len() - 1;
                let start = p * self.alpha.len();
                scaled.clear();
                scaled.extend(
                    position
                        .ids
                        .iter()
                        .map(|&id| position.lambda * check.multipliers[id as usize]),
                );
                values.clear();
                values.extend(position.ranks.iter().map(|&rank| scaled[rank as usize]));
                F::mul_slices_into(
                    &self.alpha[..a.rows],
                    &values,
                    &mut left[start..start + a.rows],
                );
                for (out, row) in right[start..start + a.rows]
                    .iter_mut()
                    .zip(full.chunks_exact(d))
                {
                    for (v, &x) in digits.iter_mut().zip(row) {
                        *v = M31::from_i64(i64::from(x));
                    }
                    *out = F::scale_dot_m31(&z[..d], &digits[..d]);
                }
            }
            device = backend.quad_pair_session(&tables)?;
        }
        let mut len = n;
        for _ in 0..self.rounds {
            let pair = if let Some(gpu) = &mut device {
                let pairs = gpu.round(check.point.last().copied())?;
                let [pair] = pairs.as_slice() else {
                    return Err(invalid("wrong indexed round count"));
                };
                *pair
            } else {
                F::quad_round_interleaved_sum(&tables[..len], &tables[n..n + len])
            };
            message.extend(pair);
            let r = self.advance(&mut check, pair)?;
            if device.is_none() {
                for start in [0, n] {
                    F::fold_interleaved_pairs_in_place(&mut tables[start..start + len], r);
                }
                len /= 2;
            }
        }
        let terminal = if let Some(mut gpu) = device {
            let last = check
                .point
                .last()
                .ok_or_else(|| invalid("no indexed rounds"))?;
            let terminals = gpu.terminals(*last)?;
            let [terminal] = terminals.as_slice() else {
                return Err(invalid("wrong indexed terminal count"));
            };
            *terminal
        } else {
            tables[n]
        };
        profile::add(profile::ROUNDING_PROOF, started);
        message.push(terminal);
        drop(tables);
        Ok((self.finish(a, check, terminal)?, message))
    }
}
