//! Public prover for the indexed product. No committed witness table.
use super::*;

type RowFold = BTreeMap<DiagonalGroups, [F; MAX_GROUPS]>;

enum Products<'h, 'd> {
    Host(&'h [&'h [i32]]),
    Device(oboro_cuda::IndexedSession<'d>),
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
        if products.len() > MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * MAX_POSITIONS {
            return Err(invalid("extra indexed products"));
        }
        // Both folds must read the same slices, even for a custom AsRef.
        let products: Vec<_> = products.iter().map(AsRef::as_ref).collect();
        self.open_products(
            replies,
            Products::Host(&products),
            backend,
            source,
            successor_salts,
            limits,
        )
    }

    /// Open the exact same public frames while the raw products stay in HBM.
    pub fn prove_resident_indexed_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        products: oboro_cuda::IndexedSession<'_>,
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        self.open_products(
            replies,
            Products::Device(products),
            backend,
            source,
            successor_salts,
            limits,
        )
    }

    fn open_products(
        &self,
        replies: &[&[Cohort<'_>]],
        mut products: Products<'_, '_>,
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let limits = opening_limits(limits)?;
        let a = self.anchor;
        let started = profile::start();
        let host = match &products {
            Products::Host(slices) => Some(*slices),
            Products::Device(_) => None,
        };
        // Both paths decode the canonical frames and independently compute
        // their grouped middle coefficient after absorbing the entire batch.
        let (batch, _, partials) = self.indexed_batch(
            replies,
            &limits,
            |fold: &mut RowFold, p, lambda, s, members, limbs| {
                let Some(products) = host else { return Ok(()) };
                let d = s.width();
                let full = products
                    .get(p)
                    .filter(|v| v.len() == a.rows * d)
                    .ok_or_else(|| invalid("wrong indexed product shape"))?;
                let (folded, largest) = joint::fold_selected_rows(limbs, full, members, d);
                if largest as usize > 2 * a.k * 127 * 127 {
                    return Err(invalid("indexed product exceeds integer bound"));
                }
                let sum = fold.entry(s).or_insert([F::ZERO; MAX_GROUPS]);
                for (dst, v) in sum.iter_mut().zip(folded) {
                    *dst += lambda * v;
                }
                Ok(())
            },
        )?;
        if host.is_some_and(|p| batch.positions.len() != p.len()) {
            return Err(invalid("extra indexed products"));
        }
        let mut parts = partials.into_iter();
        let mut totals = parts.next().expect("nonempty session");
        for part in parts {
            for (s, values) in part {
                let sum = totals.entry(s).or_insert([F::ZERO; MAX_GROUPS]);
                for (dst, v) in sum.iter_mut().zip(values) {
                    *dst += v;
                }
            }
        }
        if let Products::Device(session) = &mut products {
            let folded = session.fold(&batch.alpha, a.k)?;
            totals = batch.merge_ranks(a, &folded)?;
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
            |_| batch.prove(a, products, q, backend),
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
    fn merge_ranks(&self, a: &Bf16ProjectionAnchor, folded: &[F]) -> Result<RowFold, OboroError> {
        let width = self
            .positions
            .iter()
            .map(|p| p.grid.len() + a.weight_grid.len() - 1)
            .max()
            .ok_or_else(|| invalid("missing indexed positions"))?;
        if folded.len() != self.positions.len() * 8 * width {
            return Err(invalid("wrong indexed rank fold size"));
        }
        let mut totals = RowFold::new();
        for (p, values) in self.positions.iter().zip(folded.chunks_exact(8 * width)) {
            if p.ids.len() > 8 || values[p.ids.len() * width..].iter().any(|&v| v != F::ZERO) {
                return Err(invalid("wrong indexed rank count"));
            }
            for (&id, row) in p.ids.iter().zip(values.chunks_exact(width)) {
                let s = self.schedules[id as usize];
                if row[s.width()..].iter().any(|&v| v != F::ZERO) {
                    return Err(invalid("nonzero indexed fold padding"));
                }
                let sum = totals.entry(s).or_insert([F::ZERO; MAX_GROUPS]);
                for (dst, &v) in sum.iter_mut().zip(&row[..s.width()]) {
                    *dst += p.lambda * v;
                }
            }
        }
        Ok(totals)
    }

    fn prove(
        mut self,
        a: &Bf16ProjectionAnchor,
        products: Products<'_, '_>,
        q: [F; COEFFICIENTS],
        backend: &dyn GpuKernelBackend,
    ) -> Result<(Prepared, Vec<F>), OboroError> {
        let mut message = Vec::with_capacity(self.word_count());
        message.extend(q);
        let mut check = self.start(&q)?;
        let z = powers(check.z, MAX_GROUPS);
        let n = 1 << self.rounds;
        let started = profile::start();
        let mut tables = Vec::new();
        let mut device = match products {
            Products::Device(session) => {
                let mut scales = vec![[F::ZERO; 8]; self.positions.len()];
                for (p, weights) in self.positions.iter().zip(&mut scales) {
                    for (&id, w) in p.ids.iter().zip(weights) {
                        *w = p.lambda * check.multipliers[id as usize];
                    }
                }
                Some(session.expand(&z, &scales)?)
            }
            Products::Host(products) => {
                self.host_pair(a, products, &z, &check, backend, &mut tables)?
            }
        };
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

    fn host_pair<'b>(
        &self,
        a: &Bf16ProjectionAnchor,
        products: &[&[i32]],
        z: &[F],
        check: &Product,
        backend: &'b dyn GpuKernelBackend,
        tables: &mut Vec<F>,
    ) -> Result<Option<Box<dyn oboro_cuda::QuadSession + 'b>>, OboroError> {
        let n = 1 << self.rounds;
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
            backend.indexed_quad_session(&self.alpha, z, &check.multipliers, &positions)?;
        if device.is_none() {
            *tables = table(2 * n)?;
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
            device = backend.quad_pair_session(tables)?;
        }
        Ok(device)
    }
}
