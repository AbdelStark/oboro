//! Public prover for the indexed product. No committed witness table.
use super::*;
use oboro_cuda::INDEXED_RANKS;

type RowFold = BTreeMap<DiagonalGroups, [F; MAX_GROUPS]>;

enum Products<'h, 'd> {
    Host(&'h [&'h [i32]]),
    Device(oboro_cuda::IndexedSession<'d>, &'h [u8]),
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
        let limits = opening_limits(limits)?;
        let a = self.anchor;
        let started = profile::start();
        let (batch, _, partials) = self.indexed_batch(
            replies,
            &limits,
            None,
            |fold: &mut RowFold, p, lambda, s, members, limbs| {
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
        if batch.positions.len() != products.len() {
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
        profile::add(profile::ROW_FOLD, started);
        self.open_products(
            (batch, totals),
            (Products::Host(&products), || {}),
            backend,
            source,
            successor_salts,
            &limits,
        )
    }

    fn open_products(
        &self,
        (batch, totals): (Batch<'_>, RowFold),
        (products, released): (Products<'_, '_>, impl FnOnce()),
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let started = profile::start();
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
            self.anchor,
            backend,
            successor_salts,
            limits,
            (OPENING, batch.word_count()),
            |_| batch.prove(self.anchor, products, q, backend, released),
        )
    }
}

impl RetainedIndexed<'_, '_> {
    /// Share the immutable OBIC frames with a writer while the opening runs.
    pub fn frames(&self) -> &std::sync::Arc<[Vec<u8>]> {
        &self.frames
    }

    /// Bind exactly these owned frames and open their retained products.
    pub fn prove(
        self,
        groups: &[usize],
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<Vec<u8>, OboroError> {
        self.prove_releasing(groups, backend, source, successor_salts, || {})
    }

    /// Signal that the product tables are gone. The opening can still fail.
    pub fn prove_releasing(
        mut self,
        groups: &[usize],
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        released: impl FnOnce(),
    ) -> Result<Vec<u8>, OboroError> {
        let started = profile::start();
        let cohorts = self
            .inputs
            .iter()
            .zip(self.frames.iter())
            .map(|(&(context, activations), frame)| Cohort {
                context,
                activations,
                frame,
            })
            .collect::<Vec<_>>();
        let replies = Cohort::split_replies(&cohorts, groups)?;
        // No frames or positions can be supplied between absorption and folding.
        let (mut batch, bound) = profile::timed(profile::BIND_DRAWS, || {
            self.tile
                .indexed_challenges(&replies, &self.limits, Some(&self.digests))
        })?;
        let mut lambdas = bound.into_iter().flat_map(|b| b.positions);
        for p in &mut self.positions {
            p.lambda = lambdas
                .next()
                .ok_or_else(|| invalid("missing indexed coefficient"))?;
        }
        if lambdas.next().is_some() {
            return Err(invalid("extra indexed coefficient"));
        }
        batch.positions = self.positions;
        batch.schedules = self.schedules.entries;
        let a = self.tile.anchor;
        let folded = profile::timed(profile::RANK_FOLD, || self.session.fold(&batch.alpha, a.k))?;
        let totals = profile::timed(profile::MERGE_RANKS, || batch.merge_ranks(a, &folded))?;
        profile::add(profile::ROW_FOLD, started);
        self.tile.open_products(
            (batch, totals),
            (Products::Device(self.session, self.lanes), released),
            backend,
            source,
            successor_salts,
            &self.limits,
        )
    }
}

// The last lane corrects the bias in the original integer contraction.
// The signed GEMV inverts the bias itself and must not read that lane.
fn folded_input(
    backend: &dyn GpuKernelBackend,
    lanes: &[u8],
    k: usize,
    inputs: &[Activation<'_>],
    powers: &[F],
) -> Result<Vec<F>, OboroError> {
    let digits: usize = inputs.iter().map(|(_, _, grid)| grid.len()).sum();
    if digits > oboro_cuda::MAX_SAFE_INT32_K {
        return cpu_input(k, inputs, powers);
    }
    let started = profile::start();
    let stride = k.next_power_of_two();
    if lanes.len() != (digits + 1) * stride {
        return Err(invalid("wrong indexed terminal lane count"));
    }
    let mut scalars = Vec::with_capacity(digits);
    for &(coeff, _, grid) in inputs {
        scalars.extend(powers[..grid.len()].iter().map(|&z| coeff * z));
    }
    let input =
        backend.tensor_core_split_gemv_ext16_biased(&scalars, &lanes[..digits * stride], stride)?;
    if input.len() != stride || input[k..].iter().any(|&v| v != F::ZERO) {
        return Err(invalid("wrong indexed terminal input padding"));
    }
    profile::add(profile::ACTIVATION_FOLD, started);
    Ok(input)
}

fn table(n: usize) -> Result<Vec<F>, OboroError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| invalid("indexed product allocation failed"))?;
    out.resize(n, F::ZERO);
    Ok(out)
}

impl Batch<'_> {
    fn merge_ranks(
        &mut self,
        a: &Bf16ProjectionAnchor,
        folded: &[F],
    ) -> Result<RowFold, OboroError> {
        let width = self
            .positions
            .iter()
            .map(|p| p.grid.len() + a.weight_grid.len() - 1)
            .max()
            .ok_or_else(|| invalid("missing indexed positions"))?;
        let stride = (INDEXED_RANKS + 1) * width;
        if folded.len() != self.positions.len() * stride {
            return Err(invalid("wrong indexed rank fold size"));
        }
        let mut totals = RowFold::new();
        for (p, values) in self.positions.iter().zip(folded.chunks_exact(stride)) {
            let (values, claims) = values.split_at(INDEXED_RANKS * width);
            let d = p.grid.len() + a.weight_grid.len() - 1;
            if claims[d..].iter().any(|&x| x != F::ZERO) {
                return Err(invalid("nonzero indexed claim padding"));
            }
            self.middle += p.lambda * F::dot(&self.gamma[..d], &claims[..d]);
            if p.ids.len() > INDEXED_RANKS
                || values[p.ids.len() * width..].iter().any(|&v| v != F::ZERO)
            {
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
        released: impl FnOnce(),
    ) -> Result<(Prepared, Vec<F>), OboroError> {
        let mut message = Vec::with_capacity(self.word_count());
        message.extend(q);
        let mut check = self.start(&q)?;
        let z = powers(check.z, MAX_GROUPS);
        let n = 1 << self.rounds;
        let started = profile::start();
        let mut tables = Vec::new();
        let mut lanes = None;
        let setup_clock = profile::start();
        let mut device = match products {
            Products::Device(session, packed) => {
                lanes = Some(packed);
                let mut scales = vec![[F::ZERO; INDEXED_RANKS]; self.positions.len()];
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
        profile::add(profile::EXPAND, setup_clock);
        let rounds = profile::start();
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
        profile::add(profile::ROUNDS, rounds);
        let read = profile::start();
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
        profile::add(profile::TERMINAL_READ, read);
        profile::add(profile::ROUNDING_PROOF, started);
        message.push(terminal);
        drop(tables);
        released();
        let shape = profile::start();
        let prepared = self.finish(a, check, terminal, |k, inputs, powers| match lanes {
            Some(data) => folded_input(backend, data, k, inputs, powers),
            None => cpu_input(k, inputs, powers),
        })?;
        profile::add(profile::TERMINAL_SHAPE, shape);
        Ok((prepared, message))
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

#[test]
fn signed_terminal_matches_ragged_bf16_and_rejects_bad_padding() {
    use oboro_cuda::CpuReferenceGpuBackend;
    use oboro_ir::native_fp::input_slices::IndexedInputs;

    let x = [
        [0x4480, 0x3f80, 0xbf80, 0, 0x8000],
        [0xc001, 0, 0x3583, 0x3882, 0xb98f],
        [0, 0, 0, 0, 0],
    ];
    let data = IndexedInputs::pack(&x.each_ref().map(|r| r.as_slice())).unwrap();
    let z = F::from_m31_limbs(core::array::from_fn(|i| M31::from_i64(i as i64 - 9)));
    let p = powers(z, MAX_GROUPS);
    let inputs =
        core::array::from_fn::<_, 3, _>(|i| (p[i + 1], x[i].as_slice(), data.rows()[i].grid()));
    let fold = |lanes: &[u8]| folded_input(&CpuReferenceGpuBackend, lanes, 5, &inputs, &p);
    let expected = cpu_input(5, &inputs, &p).unwrap();
    assert_eq!(fold(data.lanes()).unwrap(), expected);
    let mut lanes = data.lanes().to_vec();
    assert!(fold(&lanes[..lanes.len() - 8]).is_err());
    lanes[5] = 0;
    assert!(fold(&lanes).is_err());
}
