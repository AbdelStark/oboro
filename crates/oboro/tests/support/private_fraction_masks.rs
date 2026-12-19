use oboro::{
    core::{
        sample_uniform_ext, EntropySource, Ext16M31 as F, ExtensionField, OsCsprng, Redacted,
        WireLimits,
    },
    ir::bdt_gkr::{
        masked_root::{FractionRootBinding, MaskedRootResponse},
        CheckInstanceId, FractionRoot, PublicFractionSide, PublicRangeCheck,
    },
    pcs::{
        mask_prefix::MaskPrefixLayout, CircleFftPlan, MaskLedger, MaskPayload, SaltedMerkleTree512,
    },
    private_fraction_masks::{self as bridge, FractionMaskQueries},
    ArithmeticProfile, ObroHeader, RegimeFlags, Transcript512, M31,
};

#[test]
fn nc14_registered_fraction_mask_rejects_compensated_bridge_and_wrong_original_column() {
    let layout = MaskPrefixLayout::new(
        1,
        bridge::WIDTH_LOG.into(),
        bridge::DOMAIN_LOG.into(),
        0,
        1,
        bridge::DRAWS,
    )
    .unwrap();
    let mut rng = OsCsprng::new().unwrap();
    let mut ledger = MaskLedger::<F>::new(6);
    let mut slots = Vec::new();
    for _ in 0..8 {
        let mut row = vec![F::ZERO; layout.width()];
        for word in &mut row[..=layout.mask_len()] {
            *word = sample_uniform_ext(&mut rng).unwrap();
        }
        slots.push(ledger.register(0, MaskPayload::CoeffRow(row)));
    }
    let rows = Redacted::new(
        slots
            .iter()
            .map(|&s| ledger.consume_row_once(s, 6, 0).unwrap())
            .collect::<Vec<_>>(),
    );
    assert!(ledger.consume_row_once(slots[0], 6, 0).is_err());
    ledger.finalize_epoch().unwrap();
    let rows = rows.expose_secret();
    let domain = 1 << bridge::DOMAIN_LOG;
    let mut columns = Redacted::new(vec![vec![M31::ZERO; 8 * F::DEGREE]; domain]);
    let plan = CircleFftPlan::new(bridge::DOMAIN_LOG.into()).unwrap();
    let mut evals = Redacted::new(vec![F::ZERO; domain]);
    for (i, row) in rows.iter().enumerate() {
        plan.forward_eval_ext(row, evals.expose_secret_mut())
            .unwrap();
        for (c, &value) in columns
            .expose_secret_mut()
            .iter_mut()
            .zip(evals.expose_secret())
        {
            c[i * F::DEGREE..(i + 1) * F::DEGREE].copy_from_slice(&value.to_m31_limbs());
        }
    }
    let mut salts = vec![[0u8; 64]; domain];
    for salt in &mut salts {
        rng.fill_bytes(salt).unwrap();
    }
    let tree = SaltedMerkleTree512::build(bridge::SOURCE, columns.expose_secret(), salts).unwrap();
    let root = tree.root();
    let binding = FractionRootBinding {
        epoch: 6,
        partition: PublicRangeCheck {
            id: CheckInstanceId(23),
            start: 16,
            positions: 41,
            table_len: 41,
        },
        side: PublicFractionSide::Queries,
        ordered_source: [0x42; 64],
        mask_source: bridge::source_digest::<F>(&root),
    };
    let cell = |i: usize| rows[i][layout.mask_len()];
    let pair = |n, d| FractionRoot {
        numerator: n,
        denominator: d,
    };
    let plus = |a: FractionRoot<F>, b: FractionRoot<F>, g: F| {
        pair(
            a.numerator + g * b.numerator,
            a.denominator + g * b.denominator,
        )
    };
    let bilinear = |a: FractionRoot<F>, b: FractionRoot<F>, eta: F| {
        a.numerator * b.denominator
            + a.denominator * b.numerator
            + eta * a.denominator * b.denominator
    };
    let l = pair(F::from_i64(2), F::from_i64(3));
    let r = pair(F::from_i64(5), F::from_i64(7));
    let t = pair(cell(0), cell(1));
    let u = pair(cell(2), cell(3));
    let v = pair(cell(4), cell(5));
    let parent = plus(pair(F::from_i64(29), F::from_i64(21)), t, F::ONE);
    let pending = |forged: bool| {
        let mut tr = Transcript512::new(b"nc14-physical-fraction-mask-bridge");
        let hdr = ObroHeader::new(
            ArithmeticProfile::ExactCqis16M31Td,
            RegimeFlags::default_zk_cached(),
            0,
        );
        tr.absorb_wire_header(&hdr.encode()).unwrap();
        let initial = binding.bind(tr, parent).unwrap();
        let eta = initial.eta();
        let corrections = [
            bilinear(l, v, eta) + bilinear(u, r, eta) - cell(6),
            bilinear(u, v, eta) - cell(7),
        ];
        let challenge = initial.bind_corrections(corrections).unwrap();
        let g = challenge.slope();
        let x = plus(l, u, g);
        let y = plus(r, v, g);
        let mask = -cell(0) - eta * cell(1) + g * (cell(6) + g * cell(7));
        let response = if forged {
            // Increasing the sum by one on both sides preserves the bare arithmetic gate.
            MaskedRootResponse {
                left: pair(bilinear(x, y, eta) + F::ONE, F::ZERO),
                right: pair(F::ZERO, F::ONE),
                parent_mask: mask + F::ONE,
            }
        } else {
            MaskedRootResponse {
                left: x,
                right: y,
                parent_mask: mask,
            }
        };
        challenge.check(response).unwrap()
    };
    let honest = pending(false);
    let eta = honest.claims().eta;
    let g = honest.claims().slope;
    let mixed: Vec<_> = (0..layout.width())
        .map(|i| -rows[0][i] - eta * rows[1][i] + g * (rows[6][i] + g * rows[7][i]))
        .collect();
    let limits = WireLimits::default();
    let queries = FractionMaskQueries::prepare(honest, root, &mixed, &limits).unwrap();
    assert_eq!(queries.indices().len(), bridge::DRAWS);
    let open = |indices: &[usize]| {
        tree.open_q44(bridge::CAP, indices, columns.expose_secret())
            .unwrap()
    };
    let genuine = open(queries.indices());
    let indices = queries.indices().to_vec();
    let checked = queries.verify(&genuine).unwrap();
    couple_physical_fields(&indices, checked.claims(), rows, &mixed, layout);
    assert_eq!(checked.distinct_columns(), genuine.opened_columns.len());
    assert_eq!(
        checked.claims().response.parent_mask,
        mixed[layout.mask_len()]
    );
    assert!(FractionMaskQueries::prepare(pending(true), root, &mixed, &limits).is_err());
    assert!(FractionMaskQueries::prepare(pending(false), [0; 64], &mixed, &limits).is_err());
    let mut forged = mixed.clone();
    forged[0] += F::ONE; // Every Circle evaluation changes.
    let wrong = FractionMaskQueries::prepare(pending(false), root, &forged, &limits).unwrap();
    let original_columns = open(wrong.indices());
    assert!(wrong.verify(&original_columns).is_err());
    let mut displaced = genuine.clone();
    displaced.opened_columns[0][2 * F::DEGREE] += M31::ONE;
    assert!(
        FractionMaskQueries::prepare(pending(false), root, &mixed, &limits)
            .unwrap()
            .verify(&displaced)
            .is_err()
    );
    let tight = WireLimits {
        max_obp_bytes: 64
            + mixed.len() * F::WIRE_BYTES
            + genuine.structural_bytes(&limits).unwrap()
            - 1,
        ..limits
    };
    assert!(
        FractionMaskQueries::prepare(pending(false), root, &mixed, &tight)
            .unwrap()
            .verify(&genuine)
            .is_err()
    );
}

/// Complete the observed index set to the full 181-column lifetime budget.
/// Solve once for the prefix whose evaluation equals the logical basis
/// function. Every role uses the same solution scaled by its logical change.
fn prefix_for_message(queries: &[usize], layout: MaskPrefixLayout) -> Vec<M31> {
    let n = layout.mask_len();
    let domain = 1 << layout.log_domain();
    let mut indices: std::collections::BTreeSet<_> = queries.iter().copied().collect();
    for q in 0..domain {
        if indices.len() == n {
            break;
        }
        indices.insert(q);
    }
    assert_eq!(indices.len(), n);
    let mut a = vec![vec![M31::ZERO; n + 1]; n];
    let fft = CircleFftPlan::new(layout.log_domain()).unwrap();
    let mut basis = vec![M31::ZERO; layout.width()];
    let mut evaluations = vec![M31::ZERO; domain];
    for j in 0..=n {
        basis[j] = M31::ONE;
        fft.forward_eval_m31(&basis, &mut evaluations).unwrap();
        for (row, &q) in a.iter_mut().zip(&indices) {
            row[j] = evaluations[q];
        }
        basis[j] = M31::ZERO;
    }
    for i in 0..n {
        let pivot = (i..n)
            .find(|&j| a[j][i] != M31::ZERO)
            .expect("full rank on the observed and completion columns");
        a.swap(i, pivot);
        let inv = a[i][i].inv().unwrap();
        for value in &mut a[i][i..] {
            *value *= inv;
        }
        let (top, bottom) = a.split_at_mut(i + 1);
        for row in bottom {
            let coefficient = row[i];
            for (dst, &src) in row[i..].iter_mut().zip(&top[i][i..]) {
                *dst -= coefficient * src;
            }
        }
    }
    let mut result = vec![M31::ZERO; n];
    for i in (0..n).rev() {
        let already = a[i][i + 1..n]
            .iter()
            .zip(&result[i + 1..])
            .fold(M31::ZERO, |s, (&coef, &x)| s + coef * x);
        result[i] = a[i][n] - already;
    }
    result
}

fn couple_physical_fields(
    queries: &[usize],
    claims: &oboro::ir::bdt_gkr::masked_root::RootOpeningClaims<F>,
    rows: &[Vec<F>],
    mixed: &[F],
    layout: MaskPrefixLayout,
) {
    // Retain the realized field challenges, independently of any new salted root.
    let eta = claims.eta;
    let g = claims.slope;
    let inverse = g.inv().unwrap();
    let [e1, e2] = claims.corrections;
    let left = FractionRoot {
        numerator: F::from_i64(6),
        denominator: F::from_i64(4),
    };
    let right = FractionRoot {
        numerator: F::from_i64(9),
        denominator: F::from_i64(-2),
    };
    let bilinear = |x: FractionRoot<F>, y: FractionRoot<F>| {
        x.numerator * y.denominator
            + x.denominator * y.numerator
            + eta * x.denominator * y.denominator
    };
    let pad = |x: FractionRoot<F>, y: FractionRoot<F>| FractionRoot {
        numerator: (x.numerator - y.numerator) * inverse,
        denominator: (x.denominator - y.denominator) * inverse,
    };
    let u = pad(claims.response.left, left);
    let v = pad(claims.response.right, right);
    let logical = [
        claims.blinded_parent.numerator - F::from_i64(24),
        claims.blinded_parent.denominator - F::from_i64(-8),
        u.numerator,
        u.denominator,
        v.numerator,
        v.denominator,
        bilinear(left, v) + bilinear(u, right) - e1,
        bilinear(u, v) - e2,
    ];
    let prefix = prefix_for_message(queries, layout);
    let mut translated = Redacted::new(rows.to_vec());
    let fft = CircleFftPlan::new(layout.log_domain()).unwrap();
    let mut original = Redacted::new(vec![F::ZERO; 1 << layout.log_domain()]);
    let mut changed = Redacted::new(vec![F::ZERO; 1 << layout.log_domain()]);
    for ((before, after), value) in rows.iter().zip(translated.expose_secret_mut()).zip(logical) {
        let difference = before[layout.mask_len()] - value;
        for (word, &coefficient) in after.iter_mut().zip(&prefix) {
            *word += difference.scale_m31(coefficient);
        }
        after[layout.mask_len()] = value;
        fft.forward_eval_ext(before, original.expose_secret_mut())
            .unwrap();
        fft.forward_eval_ext(after, changed.expose_secret_mut())
            .unwrap();
        assert!(queries
            .iter()
            .all(|&q| original.expose_secret()[q] == changed.expose_secret()[q]));
    }
    let translated = translated.expose_secret();
    for (i, &word) in mixed.iter().enumerate() {
        assert_eq!(
            word,
            -translated[0][i] - eta * translated[1][i]
                + g * (translated[6][i] + g * translated[7][i])
        );
    }
}
