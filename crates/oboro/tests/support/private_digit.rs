//! All coefficients, masks and commitments in this wire fixture are synthetic public data.
use super::private_v2::manifest_inputs;
use oboro::core::{
    sha512,
    wire::{IoDescriptors, PrivateInferenceInputV2},
    ArithmeticProfile, ChallengePhase, Ext12M31, Ext16M31, ExtensionField, TranscriptError,
    WireLimits,
};
use oboro::pcs::wire::{
    begin_private_lookup_roots_v2,
    sections::{Phase1Roots, Phase2Roots},
    ObmCertificate, ObmDecodeMode,
};
use oboro::verifier::{
    PrivateDigitProjectionV2, PrivateLookupCountsV2, PrivateLookupPlanV2,
    PrivateSingleDigitVerifierV2, VerifyError,
};

fn enc<F: ExtensionField>(x: F) -> Vec<u8> {
    let mut bytes = Vec::new();
    x.write_le_bytes(&mut bytes);
    bytes
}
fn word(x: u32) -> Vec<u8> {
    x.to_le_bytes().to_vec()
}

struct Fixture<F> {
    transcript: oboro::core::Transcript512,
    expected: PrivateInferenceInputV2,
    manifest: Vec<u8>,
    gate: PrivateDigitProjectionV2,
    lookup: PrivateLookupPlanV2,
    sections: [Vec<u8>; 3],
    iop: Vec<u8>,
    coins: Vec<F>,
    digits: Vec<F>,
    weight: F,
    stele_ood: F,
}

impl<F: ExtensionField> Fixture<F> {
    fn verifier(
        &self,
        gate: PrivateDigitProjectionV2,
        limits: &WireLimits,
    ) -> Result<PrivateSingleDigitVerifierV2<'_>, VerifyError> {
        PrivateSingleDigitVerifierV2::from_verifier_manifest(
            &self.expected,
            &self.manifest,
            self.expected.statement.ir_static_digest,
            gate,
            limits,
        )
    }
    fn artifact(&self, iop: &[u8]) -> Vec<u8> {
        let sections: [&[u8]; 5] = [
            &self.sections[0],
            &self.sections[1],
            &self.sections[2],
            iop,
            &[19],
        ];
        let size: usize = sections.iter().map(|s| 8 + s.len()).sum();
        let mut bytes = self.expected.header(size as u64).encode().to_vec();
        for (i, s) in sections.into_iter().enumerate() {
            bytes.extend([i as u8, 0, 0, 0]);
            bytes.extend(word(s.len() as u32));
            bytes.extend(s);
        }
        bytes
    }
}

// Evaluate a nonconstant affine activation digit and weight on the multilinear
// extension of an integer address. The low input coordinate is bit zero.
fn address<F: ExtensionField>(r: &[F]) -> F {
    r.iter().rev().fold(F::ZERO, |s, &x| s + s + x)
}
fn digit<F: ExtensionField>(g: usize, t: F, k: F) -> F {
    F::from_i64(g as i64 + 1) * (t + k) + F::from_i64(3 * g as i64 + 5)
}
fn weight<F: ExtensionField>(j: F, k: F) -> F {
    F::from_i64(5) * j - F::from_i64(2) * k
}
fn sum<F: ExtensionField>(values: impl IntoIterator<Item = F>) -> F {
    values.into_iter().fold(F::ZERO, |a, b| a + b)
}
fn digit_mask<F: ExtensionField>(g: usize) -> F {
    F::from_i64(3 + g as i64)
}
fn digit_y_slope<F: ExtensionField>(g: usize) -> F {
    F::from_i64(9 + 2 * g as i64)
}

fn fixture<F: ExtensionField>(groups: u8) -> Fixture<F> {
    fixture_with_model(groups, |_| {})
}

fn fixture_with_model<F: ExtensionField>(
    groups: u8,
    configure: impl FnOnce(&mut ObmCertificate),
) -> Fixture<F> {
    fixture_with_witness(groups, None, configure)
}

fn fixture_with_witness<F: ExtensionField>(
    groups: u8,
    witness: Option<([u8; 64], i64)>,
    configure: impl FnOnce(&mut ObmCertificate),
) -> Fixture<F> {
    fixture_with_sources(groups, witness, None, configure)
}

fn fixture_with_sources<F: ExtensionField>(
    groups: u8,
    witness: Option<([u8; 64], i64)>,
    token: Option<([u8; 64], oboro::core::wire::PrivateRequestIo)>,
    configure: impl FnOnce(&mut ObmCertificate),
) -> Fixture<F> {
    fixture_with_epoch(groups, witness, token, None, false, configure)
}
fn fixture_with_epoch<F: ExtensionField>(
    groups: u8,
    witness: Option<([u8; 64], i64)>,
    token: Option<([u8; 64], oboro::core::wire::PrivateRequestIo)>,
    epoch: Option<u64>,
    zero_digits: bool,
    configure: impl FnOnce(&mut ObmCertificate),
) -> Fixture<F> {
    let (mut expected, base) = manifest_inputs();
    if let Some(e) = epoch {
        expected.statement.e_epoch = e;
    }
    let digit_value = |g, t, k| if zero_digits { F::ZERO } else { digit(g, t, k) };
    let digit_slope = |g| {
        if zero_digits {
            F::ZERO
        } else {
            digit_y_slope(g)
        }
    };
    let mut model = ObmCertificate::from_obm_bytes(base, ObmDecodeMode::VerifierOnly).unwrap();
    model.profile = if F::DEGREE == 12 {
        ArithmeticProfile::ExactCqis12M31WorldB
    } else {
        ArithmeticProfile::ExactCqis16M31Td
    };
    model.blueprint.ir_static_digest = sha512(b"synthetic packed-j-low/k singleton gate schedule");
    model.blueprint.uniform_log_cols_m0 = 6;
    model.blueprint.num_sources = 2;
    model.sources[0].rows_data = 8;
    model.sources[0].cols_msg = 16;
    model.sources[0].rows_mask = (model.blueprint.epochs_p + 1) * F::DEGREE as u32;
    let mut other = model.sources[0].clone();
    other.source_id += 1;
    other.root = [54; 64];
    model.sources.push(other);
    configure(&mut model);
    let manifest = model.to_verifier_obm_bytes().unwrap();
    expected.profile = model.profile;
    expected.statement.ir_static_digest = model.blueprint.ir_static_digest;
    expected.statement.model_manifest_digest = sha512(&manifest);
    expected.token_sources.truncate(1);
    let IoDescriptors::PZk(requests) = &mut expected.statement.io_descriptors else {
        unreachable!()
    };
    requests.truncate(1);
    if let Some((root, descriptor)) = token {
        expected.token_sources[0].root = root;
        requests[0] = descriptor;
    }
    let gate = PrivateDigitProjectionV2 {
        groups,
        source_id: model.sources[0].source_id,
        block_id: 7,
        input_width: 8,
        output_width: 16,
    };
    let limits = WireLimits::default();
    let lookup = PrivateLookupPlanV2::from_verifier_manifest(
        &manifest,
        model.blueprint.ir_static_digest,
        PrivateLookupCountsV2 {
            kv_delta: 0,
            vocab_pushforward: 1,
            moe_pushforward: 0,
        },
        &limits,
    )
    .unwrap();
    let wroot = witness.map_or([31; 64], |(root, _)| root);
    let (sections, mut tr) = begin_private_lookup_roots_v2(
        &expected,
        &lookup,
        &Phase1Roots {
            wit_roots: vec![wroot],
            ..Default::default()
        },
        &Phase2Roots {
            mu_stack_roots: vec![[32; 64]],
            vocab_pushforward_roots: vec![[33; 64]],
            ..Default::default()
        },
        &limits,
    )
    .unwrap();
    let mut iop = Vec::new();
    for label in [b"stele_u_witness_root".as_slice(), b"psc_witness_root"] {
        iop.extend(word(1));
        iop.extend(wroot);
        tr.absorb_digest(label, &wroot).unwrap();
    }
    for label in [b"v2/q49/beta".as_slice(), b"v2/q49/alpha", b"v2/q49/gamma"] {
        tr.squeeze_lookup_challenge::<F>(label).unwrap();
    }
    let mut geom = word(gate.source_id);
    geom.extend(word(7));
    geom.extend([groups, 6, 4, 3]);
    tr.absorb_bytes(b"v2/single-digit-geometry", &geom).unwrap();
    let mut draw = |axis, n| {
        (0..n)
            .map(|i| {
                tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, &[b'r', axis, i])
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let rt = draw(b't', 6);
    let rj = draw(b'j', 4);
    let t = address(&rt);
    let j = address(&rj);
    iop.extend(word(groups.into()));
    tr.begin_typed_claim_batch::<F>(groups.into()).unwrap();
    for g in 0..usize::from(groups) {
        let claim =
            sum((0..8).map(|k| digit_value(g, t, F::from_i64(k)) * weight(j, F::from_i64(k))))
                + digit_mask(g);
        iop.extend(enc(claim));
        let mut label = b"digit_claim:".to_vec();
        label.push(g as u8);
        tr.absorb_virtual_claim(&label, claim).unwrap();
    }
    let beta = tr
        .squeeze_batch_rlc_challenge::<F>(b"digit_rlc_beta")
        .unwrap();
    let powers: Vec<_> = (0..groups).map(|g| beta.pow(g.into())).collect();
    let folded_mask = sum(powers.iter().enumerate().map(|(g, &p)| p * digit_mask(g)));
    // A genuine homogeneous Stele contribution. Its Boolean sum vanishes:
    // (2 X_0-1) X_1 X_2 sums to zero over the cube.
    let u = |r: &[F]| {
        let stele = if witness.is_some() {
            F::from_i64(3) * (r[2] + r[2] - F::ONE)
        } else {
            F::from_i64(3) * (r[0] + r[0] - F::ONE) * r[1] * r[2]
        };
        stele + folded_mask * r[0] * r[1] * r[2]
    };
    let cube = |r: &[F]| {
        sum(powers
            .iter()
            .enumerate()
            .map(|(g, &p)| p * digit_value(g, t, address(r))))
            * weight(j, address(r))
            + u(r)
    };
    iop.extend(word(1));
    iop.extend(word(7));
    iop.extend([2, 3]);
    let mut rk = Vec::new();
    for i in 0..3 {
        for (x, label) in [b"sc_g0", b"sc_g1", b"sc_g2"].into_iter().enumerate() {
            // Sum the actual polynomial over the Boolean suffix at each node.
            let v = sum((0..1 << (2 - i)).map(|bits| {
                let mut r = rk.clone();
                r.push(F::from_i64(x as i64));
                for b in 0..2 - i {
                    r.push(F::from_i64((bits >> b) & 1));
                }
                cube(&r)
            }));
            let bytes = enc(v);
            tr.absorb_bytes(label, &bytes).unwrap();
            iop.extend(bytes);
        }
        rk.push(
            tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, &[b'r', b'k', i])
                .unwrap(),
        );
    }
    let k = address(&rk);
    let ys = |y| {
        (0..usize::from(groups))
            .map(|g| digit_value(g, t, k) + y * digit_slope(g))
            .collect::<Vec<_>>()
    };
    let wy = |y| weight(j, k) + y * F::from_i64(17);
    let uy = |y| u(&rk) + y * (F::from_i64(11) + y * F::from_i64(13));
    iop.extend(word(3));
    for (x, label) in [b"psc_y0", b"psc_y1", b"psc_y2"].into_iter().enumerate() {
        let y = F::from_i64(x as i64);
        let v = sum(ys(y).iter().zip(&powers).map(|(&d, &p)| d * p)) * wy(y) + uy(y);
        let bytes = enc(v);
        tr.absorb_bytes(label, &bytes).unwrap();
        iop.extend(bytes);
    }
    let y = tr
        .squeeze_nonzero_ext::<F>(ChallengePhase::Mask, b"psc_r_y")
        .unwrap();
    let delta = match witness {
        Some((_, bias)) => F::from_i64(19) * y + F::from_i64(bias),
        None => F::from_i64(19),
    };
    iop.extend(enc(delta));
    tr.absorb_bytes(b"delta_ood", &enc(delta)).unwrap();
    let gamma = tr
        .squeeze_nonzero_ext::<F>(ChallengePhase::Mask, b"u_ood_gamma")
        .unwrap();
    iop.extend([0; 12]);
    let coins = [rt.as_slice(), &rj, &rk, &[beta, y, gamma]].concat();
    Fixture {
        transcript: tr,
        expected,
        manifest,
        gate,
        lookup,
        sections,
        iop,
        coins,
        digits: ys(y),
        weight: wy(y),
        stele_ood: uy(y) + gamma * delta,
    }
}

fn round_trip<F: ExtensionField>(groups: u8) {
    let f = fixture::<F>(groups);
    let proof = f.artifact(&f.iop);
    let verifier = f.verifier(f.gate, &WireLimits::default()).unwrap();
    let state = verifier.replay::<F>(&f.lookup, &proof).unwrap();
    let coins = state.challenges();
    assert_eq!(
        [
            coins.time.as_slice(),
            &coins.output,
            &coins.input,
            &[coins.digit_beta, coins.psc_y, coins.ood_gamma]
        ]
        .concat(),
        f.coins
    );
    assert_eq!(state.remaining_bytes(), 9);
    assert!(matches!(
        state
            .transcript()
            .validate_phase(ChallengePhase::PcsOpening, 0),
        Err(TranscriptError::OpeningBeforePcsRoot { .. })
    ));
    state
        .check_supplied_masked_endpoint(&f.digits, f.weight, f.stele_ood)
        .unwrap();
    for g in 0..usize::from(groups) {
        let mut bad = f.digits.clone();
        bad[g] += F::ONE;
        assert_eq!(
            state.check_supplied_masked_endpoint(&bad, f.weight, f.stele_ood),
            Err(VerifyError::TerminalPscIdentityFailed)
        );
    }
    assert!(state
        .check_supplied_masked_endpoint(&f.digits[1..], f.weight, f.stele_ood)
        .is_err());
    assert!(state
        .check_supplied_masked_endpoint(&f.digits, f.weight + F::ONE, f.stele_ood)
        .is_err());
    assert!(state
        .check_supplied_masked_endpoint(&f.digits, f.weight, f.stele_ood + F::ONE)
        .is_err());
}
#[test]
fn nc_private_single_digit_replays_registered_packed_source_and_actual_blinded_cube() {
    round_trip::<Ext12M31>(2);
    round_trip::<Ext12M31>(4);
    round_trip::<Ext16M31>(2);
    round_trip::<Ext16M31>(4);
}

#[test]
fn nc_private_single_digit_rejects_reordering_early_rlc_and_round_forgeries() {
    type F = Ext12M31;
    let f = fixture::<F>(4);
    let v = f.verifier(f.gate, &WireLimits::default()).unwrap();
    let check = |iop: &[u8]| v.replay::<F>(&f.lookup, &f.artifact(iop)).map(|_| ());
    let width = F::WIRE_BYTES;
    let count = 2 * (4 + 64);
    let first = count + 4;
    let block = first + 4 * width;
    let rounds = block + 10;
    let psc = rounds + 9 * width;
    let mut swapped = f.iop.clone();
    swapped[first..first + 2 * width].rotate_left(width);
    assert!(matches!(
        check(&swapped),
        Err(VerifyError::SumcheckRoundConsistencyFailed { round: 0 })
    ));
    let beta = f.coins[f.coins.len() - 3];
    let replace = |v: &mut [u8], start, dx: F| {
        let b = &mut v[start..start + width];
        b.copy_from_slice(&enc(F::read_le_bytes(b).unwrap() + dx));
    };
    // These edits preserve the first sum at the old beta, and the next
    // pair preserve g(0)+g(1). The altered FS replay must reject both.
    let mut kernel = f.iop.clone();
    replace(&mut kernel, first, beta);
    replace(&mut kernel, first + width, -F::ONE);
    assert!(matches!(
        check(&kernel),
        Err(VerifyError::SumcheckRoundConsistencyFailed { round: 0 })
    ));
    let mut pair = f.iop.clone();
    replace(&mut pair, rounds, F::ONE);
    replace(&mut pair, rounds + width, -F::ONE);
    assert!(matches!(
        check(&pair),
        Err(VerifyError::SumcheckRoundConsistencyFailed { round: 1 })
    ));
    let mut end = f.iop.clone();
    replace(&mut end, psc + 4, F::ONE);
    assert_eq!(check(&end), Err(VerifyError::PscAtZeroCheckFailed));
    // Changing only delta cannot affect earlier coefficients, but invalidates
    // the original endpoint because the OOD challenge binds that scalar.
    let mut delta = f.iop.clone();
    replace(&mut delta, psc + 4 + 3 * width, F::ONE);
    let proof = f.artifact(&delta);
    let s = v.replay::<F>(&f.lookup, &proof).unwrap();
    assert_eq!(s.challenges().digit_beta, beta);
    assert_ne!(s.challenges().ood_gamma, *f.coins.last().unwrap());
    assert!(s
        .check_supplied_masked_endpoint(&f.digits, f.weight, f.stele_ood)
        .is_err());
    for (i, value) in [
        (count, 3),
        (count, 5),
        (block, 0),
        (block, 2),
        (block + 4, 8),
        (block + 8, 1),
        (block + 9, 4),
        (psc, 4),
        (f.iop.len() - 1, 1),
    ] {
        let mut malformed = f.iop.clone();
        malformed[i] = value;
        assert!(check(&malformed).is_err());
    }
    for start in [first, rounds, psc + 4, psc + 4 + 3 * width] {
        let mut bad = f.iop.clone();
        bad[start..start + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            check(&bad),
            Err(VerifyError::MalformedPayload {
                reason: "non-canonical field word in private digit reduction"
            })
        );
    }
    assert!(check(&f.iop[..f.iop.len() - 1]).is_err());
    let mut extra = f.iop.clone();
    extra.push(0);
    assert!(check(&extra).is_err());
    let proof = f.artifact(&f.iop);
    let other_source = f
        .verifier(
            PrivateDigitProjectionV2 {
                source_id: f.gate.source_id + 1,
                ..f.gate
            },
            &WireLimits::default(),
        )
        .unwrap();
    assert!(matches!(
        other_source.replay::<F>(&f.lookup, &proof),
        Err(VerifyError::SumcheckRoundConsistencyFailed { round: 0 })
    ));
    let other_shape = f
        .verifier(
            PrivateDigitProjectionV2 {
                input_width: 4,
                output_width: 32,
                ..f.gate
            },
            &WireLimits::default(),
        )
        .unwrap();
    assert!(other_shape.replay::<F>(&f.lookup, &proof).is_err());
    assert!(v.replay::<Ext16M31>(&f.lookup, &proof).is_err());
}

#[test]
fn nc_private_single_digit_rejects_unregistered_shapes_and_foreign_authority() {
    let f = fixture::<Ext12M31>(2);
    let l = WireLimits::default();
    for gate in [
        PrivateDigitProjectionV2 {
            source_id: 78,
            ..f.gate
        },
        PrivateDigitProjectionV2 {
            groups: 3,
            ..f.gate
        },
        PrivateDigitProjectionV2 {
            input_width: 0,
            ..f.gate
        },
        PrivateDigitProjectionV2 {
            input_width: 3,
            ..f.gate
        },
        PrivateDigitProjectionV2 {
            output_width: 32,
            ..f.gate
        },
        PrivateDigitProjectionV2 {
            input_width: 32,
            output_width: 4,
            ..f.gate
        },
    ] {
        assert!(f.verifier(gate, &l).is_err());
    }
    for l in [
        WireLimits {
            max_sumcheck_rounds: 2,
            ..l
        },
        WireLimits {
            max_sumcheck_blocks: 0,
            ..l
        },
        WireLimits {
            max_sources: 1,
            ..l
        },
    ] {
        assert!(f.verifier(f.gate, &l).is_err());
    }
    let check = |input: &PrivateInferenceInputV2| {
        PrivateSingleDigitVerifierV2::from_verifier_manifest(
            input,
            &f.manifest,
            f.expected.statement.ir_static_digest,
            f.gate,
            &l,
        )
        .map(|_| ())
    };
    let mut changed = f.expected.clone();
    changed.statement.model_manifest_digest[0] ^= 1;
    assert!(check(&changed).is_err());
    let mut changed = f.expected.clone();
    changed.statement.e_epoch = u64::MAX;
    assert!(check(&changed).is_err());
    let mut changed = f.expected.clone();
    changed.token_sources.push(changed.token_sources[0]);
    let IoDescriptors::PZk(requests) = &mut changed.statement.io_descriptors else {
        unreachable!()
    };
    requests.push(requests[0].clone());
    assert!(check(&changed).is_err());
    let proof = f.artifact(&f.iop);
    let mut changed = f.expected.clone();
    changed.token_sources[0].root[0] ^= 1;
    let v = PrivateSingleDigitVerifierV2::from_verifier_manifest(
        &changed,
        &f.manifest,
        changed.statement.ir_static_digest,
        f.gate,
        &l,
    )
    .unwrap();
    assert!(v.replay::<Ext12M31>(&f.lookup, &proof).is_err());
}

#[path = "private_model_fold.rs"]
mod model_fold;
