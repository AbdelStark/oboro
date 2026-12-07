use super::*;
use crate::{
    pzk_io::draw_journal::detached::tests::Words, EpochStorePolicy, PrivateOutputChecks,
    PrivateTokenPlan, PzkIoWitness,
};
use oboro_core::{wire::IoDescriptors, Ext12M31, Ext16M31, Vocabulary, WireLimits};
use oboro_pcs::{
    mask_prefix::MaskPrefixLayout,
    wire::{
        ObmCertificate, ObmDecodeMode, PrivateLookupCountsV2, PrivateTokenQ44SourceV2, VerifyError,
    },
};

use crate::pzk_io::draw_journal::tests::private_v2;

fn physical<F: ExtensionField>() {
    let gate = PrivateDigitProjectionV2 {
        groups: 2,
        source_id: 1,
        block_id: 5,
        input_width: 4,
        output_width: 8,
    };
    let layout = MaskPrefixLayout::new(8, 5, 7, 1, 2, 2).unwrap();
    let raw = vec![
        vec![-256, 255, -1, 0],
        vec![-17, 99, 15, 2],
        vec![8, 65, -60, 11],
        vec![-23, -24, -25, -26],
    ];
    let mut phase = PhaseOne::<F>::sample(&raw, layout, gate, 7, &mut Words(0)).unwrap();
    let p = layout.mask_len();
    let base = phase.base.expose_secret();
    for (i, d) in raw.iter().enumerate() {
        assert_eq!(base[i][0], M31::new(1 + (i * p) as u32));
        assert_eq!(
            base[i][p..p + 4],
            d.iter()
                .map(|&v| M31::from_i64(i64::from(v)))
                .collect::<Vec<_>>()
        );
        assert!(base[i][p + 4..].iter().all(|&x| x == M31::ZERO));
    }
    for (role, &slot) in phase.slots.iter().enumerate() {
        let row = phase.ledger.consume_row_once(slot, 7, 0).unwrap();
        assert!(phase.ledger.consume_row_once(slot, 7, 0).is_err());
        for (i, &v) in row.iter().enumerate() {
            let mut wire = Vec::new();
            v.write_le_bytes(&mut wire);
            for (j, w) in wire.chunks_exact(4).enumerate() {
                assert_eq!(
                    base[4 + role * F::DEGREE + j][i].value(),
                    u32::from_le_bytes(w.try_into().unwrap())
                );
            }
        }
        if role < 2 {
            let prefix_end = 4 * p;
            for (i, v) in row.iter().enumerate() {
                let mut wire = Vec::new();
                v.write_le_bytes(&mut wire);
                for (j, w) in wire.chunks_exact(4).enumerate() {
                    let expected = if i < p + 4 {
                        1 + prefix_end + ((role * (p + 4) + i) * F::DEGREE + j)
                    } else {
                        0
                    };
                    assert_eq!(u32::from_le_bytes(w.try_into().unwrap()), expected as u32);
                }
            }
        } else {
            // Sum S(X0,X1)=w0(X0)*X1+w1(X1) on the Boolean cube,
            // independently of the constructor's recurrence / chosen pivot.
            let w = &row[p..];
            let eval = |j: usize, x: F| w[3 * j] + x * (w[3 * j + 1] + x * w[3 * j + 2]);
            let mut s = F::ZERO;
            for x0 in [F::ZERO, F::ONE] {
                for x1 in [F::ZERO, F::ONE] {
                    s += eval(0, x0) * x1 + eval(1, x1);
                }
            }
            assert_eq!(s, F::ZERO);
            assert_eq!(w[0], F::ZERO);
            assert!(w[6..10].iter().all(|&x| x != F::ZERO));
            assert!(w[10..].iter().all(|&x| x == F::ZERO));
        }
    }
    phase.ledger.finalize_epoch().unwrap();
}
#[test]
fn signed_digit_rows_and_all_independent_masks_have_registered_physical_order() {
    physical::<Ext12M31>();
    physical::<Ext16M31>();
}

#[test]
fn original_receiver_rejects_modified_generated_round_and_masked_row_after_reservation() {
    type F = Ext12M31;
    let (mut input, bytes) = private_v2::manifest_inputs();
    let mut manifest = ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::VerifierOnly).unwrap();
    let raw: Vec<u32> = (0..17).map(|i| 300 + i).collect();
    let client = PzkIoWitness::new(input.statement.session_id, 0, raw).unwrap();
    let limits = WireLimits::default();
    let path = |s: &str| {
        std::env::temp_dir().join(format!("oboro-signed-mutator-{}-{s}", std::process::id()))
    };
    let tp = path("client");
    let mp = path("matrix");
    let phys = MaskPrefixLayout::new(16, 6, 8, 1, 4, 2).unwrap();
    let token = PrivateTokenQ44SourceV2 {
        source_id: 970,
        layout: MaskPrefixLayout::new(64, 7, 8, 0, 4, 2).unwrap(),
        cap_depth: 3,
        draws: 2,
    };
    let client_journal = PrivateTokenDrawJournal::create(
        &client,
        PrivateTokenPlan {
            request_index: 0,
            source_id: token.source_id,
            vocabulary: Vocabulary::Llama3_8B,
            checked_capacity: 16,
            layout: token.layout,
        },
        13,
        PrivateOutputChecks::FullCompletion,
        2,
        &tp,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    let ir = [39; 64];
    let actual_ir = PrivateTokenFoldVerifierV2::registered_ir(&ir, 971, token);
    let source = &mut manifest.sources[0];
    source.rows_data = 8;
    source.cols_msg = 16;
    source.rows_mask = 5 * 12;
    let gate = PrivateDigitProjectionV2 {
        source_id: source.source_id,
        block_id: 7,
        groups: 2,
        input_width: 8,
        output_width: 16,
    };
    let plan = PrivateSingletonModelPlanV2 {
        registered_ir: actual_ir,
        source_id: gate.source_id,
        rows_data: 8,
        epochs: 4,
        raw_draws: 2,
        coefficients: phys,
    };
    let matrix = PrivateSingletonModelRegistration::<F>::fresh(
        plan,
        &vec![vec![-7; 16]; 8],
        &mp,
        EpochStorePolicy::AllowLocalEpochWal,
        50_000,
    )
    .unwrap();
    source.root = matrix.root();
    manifest.blueprint.ir_static_digest = actual_ir;
    manifest.blueprint.epochs_p = 4;
    manifest.blueprint.q_cert = 1;
    manifest.blueprint.q_open = 2;
    manifest.blueprint.r_rand = phys.mask_len() as u32;
    manifest.blueprint.uniform_log_cols_m0 = 6;
    manifest.blueprint.blowup_bits = 2;
    let manifest = manifest.to_verifier_obm_bytes().unwrap();
    input.statement.ir_static_digest = actual_ir;
    input.statement.model_manifest_digest = oboro_core::sha512(&manifest);
    let IoDescriptors::PZk(req) = &mut input.statement.io_descriptors else {
        unreachable!()
    };
    *req = vec![client.descriptor().clone()];
    input.token_sources.truncate(1);
    input.token_sources[0].root = *client_journal.root();
    input.statement.e_epoch = 0;
    let v = |io| {
        PrivateTokenFoldVerifierV2::from_verifier_manifest(
            io, &manifest, ir, gate, 971, token, &limits,
        )
        .unwrap()
    };
    let mut model = matrix.bind(&v(&input)).unwrap();
    let lookups = PrivateLookupPlanV2::from_verifier_manifest(
        &manifest,
        actual_ir,
        PrivateLookupCountsV2 {
            kv_delta: 0,
            vocab_pushforward: 1,
            moe_pushforward: 0,
        },
        &limits,
    )
    .unwrap();
    let phase2 = Phase2Roots {
        mu_stack_roots: vec![[32; 64]],
        vocab_pushforward_roots: vec![[33; 64]],
        ..Default::default()
    };
    let raw = vec![vec![31, -17, -128, 19, 3, 7, -41, 5]; 128];
    let mut second = input.clone();
    second.statement.e_epoch = 1;
    for (e, io) in [&input, &second].into_iter().enumerate() {
        let v = v(io);
        let mut prepared = model.prepare(&v, &lookups, &phase2, &raw, 150_000).unwrap();
        if e == 0 {
            // Change the first sumcheck sample after the post-claims beta.
            let p = prepared.prefix.expose_secret_mut();
            let mut cursor = 16;
            for _ in 0..3 {
                let n = u32::from_le_bytes(p[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
                cursor += 8 + n;
            }
            let at = cursor + 8 + 2 * (4 + 64) + 4 + 2 * F::WIRE_BYTES + 10;
            let x = F::read_le_bytes(&p[at..at + F::WIRE_BYTES]).unwrap() + F::ONE;
            let mut new = Vec::new();
            x.write_le_bytes(&mut new);
            p[at..at + F::WIRE_BYTES].copy_from_slice(&new);
            assert!(matches!(
                prepared.verify(&mut model, &client_journal, &lookups),
                Err(ProverError::Artifact(
                    VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
                ))
            ));
        } else {
            // The prefix coefficient is outside the logical MLE. The sampled
            // original codeword equation still detects its modification.
            prepared.rows.expose_secret_mut()[0][0] += F::ONE;
            assert!(matches!(
                prepared.verify(&mut model, &client_journal, &lookups),
                Err(ProverError::Artifact(
                    VerifyError::WitnessCodewordConsistencyFailed { .. }
                ))
            ));
        }
        assert!(model.prepare(&v, &lookups, &phase2, &raw, 150_000).is_err());
    }
    assert_eq!(
        FsWalEpochStore::open(&mp)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved(),
        2
    );
    assert_eq!(
        FsWalEpochStore::open(&tp)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved(),
        1
    );
    for p in [tp, mp] {
        std::fs::remove_file(p).unwrap();
    }
}

fn signed_reference<F: ExtensionField>() {
    let gate = PrivateDigitProjectionV2 {
        groups: 2,
        source_id: 1,
        block_id: 5,
        input_width: 4,
        output_width: 2,
    };
    let layout = MaskPrefixLayout::new(8, 5, 7, 1, 2, 2).unwrap();
    let raw = vec![
        vec![-256, 255, -1, 0],
        vec![-17, 99, 15, 2],
        vec![8, 65, -60, 11],
        vec![-23, -24, -25, -26],
    ];
    let weights = [[-3_i64, 7, -4, -1], [4, -2, 15, -8]];
    let phase = PhaseOne::<F>::sample(&raw, layout, gate, 0, &mut Words(0)).unwrap();
    let witness = phase.project(&[F::from_i64(3)], 2).unwrap();
    let p = layout.mask_len();
    let mut model = vec![F::ZERO; layout.width()];
    for (x, &v) in model[p..].iter_mut().zip(weights.iter().flatten()) {
        *x = F::from_i64(v);
    }
    let mut state = private_v2::inputs();
    if F::DEGREE == 16 {
        state.profile = oboro_core::ArithmeticProfile::ExactCqis16M31Td;
    }
    let (_, mut transcript) =
        oboro_pcs::wire::begin_private_inference_v2(&state, &WireLimits::default()).unwrap();
    transcript
        .absorb_phase1_root(b"wit_root", &[6; 64])
        .unwrap();
    let mut iop = Vec::new();
    rounds::Contraction {
        gate,
        mask_len: p,
        output_low: &[F::from_i64(2)],
        witness: &witness,
        model: &model,
        model_mask: &vec![F::ONE; layout.width()],
    }
    .prove(&mut transcript, &mut iop)
    .unwrap();
    let mut answers = Vec::new();
    for g in 0..2 {
        // First compute each Boolean signed integer dot independently. Then
        // interpolate output at j=2 and time at t=3 using integer arithmetic.
        let mut expected = 0i64;
        for (t, wt) in [-2, 3].into_iter().enumerate() {
            for (j, wj) in [-1, 2].into_iter().enumerate() {
                let integer_dot = raw[2 * g + t]
                    .iter()
                    .zip(weights[j])
                    .map(|(&d, w)| i64::from(d) * w)
                    .sum::<i64>();
                expected += wt * wj * integer_dot;
            }
        }
        let claim =
            F::read_le_bytes(&iop[4 + g * F::WIRE_BYTES..4 + (g + 1) * F::WIRE_BYTES]).unwrap();
        let blind = witness.masks.expose_secret()[2][p + 3 * 2 + 2 + g];
        assert_eq!(claim - blind, F::from_i64(expected));
        answers.push(expected);
    }
    assert!(answers.iter().all(|&x| x != 0));
    assert_ne!(answers[0], answers[1]);
}
#[test]
fn masked_claims_match_independent_signed_integer_dots_in_both_towers() {
    signed_reference::<Ext12M31>();
    signed_reference::<Ext16M31>();
}
