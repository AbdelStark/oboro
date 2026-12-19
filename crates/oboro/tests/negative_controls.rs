//! Constructive negative-control & red-team integration suite for Oboro (`朧`).
//!
//! Every reduction and protocol guard is paired with an explicit adversarial forgery attempt
//! that MUST fail deterministically (`AGENTS.md` §5).

#[path = "support/batched_obpo.rs"]
mod batched_obpo;
#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[path = "support/epoch_persistence.rs"]
mod epoch_persistence;
#[path = "support/mask_prefix.rs"]
mod mask_prefix;
#[path = "support/obrs_compact_controls.rs"]
mod obrs_compact_controls;
#[path = "support/obry_compact_controls.rs"]
mod obry_compact_controls;
#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[path = "support/private_cut_openings.rs"]
mod private_cut_openings;
#[path = "support/private_fraction_masks.rs"]
mod private_fraction_masks;
#[path = "support/public_decoder_limits.rs"]
mod public_decoder_limits;
#[cfg(feature = "proving")]
#[path = "support/public_hardware_bounds.rs"]
mod public_hardware_bounds;
#[path = "support/stage_b_batch.rs"]
mod stage_b_batch;
#[path = "support/stage_b_chain.rs"]
mod stage_b_chain;
#[path = "support/stage_b_committed_y.rs"]
mod stage_b_committed_y;
#[path = "support/stage_b_swiglu.rs"]
mod stage_b_swiglu;
#[path = "support/stage_b_swiglu_v2.rs"]
mod stage_b_swiglu_v2;
#[path = "support/stage_b_unary.rs"]
mod stage_b_unary;
#[path = "support/stage_b_v3.rs"]
mod stage_b_v3;
#[path = "support/succinct_bf16_rounding.rs"]
mod succinct_bf16_rounding;
#[path = "support/terminal_fold.rs"]
mod terminal_fold;

use oboro::ir::{
    digit_rlc::verify_narrow_digit_pair, validate_rmsnorm_out_radix, verify_causal_attained_max,
    BSyncBatchTranscript, IrError, JointClaimBatch,
};
use oboro::moe::{
    select_top1_expert_lowest_tiebreak, validate_irope_pair, validate_kv_block_alignment,
    validate_moe_pcs_profile, verify_top1_router_tiebreak, verify_weighted_logup_star_pushforward,
    MoeError, MoePcsProfile, NUM_MAVERICK_EXPERTS,
};
use oboro::pcs::{
    validate_circle_randomizer_tail, MaskKind, MaskLedger, MaskLedgerError, MaskPayload,
    MaskSlotId, PcsQuerySchedule, TailError,
};
use oboro::{ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Transcript512, M31};

#[cfg(feature = "proving")]
#[test]
fn nc12_bf16_rejects_products_swapped_across_lane_tiles() {
    use oboro::cuda::{CpuReferenceGpuBackend, GpuKernelBackend};
    use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};

    // Weight +1 times 65 signed inputs. The first lane of tile 1 carries -1.
    let mut biased = [129; 65];
    biased[64] = 127;
    let products = CpuReferenceGpuBackend.int8_gemm(&[1], &biased, 1).unwrap();
    let grid = Bf16DigitGrid::from_words(&[0x3f80, 0xbf80]).unwrap();
    let check = |lane: usize, served| {
        Bf16ProjectionContractions::verify_diagonal_outputs(
            grid,
            grid,
            1,
            1,
            &[products[lane] - 128],
            &[served],
        )
    };
    check(0, 0x3f80).unwrap();
    check(64, 0xbf80).unwrap();
    assert!(check(64, 0x3f80).is_err());
    assert!(check(0, 0xbf80).is_err());
}

#[path = "support/private_digit.rs"]
mod private_digit;
#[path = "support/private_token_q44.rs"]
mod private_token_q44;
#[path = "../../../tests/support/private_v2.rs"]
mod private_v2;
#[path = "support/private_witness_masks.rs"]
mod private_witness_masks;

#[test]
fn nc_private_v2_replay_rejects_replaced_client_roots_and_missing_pushforwards() {
    use oboro::pcs::wire::{
        begin_private_lookup_roots_v2,
        sections::{Phase1Roots, Phase2Roots},
    };
    use oboro::verifier::{
        bind_private_lookup_roots_v2, PrivateLookupCountsV2, PrivateLookupPlanV2,
    };
    let (input, manifest) = private_v2::manifest_inputs();
    let limits = oboro::core::WireLimits::default();
    let counts = PrivateLookupCountsV2 {
        kv_delta: 0,
        vocab_pushforward: 1,
        moe_pushforward: 0,
    };
    let plan = PrivateLookupPlanV2::from_verifier_manifest(
        manifest,
        input.statement.ir_static_digest,
        counts,
        &limits,
    )
    .unwrap();
    let witnesses = Phase1Roots {
        wit_roots: vec![[31; 64], [32; 64]],
        ..Default::default()
    };
    let lookups = Phase2Roots {
        mu_stack_roots: vec![[33; 64]],
        vocab_pushforward_roots: vec![[34; 64]],
        ..Default::default()
    };
    let (sections, _) =
        begin_private_lookup_roots_v2(&input, &plan, &witnesses, &lookups, &limits).unwrap();
    // Replace a registered source in a second structurally valid OBRM. The
    // genuine caller input anchors the original manifest, even with identical IR.
    let mut other = oboro::pcs::wire::ObmCertificate::from_obm_bytes(
        manifest,
        oboro::pcs::wire::ObmDecodeMode::VerifierOnly,
    )
    .unwrap();
    other.sources[0].root[0] ^= 1;
    let substituted = PrivateLookupPlanV2::from_verifier_manifest(
        &other.to_verifier_obm_bytes().unwrap(),
        input.statement.ir_static_digest,
        counts,
        &limits,
    )
    .unwrap();
    let artifact = |sections: &[Vec<u8>; 3]| {
        let len = 24 + sections.iter().map(Vec::len).sum::<usize>();
        let mut bytes = input.header(len as u64).encode().to_vec();
        for (id, body) in sections.iter().enumerate() {
            bytes.extend([id as u8, 0, 0, 0]);
            bytes.extend((body.len() as u32).to_le_bytes());
            bytes.extend(body);
        }
        bytes
    };
    let proof = artifact(&sections);
    assert!(bind_private_lookup_roots_v2(&input, &plan, &proof, &limits).is_ok());

    assert!(bind_private_lookup_roots_v2(&input, &substituted, &proof, &limits).is_err());
    let mut changed = input.clone();
    changed.token_sources.swap(0, 1);
    assert!(matches!(
        bind_private_lookup_roots_v2(&changed, &plan, &proof, &limits),
        Err(oboro::verifier::VerifyError::HeaderMismatchWithStatement)
    ));
    // Valid wire for zero pushforwards, rebuilt by an adversary attempting an early draw.
    let mut truncated = sections;
    truncated[2].truncate(4 + 64);
    truncated[2].extend([0; 8]);
    assert!(matches!(
        bind_private_lookup_roots_v2(&input, &plan, &artifact(&truncated), &limits),
        Err(oboro::verifier::VerifyError::InvalidPolicy { .. })
    ));
}

fn test_transcript(domain: &[u8], flags: u8) -> Transcript512 {
    let header = ObroHeader::new(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::from_bits_checked(flags).unwrap(),
        0,
    );
    let mut tr = Transcript512::new(domain);
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr
}

#[test]
fn nc1_r1_plus_p_modular_alias_rejected() {
    // 255 + 256 * 8,388,607 == 2,147,483,647 == p == 0 (mod p).
    // Without narrow quotient range [-128, 127], an adversary aliases 0 to non-zero digits!
    assert_eq!(M31::from_i64(255 + 256 * 8_388_607), M31::ZERO);
    let res = verify_narrow_digit_pair(M31::ZERO, 255, 8_388_607);
    assert_eq!(
        res,
        Err(IrError::QuotientOutOfNarrowRange {
            quotient: 8_388_607
        })
    );
}

#[test]
fn grouped_output_limbs_must_match_the_individual_integer_contraction() {
    use oboro::ir::grouped_digits::{ContractionLimbs, DigitGrouping};

    // The full integer is outside the former small-geometry limb range.
    let values = [32; 4096];
    let contractions = DigitGrouping::Grouped4
        .contract(&values, std::iter::repeat(1).take(values.len()))
        .unwrap();
    let expected = contractions.as_slice()[0];
    assert_eq!(expected, 131_072);
    let mut limbs = ContractionLimbs::from_integer(values.len(), expected).unwrap();
    limbs.verify_integer(values.len(), expected).unwrap();
    limbs.low ^= 1;
    assert!(limbs.verify_integer(values.len(), expected).is_err());
}

#[test]
fn nc2_r2_k_basis_kernel_pre_absorb_forgery_rejected() {
    let k = 16usize;
    let w: Vec<Ext12M31> = (0..k)
        .map(|i| Ext12M31::from_i64(i as i64 * 5 - 11))
        .collect();
    let d0: Vec<Ext12M31> = (0..k).map(|i| Ext12M31::from_i64(i as i64 + 3)).collect();
    let d1: Vec<Ext12M31> = (0..k).map(|i| Ext12M31::from_i64(19 - i as i64)).collect();

    let y0 = d0
        .iter()
        .zip(&w)
        .fold(Ext12M31::ZERO, |a, (&x, &y)| a + x * y);
    let y1 = d1
        .iter()
        .zip(&w)
        .fold(Ext12M31::ZERO, |a, (&x, &y)| a + x * y);

    // Adversary shifts (y0, y1) along K-basis generator W: (y0 + W, y1 - 1), hoping beta == W.
    // Because (y0', y1') are absorbed into Transcript512 BEFORE squeezing beta, this fails!
    let forged = JointClaimBatch::new(k, vec![y0 + Ext12M31::W, y1 - Ext12M31::ONE]).unwrap();
    let mut tr = test_transcript(b"nc-r2", RegimeFlags::ZK_TV0);
    let mut witness = oboro::core::Sha512::new();
    for v in d0.iter().chain(&d1) {
        witness.update(&v.to_le_bytes());
    }
    tr.absorb_phase1_root(b"digit_witness", &witness.finalize())
        .unwrap();
    let fold = forged.absorb_and_fold_sram(&mut tr, &[d0, d1]).unwrap();
    assert!(matches!(
        JointClaimBatch::verify_single_pass_contraction(&fold, &w),
        Err(IrError::RlcClaimMismatch { .. })
    ));
}

#[test]
fn nc3_mf3_pre_absorb_batch_rb_beta_rejected() {
    // Squeezing (r_b, beta) after absorbing only 3 of 4 requests in Regime B-Sync must fail!
    let mut tr = test_transcript(b"nc-mf3", RegimeFlags::B_SYNC | RegimeFlags::ZK_TV0);
    let mut bsync = BSyncBatchTranscript::new(&mut tr, 4).unwrap();
    for req in 0..3 {
        bsync
            .absorb_request(req, &[req as u8; 64], &[Ext12M31::from_i64(req as i64 + 1)])
            .unwrap();
    }
    assert_eq!(
        bsync.squeeze_rb_and_beta(2),
        Err(IrError::PreAbsorbChallengeOrderingViolation {
            absorbed_batches: 3,
            expected_batches: 4,
        })
    );
}

#[test]
fn nc4_mask_ledger_double_read_and_unconsumed_rejected() {
    let mut ledger = MaskLedger::new(7);
    let s0 = ledger.register(0, MaskPayload::CoeffRow(vec![Ext12M31::from_i64(99); 3]));
    let s1 = ledger.register(1, MaskPayload::OodRow(vec![Ext12M31::from_i64(101); 3]));

    assert!(matches!(
        ledger.consume_once(s1, 7, 0).unwrap_err(),
        MaskLedgerError::CrossEpochOrRequestReuse { .. }
    ));
    assert!(matches!(
        ledger.consume_once(s0, 8, 0).unwrap_err(),
        MaskLedgerError::CrossEpochOrRequestReuse { .. }
    ));
    let absent = MaskSlotId { index: 17, ..s0 };
    assert_eq!(
        ledger.consume_once(absent, 7, 0).unwrap_err(),
        MaskLedgerError::UnregisteredSlot { slot: absent }
    );
    assert_eq!(
        ledger.consume_scalar_once(s0, 7, 0).unwrap_err(),
        MaskLedgerError::PayloadKindMismatch {
            slot: s0,
            expected: MaskKind::Scalar,
            actual: MaskKind::CoeffRow,
        }
    );
    assert_eq!(
        ledger.consume_row_once(s0, 7, 0).unwrap(),
        vec![Ext12M31::from_i64(99); 3]
    );
    assert_eq!(
        ledger.consume_once(s0, 7, 0).unwrap_err(),
        MaskLedgerError::DoubleReadLeakTv1 { slot: s0 }
    );
    assert_eq!(
        ledger.finalize_epoch(),
        Err(MaskLedgerError::UnconsumedObligation { slot: s1 })
    );
}

#[test]
fn suffix_mask_blinds_the_first_endpoint_and_rejects_an_unweighted_sum() {
    use oboro::pcs::{wire::verify_stele_u_homogeneous_subspace, SteleUMask};
    use oboro::VerifyError;

    let [z, one, two, four] = [0, 1, 2, 4].map(Ext12M31::from_i64);
    let valid = [[z, -four, z], [one, z, z]];
    let mask = SteleUMask::new_checked(valid.map(Vec::from).to_vec()).unwrap();
    let first = mask.round_univariate(0, &[]);
    assert_eq!(first, vec![two, -four, z]);
    assert_eq!(first.iter().copied().fold(z, |a, b| a + b), -two);
    verify_stele_u_homogeneous_subspace(&valid.concat(), 2).unwrap();

    // Each Plain reduction doubles a constant from its suffix.
    let half = oboro::verifier::halve_ext12(one);
    let invalid = [[z, z, one], [-half, z, z]];
    assert_eq!(
        verify_stele_u_homogeneous_subspace(&invalid.concat(), 2),
        Err(VerifyError::SteleUZeroSumViolated)
    );
}

#[test]
fn nc5_even_r_rand_circle_tail_rejected() {
    let sched_b1 = PcsQuerySchedule::certified_model_m18(1).unwrap();
    assert_eq!(sched_b1.q_open, 616);
    // Directly using even q_open = 616 as r_rand collapses rank on Circle mirror pairs!
    assert_eq!(
        validate_circle_randomizer_tail(200_000, 616, 18),
        Err(TailError::EvenCircleTailRankCollapse { r_rand: 616 })
    );
    // Odd r_rand = 617 succeeds with 0 step-padding waste.
    assert_eq!(
        validate_circle_randomizer_tail(200_000, 617, 18),
        Ok(200_617)
    );
}

#[test]
fn nc6_rmsnorm_out_radix_14_carry_wrap_rejected() {
    assert!(validate_rmsnorm_out_radix(13).is_ok());
    assert!(matches!(
        validate_rmsnorm_out_radix(14),
        Err(IrError::InvalidRmsNormOutRadix { out_radix: 14, .. })
    ));
}

#[test]
fn nc7_moe_tie_break_swap_and_sparse_tree_and_pushforward_tamper_rejected() {
    let mut logits = [-200i64; NUM_MAVERICK_EXPERTS];
    logits[5] = 7_777;
    logits[91] = 7_777; // exact tie: lowest index 5 must win!
    assert_eq!(select_top1_expert_lowest_tiebreak(&logits), (5, 7_777));
    assert!(verify_top1_router_tiebreak(&logits, 5, 7_777).is_ok());
    assert!(matches!(
        verify_top1_router_tiebreak(&logits, 91, 7_777),
        Err(MoeError::RouterTieBreakViolation {
            challenger_e: 5,
            winner_e: 91,
            ..
        })
    ));

    // NC-MoE-1: Omitting untouched expert commitments in Private-ZK rejected.
    assert!(matches!(
        validate_moe_pcs_profile(MoePcsProfile::MoePrivateZk, 4),
        Err(MoeError::SparseTreeLeakInPrivateZk { .. })
    ));

    // NC-MoE-2: Sum-preserving shift onto idle expert rejected by LogUp*.
    let mut push = [Ext12M31::ZERO; NUM_MAVERICK_EXPERTS];
    push[5] = Ext12M31::from_i64(49);
    push[91] = Ext12M31::from_i64(1); // forged shift of 1 from expert 5 -> 91!
    let mut tr = test_transcript(b"nc-moe2", RegimeFlags::ACTIVE_MOE | RegimeFlags::ZK_TV0);
    tr.absorb_phase1_root(b"winner", &oboro::core::sha512(&5u32.to_le_bytes()))
        .unwrap();
    // The fixture has one lookup for expert 5. Bind its multiplicity table separately.
    let mut mu_stack = [0u32; NUM_MAVERICK_EXPERTS];
    mu_stack[5] = 1;
    let mu_stack_root = oboro::core::sha512(
        &mu_stack
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    let push_root = oboro::core::sha512(
        &push
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        verify_weighted_logup_star_pushforward(
            &mut tr,
            &mu_stack_root,
            &push_root,
            &[5],
            &[Ext12M31::from_i64(50)],
            &push,
        ),
        Err(MoeError::PushforwardResidueMismatch)
    );
}

#[test]
fn routed_commitments_include_zero_contributions_from_declared_experts() {
    use oboro::core::wire::MoeSubMode;
    use oboro::moe::{
        ExpertRoot, ExpertWeightRoots, PublicExpertPushforward, RegisteredExpertLayer,
        RouterSigmoidTable,
    };

    let table_values = vec![65_536; 32_768];
    let table = RouterSigmoidTable::from_trusted_q16_entries(&table_values).unwrap();
    let mut logits = [0; NUM_MAVERICK_EXPERTS];
    logits[64] = 17;
    let gate = table.verify_route(&logits, 64, 17, 65_536).unwrap();
    let scaled = i16::try_from(gate.scale_input(3)).unwrap();
    let half = Ext12M31::ONE.halve();
    let push = PublicExpertPushforward::from_public_activations(
        &[gate.winner(); 2],
        &[scaled, -scaled],
        1,
        &[half],
        &[],
    )
    .unwrap();
    assert_eq!(push.values()[64], Ext12M31::ZERO);
    let registered = std::array::from_fn(|e| ExpertWeightRoots {
        gate: [e as u8; 64],
        up: [2; 64],
        down: [3; 64],
    });
    let layer = RegisteredExpertLayer {
        layer: 1,
        roots: &registered,
    };
    let mode = MoeSubMode::MoeActiveTouch;
    let mut tr = test_transcript(b"routed-roots", RegimeFlags::ACTIVE_MOE);
    let declared = Some(push.touched_mask());
    assert_eq!(
        layer.bind(&mut tr, mode, declared, &[]),
        Err(MoeError::InvalidExpertRoots)
    );
    let record = ExpertRoot {
        expert: 64,
        weights: registered[64],
    };
    layer.bind(&mut tr, mode, declared, &[record]).unwrap();
}

#[test]
fn public_moe_lookup_rejects_an_inconsistent_role_on_both_sides_of_the_cutoff() {
    use oboro::moe::{check_public_moe_lookup, ShoutD2Witness};
    let point = [Ext12M31::W; 7];
    for tokens in [69, 70] {
        let winners = vec![7; tokens];
        let rows = vec![[Ext12M31::ZERO, Ext12M31::ONE, Ext12M31::W]; tokens];
        let mut roles = [[Ext12M31::ZERO; 128]; 3];
        roles[1][7] = Ext12M31::from_i64(tokens as i64);
        roles[2][7] = roles[1][7] * Ext12M31::W;
        let short = (tokens == 69).then(|| ShoutD2Witness::from_winners(&winners).unwrap());
        let witness = short.as_ref().map(|s| (s, &point));
        check_public_moe_lookup(&winners, &rows, &roles, witness).unwrap();
        roles[2][7] -= Ext12M31::ONE;
        roles[2][8] += Ext12M31::ONE;
        assert_eq!(
            check_public_moe_lookup(&winners, &rows, &roles, witness),
            Err(MoeError::PushforwardResidueMismatch)
        );
    }
}

#[test]
fn nc8_non_causal_j_star_and_irope_and_kv_alignment_rejected() {
    let scores = [10i64, 25, 19, 999];
    // At query_i = 2, key 3 (score 999) is in the future (j* = 3 > i = 2) -> rejected!
    assert_eq!(
        verify_causal_attained_max(2, 3, 999, &scores),
        Err(IrError::NonCausalAttainedMax {
            query_i: 2,
            j_star: 3
        })
    );
    assert!(verify_causal_attained_max(2, 1, 25, &scores).is_ok());

    // NC-iRoPE-4 & NC-0124.
    assert_eq!(
        validate_irope_pair(0, 8_192, 8_191),
        Err(MoeError::CrossChunkIRoPeViolation {
            layer: 0,
            query_i: 8_192,
            key_j: 8_191,
        })
    );
    validate_irope_pair(3, 8_192, 8_191).unwrap();
    assert!(validate_irope_pair(3, 8_191, 8_192).is_err());
    // Individually legal coefficients can still exceed the joint Q14 limit.
    assert_eq!(
        oboro::moe::validate_rope_q14_table(&[16_384, 11_586], &[0, -11_586]),
        Err(MoeError::InvalidRopeCoefficient)
    );
    assert!(validate_kv_block_alignment(&[0, 1024, 1500]).is_err());
}

#[cfg(all(unix, feature = "proving"))]
#[test]
fn nc9_obro_header_and_payload_tamper_rejected_end_to_end() {
    use oboro::core::{sha512, ErrorCode, OboroErrorCode, TranscriptError, WireError};
    use oboro::pcs::UdrError;
    use oboro::{
        commit_model_cached, llama3_1_8b, llama4_maverick_17b_128e,
        prove_public_fixture_single_pass, verify_public_fixture_obp_bytes, ArithmeticProfile,
        MoeStepWitness, ObmCertificate, ObpProof, PrivateStepWitness, PublicStatement, RegimeFlags,
        VerifyError,
    };

    // Also sanity-check exact flip-card model blueprints.
    let m8b = llama3_1_8b();
    let mmav = llama4_maverick_17b_128e();
    assert_eq!(m8b.padded_m0_cells, 8_858_370_048);
    assert_eq!(mmav.total_matrix_params, 400_711_352_320);
    assert_eq!(mmav.active_matrix_params_with_emb, 17_184_194_560);

    let rows_j = 8usize;
    let cols_k = 16usize;
    let weights: Vec<i8> = (0..rows_j * cols_k)
        .map(|i| ((i as i32 * 7) - 40) as i8)
        .collect();
    let flags = RegimeFlags::default_zk_cached();

    let model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        flags,
        weights,
        rows_j,
        cols_k,
        5,
        2,
        9,
        2,
        871,
    )
    .unwrap();

    let cert = ObmCertificate::from_obm_bytes(&model.certificate.to_obm_bytes().unwrap()).unwrap();
    let stmt = PublicStatement {
        model: cert,
        epoch_index: 0,
        public_io_digest: sha512(b"dense-contraction-step"),
        world_b_numerator: 422_436,
    };

    let witness = PrivateStepWitness {
        activations_i16: (0..cols_k).map(|k| (k as i16) * 120 - 500).collect(),
        moe_router: None,
    };

    let proof = prove_public_fixture_single_pass(&model, &stmt, &witness).unwrap();
    let report = verify_public_fixture_obp_bytes(&stmt, &proof).unwrap();
    assert!(report.pq_qrom_bits >= 128.0);

    // Matching header and certificate bytes cannot advertise unsupported proof semantics.
    for (profile, bits) in [
        (ArithmeticProfile::ExactCqis16M31Td, flags.bits()),
        (ArithmeticProfile::NativeFp8Ziv, flags.bits()),
        (stmt.model.profile, flags.bits() | RegimeFlags::B_SYNC),
        (stmt.model.profile, flags.bits() | RegimeFlags::ACTIVE_MOE),
    ] {
        let flags = RegimeFlags::from_bits_checked(bits).unwrap();
        assert!(commit_model_cached(
            profile,
            flags,
            model.weights_s8.clone(),
            rows_j,
            cols_k,
            5,
            2,
            9,
            2,
            871,
        )
        .is_err());
        let mut unsupported = stmt.clone();
        unsupported.model.profile = profile;
        unsupported.model.flags = flags;
        let mut relabeled = proof.clone();
        relabeled[5] = profile as u8;
        relabeled[6] = bits;
        assert!(matches!(
            verify_public_fixture_obp_bytes(&unsupported, &relabeled),
            Err(VerifyError::MalformedPayload { .. }
                | VerifyError::Wire(WireError::InvalidRegimeCombination { .. }))
        ));
    }
    let mut routed = witness.clone();
    routed.moe_router = Some(MoeStepWitness {
        clamped_logits: [0; NUM_MAVERICK_EXPERTS],
        winner_expert: 0,
        max_score: 0,
    });
    assert!(prove_public_fixture_single_pass(&model, &stmt, &routed).is_err());

    // A weak externally supplied query budget must fail before transcript replay.
    let mut weak_stmt = stmt.clone();
    weak_stmt.model.q_open = 6;
    let weak_error = verify_public_fixture_obp_bytes(&weak_stmt, &proof).unwrap_err();
    assert_eq!(weak_error.code(), ErrorCode::TRAN_004);
    assert!(matches!(
        weak_error,
        VerifyError::Transcript(TranscriptError::InsufficientPqQromSecurity { .. })
    ));

    // Zero activations exercise the PSC-blinded digit-claim path.
    let zero_witness = PrivateStepWitness {
        activations_i16: vec![0i16; cols_k],
        moe_router: None,
    };
    let zero_proof_bytes = prove_public_fixture_single_pass(&model, &stmt, &zero_witness).unwrap();
    let parsed_zero = ObpProof::from_obp_bytes(&zero_proof_bytes, true).unwrap();
    assert_ne!(
        parsed_zero.digit_claims,
        [Ext12M31::ZERO, Ext12M31::ZERO],
        "expected fresh digit-claim blinds for this fixture"
    );
    assert!(verify_public_fixture_obp_bytes(&stmt, &zero_proof_bytes).is_ok());

    // Tampering .obm / statement to q_open = 0 must be rejected immediately (R-2 guard).
    let mut obm_zero_q = model.certificate.to_obm_bytes().unwrap();
    obm_zero_q[82..86].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        ObmCertificate::from_obm_bytes(&obm_zero_q),
        Err(VerifyError::Udr(UdrError::ZeroOpeningQueries))
    );
    let mut stmt_zero_q = stmt.clone();
    stmt_zero_q.model.q_open = 0;
    assert_eq!(
        verify_public_fixture_obp_bytes(&stmt_zero_q, &proof),
        Err(VerifyError::Udr(UdrError::ZeroOpeningQueries))
    );

    // Use the accepted proof so framing failures also exercise the verifier entry point.
    let section0_len = u32::from_le_bytes(proof[20..24].try_into().unwrap()) as usize;
    let section1 = 24 + section0_len;
    assert_eq!(proof[section1], 1);
    let unknown_flags = flags.bits() | 0x80;
    for (offset, value, expected) in [
        (4, 2, WireError::UnsupportedVersion { version: 2 }),
        (5, 6, WireError::UnknownProfile { profile: 6 }),
        (
            6,
            unknown_flags,
            WireError::InvalidRegimeFlags {
                flags: unknown_flags,
            },
        ),
        (
            6,
            flags.bits() & !RegimeFlags::ZK_TV0,
            WireError::MissingMandatoryZkTv0Flag,
        ),
        (7, 0xff, WireError::NonZeroReservedByte { byte: 0xff }),
        (
            section1,
            0,
            WireError::UnexpectedSectionId {
                expected: 1,
                actual: 0,
            },
        ),
        (
            section1 + 1,
            1,
            WireError::UnexpectedSectionFlags {
                section_id: 1,
                flags: 1,
            },
        ),
        (
            section1 + 3,
            1,
            WireError::NonZeroSectionReserved {
                section_id: 1,
                bytes: [0, 1],
            },
        ),
    ] {
        let mut bytes = proof.clone();
        bytes[offset] = value;
        assert_eq!(
            verify_public_fixture_obp_bytes(&stmt, &bytes),
            Err(VerifyError::Wire(expected))
        );
    }

    let actual = (proof.len() - 16) as u64;
    for declared in [actual - 1, actual + 1] {
        let mut bytes = proof.clone();
        bytes[8..16].copy_from_slice(&declared.to_le_bytes());
        assert_eq!(
            verify_public_fixture_obp_bytes(&stmt, &bytes),
            Err(VerifyError::Wire(WireError::PayloadLengthMismatch {
                declared,
                actual
            }))
        );
    }

    // Change the first sumcheck evaluation while retaining canonical section framing.
    let mut bad = ObpProof::from_obp_bytes(&proof, true).unwrap();
    bad.sumcheck_rounds[0][0] += Ext12M31::ONE;
    assert!(matches!(
        verify_public_fixture_obp_bytes(&stmt, &bad.to_obp_bytes().unwrap()),
        Err(VerifyError::SumcheckRoundConsistencyFailed { .. })
    ));

    // Small fully sampled trees can have no siblings. Their salts are still authenticated.
    let mut bad = ObpProof::from_obp_bytes(&proof, true).unwrap();
    let bundle = &mut bad.openings.segments[0];
    if let Some(sibling) = bundle.dedup_siblings.first_mut() {
        sibling[0] ^= 1;
    } else {
        bundle.leaf_salts[0][0] ^= 1;
    }
    assert!(matches!(
        verify_public_fixture_obp_bytes(&stmt, &bad.to_obp_bytes().unwrap()),
        Err(VerifyError::Merkle(_))
    ));
}

/// At the challenge-field boundary, adding p to a zero coefficient would preserve the residue.
#[test]
fn ext16_rejects_modular_alias_in_challenge_encoding() {
    use oboro::core::{Ext16M31, ExtensionField, M31_PRIME};

    let mut bytes = Ext16M31::ONE.to_le_bytes();
    bytes[60..64].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert_eq!(Ext16M31::read_le_bytes(&bytes), None);

    // (-1)^2 folds once to p + 1. Omitting the final subtraction would
    // give a noncanonical encoding of the same residue as 1.
    let minus_one = -M31::ONE;
    let scaled = Ext16M31::from_m31(minus_one).scale_m31(minus_one);
    assert_eq!(scaled, Ext16M31::ONE);
    let mut forged = scaled.to_le_bytes();
    forged[..4].copy_from_slice(&(M31_PRIME + 1).to_le_bytes());
    assert_eq!(Ext16M31::read_le_bytes(&forged), None);
}

#[test]
fn nc16_secret_debug_redaction() {
    use oboro::pcs::{SaltedMerkleTree512, SteleUMask};
    use std::fmt::Debug;

    fn render(value: &dyn Debug) -> [String; 4] {
        [
            format!("{value:?}"),
            format!("{value:#?}"),
            format!("{value:x?}"),
            format!("{value:#X?}"),
        ]
    }

    fn assert_redacted(value: &dyn Debug, canaries: &[u32]) {
        for output in render(value) {
            assert!(output.contains("<REDACTED>"));
            for &canary in canaries {
                let decimal = canary.to_string();
                let hex = format!("{canary:x}");
                // Match a whole number so a public SHA-512 prefix can include
                // the same two hex digits as a one-byte salt or weight.
                for word in output.split(|c: char| !c.is_ascii_alphanumeric()) {
                    let digits = word.strip_prefix("0x").unwrap_or(word);
                    assert!(digits != decimal && !digits.eq_ignore_ascii_case(&hex));
                }
            }
        }
    }

    const MASK: u32 = 0x1357_2468;
    const POLY: u32 = 0x2654_3abc;
    const SALT: u8 = 0xa5;
    const COEFFICIENT: u32 = 0x4543_2109;
    let mut ledger = MaskLedger::new(4);
    let no_slots = render(&ledger);
    let slot = ledger.register(0, MaskPayload::Scalar(Ext12M31::from_m31(M31::new(MASK))));
    assert_redacted(&ledger, &[MASK]);
    assert_eq!(render(&ledger), no_slots);
    ledger.consume_once(slot, 4, 0).unwrap();
    assert_eq!(render(&ledger), no_slots);

    let poly = Ext12M31::from_m31(M31::new(POLY));
    let mask = SteleUMask::new_checked(vec![vec![poly; 7]]).unwrap();
    assert_redacted(&mask, &[POLY]);
    let other_shape =
        SteleUMask::new_checked(vec![vec![Ext12M31::ZERO; 3], vec![poly; 3]]).unwrap();
    assert_eq!(render(&mask), render(&other_shape));

    let columns = vec![vec![M31::new(COEFFICIENT)]; 2];
    let tree = SaltedMerkleTree512::build(2, &columns, vec![[SALT; 64]; 2]).unwrap();
    assert_redacted(&tree, &[u32::from(SALT), COEFFICIENT]);
    for output in render(&tree) {
        assert!(!output.to_ascii_lowercase().contains(&"a5".repeat(64)));
    }

    #[cfg(feature = "proving")]
    {
        use oboro::{CertifiedModelArtifact, MoeStepWitness, ObmCertificate, PrivateStepWitness};

        const WEIGHT: i8 = 103;
        const ACTIVATION: i16 = 0x6543;
        const WINNER: usize = 113;
        const LOGIT: i64 = 0x4513;
        const MAX_SCORE: i64 = 0x6542;
        let router = MoeStepWitness {
            clamped_logits: [LOGIT; NUM_MAVERICK_EXPERTS],
            winner_expert: WINNER,
            max_score: MAX_SCORE,
        };
        let router_canaries = [WINNER as u32, LOGIT as u32, MAX_SCORE as u32];
        assert_redacted(&router, &router_canaries);

        let witness = PrivateStepWitness {
            activations_i16: vec![ACTIVATION; 17],
            moe_router: Some(router),
        };
        assert_redacted(&witness, &[ACTIVATION as u32, WINNER as u32]);
        let empty = PrivateStepWitness {
            activations_i16: vec![],
            moe_router: None,
        };
        assert_eq!(render(&witness), render(&empty));

        let mut artifact = CertifiedModelArtifact {
            certificate: ObmCertificate {
                profile: ArithmeticProfile::ExactCqis12M31WorldB,
                flags: RegimeFlags::default_zk_cached(),
                rows_j: 1,
                cols_k: 2,
                log_cols_c: 1,
                blowup_bits: 1,
                r_rand: 1,
                epochs_p: 1,
                q_open: 1,
                model_root: tree.root(),
            },
            weights_s8: vec![WEIGHT; 2],
            coeff_rows: columns.clone(),
            codeword_columns: columns,
            merkle_tree: tree,
        };
        assert_redacted(&artifact, &[WEIGHT as u32, COEFFICIENT, u32::from(SALT)]);
        let original = render(&artifact);
        artifact.weights_s8.push(WEIGHT);
        assert_eq!(render(&artifact), original);
    }
}

#[test]
fn nc9_q44_rejects_noncanonical_frontier_siblings_salts_and_source_geometry() {
    use oboro::pcs::merkle_q44::Q44OpeningBundle;
    use oboro::pcs::SaltedMerkleTree512;

    let columns: Vec<_> = (0..16).map(|i| vec![M31::new(i), M31::ONE]).collect();
    let salts = (0u8..16).map(|i| [i; 64]).collect();
    let tree = SaltedMerkleTree512::build(7, &columns, salts).unwrap();
    let queries = [0, 5, 6];
    let proof = tree.open_q44(4, &queries, &columns).unwrap();
    let verify = |bundle: &Q44OpeningBundle, source, rows| {
        SaltedMerkleTree512::verify_q44(&tree.root(), source, rows, 4, &queries, bundle)
    };
    verify(&proof, 7, 2).unwrap();

    // Only the lowest bit denotes an actual frontier subtree at depth=cap=4.
    // Recompute the claimed popcount so it alone cannot detect either flip.
    for bit in [0, 7] {
        let mut bad = proof.clone();
        bad.frontier_bitmap[0] ^= 1 << bit;
        bad.frontier_root_count = u64::from(bad.frontier_bitmap[0].count_ones());
        assert!(verify(&bad, 7, 2).is_err());
    }
    let mut bad = proof.clone();
    bad.frontier_root_count += 1;
    assert!(verify(&bad, 7, 2).is_err());

    let mut bad = proof.clone();
    bad.dedup_siblings.push([0; 64]);
    assert!(verify(&bad, 7, 2).is_err());
    let mut bad = proof.clone();
    bad.dedup_siblings.pop().unwrap();
    assert!(verify(&bad, 7, 2).is_err());
    let mut bad = proof.clone();
    bad.leaf_salts[0][31] ^= 1;
    assert!(verify(&bad, 7, 2).is_err());

    let mut bad = proof.clone();
    std::mem::swap(&mut bad.source_id, &mut bad.active_rows);
    assert!(verify(&bad, 7, 2).is_err());
    let mut bad = proof.clone();
    bad.source_id += 1;
    assert!(verify(&bad, bad.source_id, 2).is_err());
    let mut bad = proof;
    bad.active_rows += 1;
    for column in &mut bad.opened_columns {
        column.push(M31::ZERO);
    }
    assert!(verify(&bad, 7, bad.active_rows).is_err());
}

#[test]
fn sectioned_transcript_binds_the_relation_and_anchor_with_normalized_length() {
    use oboro::pcs::wire::{
        begin_single_matrix_transcript, proof::begin_sectioned_proof_transcript, PublicMatrixAnchor,
    };

    let header = ObroHeader::new(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        4000,
    );
    let anchor = PublicMatrixAnchor {
        model_manifest_digest: [1; 64],
        epoch: 2,
        world_b_numerator: 301,
        public_io_digest: [4; 64],
    };
    let challenge = |header: &ObroHeader, anchor: &PublicMatrixAnchor| {
        begin_single_matrix_transcript(header, anchor, &[5; 64])
            .unwrap()
            .squeeze_ext12(oboro::ChallengePhase::Sumcheck, b"r")
            .unwrap()
    };
    let expected = challenge(&header, &anchor);
    let mut different_length = header;
    different_length.payload_len += 128;
    assert_eq!(challenge(&different_length, &anchor), expected);
    for set in [
        (|a: &mut PublicMatrixAnchor| a.epoch += 1) as fn(&mut PublicMatrixAnchor),
        |a| a.world_b_numerator += 1,
        |a| a.model_manifest_digest[0] ^= 1,
        |a| a.public_io_digest[0] ^= 1,
    ] {
        let mut other = anchor.clone();
        set(&mut other);
        assert_ne!(challenge(&header, &other), expected);
    }
    let mut other = begin_sectioned_proof_transcript(&header, b"different-relation").unwrap();
    other
        .absorb_bytes(b"section0.public_matrix", &anchor.encode())
        .unwrap();
    other.absorb_phase1_root(b"wit_root", &[5; 64]).unwrap();
    assert_ne!(
        other
            .squeeze_ext12(oboro::ChallengePhase::Sumcheck, b"r")
            .unwrap(),
        expected
    );
}

#[test]
fn nc10_zero_pow_and_world_b_numerator_limits() {
    use oboro::core::TranscriptError;
    use oboro::{ChallengePhase, ErrorCode, OboroErrorCode, QromWorldBBudget, VerifyError};

    let mut tr = test_transcript(b"nc10-zero-pow", RegimeFlags::ZK_TV0);
    tr.absorb_phase1_root(b"wit_root", &[1; 64]).unwrap();
    tr.begin_lookup_phase(&[2; 64], 0).unwrap();
    tr.begin_claim_batch(1).unwrap();
    tr.absorb_virtual_claim(b"y", Ext12M31::ONE).unwrap();
    tr.squeeze_batch_rlc_challenge::<Ext12M31>(b"batch")
        .unwrap();
    for phase in [
        ChallengePhase::Sumcheck,
        ChallengePhase::Rlc,
        ChallengePhase::Sz,
        ChallengePhase::Mask,
    ] {
        let err = tr.squeeze_ext12_with_grind(phase, b"r", 20).unwrap_err();
        assert_eq!(err.code(), ErrorCode::TRAN_001);
        assert_eq!(
            err,
            TranscriptError::GrindForbiddenOnAlgebraicRound {
                phase,
                grind_bits: 20
            }
        );
        tr.squeeze_ext12_with_grind(phase, b"r", 0).unwrap();
    }

    assert!(
        QromWorldBBudget::evaluate_zero_pow(520_191)
            .unwrap()
            .security_bits
            >= 128.0
    );
    let (mut stmt, proof) = checked_in_public_demo();
    stmt.world_b_numerator = 520_192;
    let err = oboro::verify_public_fixture_obp_bytes(&stmt, proof).unwrap_err();
    assert_eq!(err.code(), ErrorCode::TRAN_003);
    assert_eq!(
        err,
        VerifyError::Transcript(TranscriptError::WorldBBudgetExceeded {
            total_numerator: 520_192,
            max_allowed: 520_191,
        })
    );
}

fn checked_in_public_demo() -> (oboro::PublicStatement, &'static [u8]) {
    let anchor = oboro::verifier::parse_public_matrix_anchor_json(include_bytes!(
        "../../../fuzz/corpus/fuzz_statement_json/demo-statement.json"
    ))
    .unwrap();
    let model = oboro::ObmCertificate::from_obm_bytes(include_bytes!(
        "../../../fuzz/corpus/fuzz_obm_decode/demo-manifest"
    ))
    .unwrap();
    let stmt = oboro::PublicStatement {
        model,
        epoch_index: u32::try_from(anchor.epoch).unwrap(),
        public_io_digest: anchor.public_io_digest,
        world_b_numerator: anchor.world_b_numerator,
    };
    (
        stmt,
        include_bytes!("../../../fuzz/corpus/fuzz_obp_decode/demo-proof"),
    )
}

#[test]
fn nc11_nc0630_per_level_opening_barrier_rejected() {
    use oboro::core::TranscriptError;
    use oboro::{ErrorCode, OboroErrorCode};

    for flags in [RegimeFlags::ZK_TV0, RegimeFlags::default_zk_cached().bits()] {
        let mut tr = test_transcript(b"nc11-storage", flags);
        tr.absorb_phase1_root(b"model_root", &[0; 64]).unwrap();
        tr.absorb_phase1_root(b"wit_root", &[1; 64]).unwrap();
        for level in 0..2 {
            let missing = |level| TranscriptError::OpeningBeforePcsRoot {
                expected_level: level,
            };
            let early = tr.squeeze_query_indices(level, b"open", 32, 4).unwrap_err();
            assert_eq!(early.code(), ErrorCode::TRAN_002);
            assert_eq!(early, missing(level));
            tr.absorb_pcs_level_root(level, b"level-root", &[level; 64])
                .unwrap();
            let wrong_level = tr
                .squeeze_query_indices(level + 1, b"open", 32, 4)
                .unwrap_err();
            assert_eq!(wrong_level.code(), ErrorCode::TRAN_002);
            assert_eq!(wrong_level, missing(level + 1));
            let draws = tr.squeeze_query_indices(level, b"open", 32, 4).unwrap();
            assert!(draws.len() == 4 && draws.iter().all(|index| *index < 32));
            let replay = tr.squeeze_query_indices(level, b"open", 32, 4).unwrap_err();
            assert_eq!(replay.code(), ErrorCode::TRAN_002);
            assert_eq!(replay, missing(level));
        }
    }
}

#[test]
fn nc13_udr_regime_and_verifier_query_floor() {
    use oboro::core::TranscriptError;
    use oboro::pcs::{PcsSoundnessRegime, UdrError};
    use oboro::{ErrorCode, OboroErrorCode, VerifyError};

    let schedule = |regime| PcsQuerySchedule::compute(regime, 32, 128, 360);
    schedule(PcsSoundnessRegime::UnconditionalPolicy3Udr).unwrap();
    for regime in [
        PcsSoundnessRegime::ConditionalJohnsonMcaSeparated,
        PcsSoundnessRegime::RefutedCapacityMca,
    ] {
        let err = schedule(regime).unwrap_err();
        assert_eq!(err.code(), ErrorCode::PCS_001);
        assert_eq!(err, UdrError::NonTcbRegimeRejected { regime });
    }

    // Admission checks the public configuration before replaying the immutable demo proof.
    let (mut stmt, proof) = checked_in_public_demo();
    stmt.model.q_open = 6;
    let confidential = oboro::verify_obp_bytes(&stmt, proof).unwrap_err();
    assert_eq!(confidential.code(), ErrorCode::VRFY_013);
    assert_eq!(confidential, VerifyError::ConfidentialProfileUnavailable);
    let public = oboro::verify_public_fixture_obp_bytes(&stmt, proof).unwrap_err();
    assert_eq!(public.code(), ErrorCode::TRAN_004);
    assert!(matches!(public, VerifyError::Transcript(
        TranscriptError::InsufficientPqQromSecurity { achieved_bits, required_bits }
    ) if achieved_bits < 128.0 && required_bits == 128.0));
}

#[test]
fn public_batch_requires_all_sync_claims_and_carries_async_rounds_between_axes() {
    use oboro::ir::BSyncClaimBatch;
    use oboro::pcs::public_async::{
        prove_public_async, replay_public_async, PublicAsyncError, PublicAsyncRequest,
        PublicAsyncStatement,
    };
    let mut tr = test_transcript(b"sync-order", RegimeFlags::B_SYNC);
    let mut sync = BSyncClaimBatch::bind_roots(&mut tr, 2, 2, 0, 1, &[[1; 64], [2; 64]]).unwrap();
    sync.absorb_blinded_claims(0, &[Ext12M31::ONE; 2]).unwrap();
    assert!(matches!(
        sync.squeeze_rb_and_beta(),
        Err(IrError::PreAbsorbChallengeOrderingViolation { .. })
    ));

    let weights = [1, 2, 3, 4];
    let expected_root = oboro::core::sha512(&[1, 2, 3, 4]);
    let request = |row, claim| PublicAsyncRequest {
        output_point: vec![Ext12M31::from_i64(row)],
        activations: vec![Ext12M31::ONE; 2],
        claim: Ext12M31::from_i64(claim),
    };
    let statement = PublicAsyncStatement {
        weight_root: expected_root,
        log_j: 1,
        log_k: 1,
        requests: vec![request(0, 3), request(1, 7)],
    };
    let mut proof = prove_public_async(&statement, &weights).unwrap();
    let opening = replay_public_async(&statement, &proof).unwrap();
    assert_eq!(opening.weight_root, expected_root);
    assert_eq!(
        opening.value,
        Ext12M31::ONE + opening.r_j[0] + opening.r_j[0] + opening.r_k[0]
    );
    proof.rounds[1][0] += Ext12M31::ONE;
    assert_eq!(
        replay_public_async(&statement, &proof),
        Err(PublicAsyncError::ClaimMismatch)
    );
}

#[test]
fn maverick_shout_preserves_final_token_block_and_rejects_first_padded_id() {
    use oboro::moe::{VocabShoutD3Witness, Vocabulary};
    use oboro::{ErrorCode, OboroErrorCode};

    let tokens: Vec<u32> = (201_984..202_048).collect();
    let model = Vocabulary::Maverick;
    let mut witness = VocabShoutD3Witness::from_tokens(model, &tokens).unwrap();
    let point: Vec<_> = (0..model.bits())
        .map(|bit| Ext12M31::from_i64((202_047 >> bit) & 1))
        .collect();
    let weights = [Ext12M31::ONE; 64];
    assert_eq!(
        witness
            .weighted_selector_mle(model, &tokens, &weights, &point)
            .unwrap(),
        Ext12M31::ONE
    );

    // At high digit 49, 202,047 has (middle, low) = (20, 63).
    // The following one-hot pair (21, 0) encodes the first padded token.
    let last = tokens.len() - 1;
    witness.d1[last][20] = M31::ZERO;
    witness.d1[last][21] = M31::ONE;
    witness.d0[last][63] = M31::ZERO;
    witness.d0[last][0] = M31::ONE;
    let err = witness
        .weighted_selector_mle(model, &tokens, &weights, &point)
        .unwrap_err();
    assert_eq!(err, MoeError::TokenOutOfVocabulary);
    assert_eq!(err.code(), ErrorCode::MOE_015);
}

#[test]
fn selected_head_tournament_rejects_a_later_tied_chunk_and_an_oov_loser() {
    use oboro::moe::{verify_subvocab_argmax_tournament, SubVocabArgmaxClaim, Vocabulary};

    for (model, count, last_chunk_size) in [
        (Vocabulary::Llama3_8B, 2usize, 62_720u16),
        (Vocabulary::Maverick, 4, 5_440),
    ] {
        let last = count - 1;
        let mut chunks: Vec<_> = (0..count)
            .map(|index| SubVocabArgmaxClaim {
                chunk_idx: index as u8,
                local_argmax_idx: 11,
                local_max_logit: i16::MIN,
            })
            .collect();
        chunks[0].local_max_logit = i16::MAX;
        chunks[last].local_max_logit = i16::MAX;
        verify_subvocab_argmax_tournament(model.size(), &chunks, 11, i16::MAX).unwrap();
        let later_id = ((last as u32) << 16) + 11;
        assert_eq!(
            verify_subvocab_argmax_tournament(model.size(), &chunks, later_id, i16::MAX),
            Err(MoeError::InvalidSubVocabArgmax)
        );

        chunks[last].local_max_logit = i16::MIN;
        chunks[last].local_argmax_idx = last_chunk_size;
        assert_eq!(
            verify_subvocab_argmax_tournament(model.size(), &chunks, 11, i16::MAX),
            Err(MoeError::TokenOutOfVocabulary)
        );
    }
}

#[test]
fn nc_0500_through_0506_public_attention_row_and_group_checks() {
    use oboro::ir::attention::{AttentionScoreBounds, PublicAttentionRow};
    use oboro::moe::{attention::validate_gqa_group, Vocabulary};
    let bounds = AttentionScoreBounds::new(-8, 8).unwrap();
    let mut scores = vec![2; 1026];
    scores[1024] = 3;
    let mut weights = vec![1u16; 1026];
    weights[1025] = 0;
    let make = || PublicAttentionRow {
        query_i: 1024,
        j_star: 1024,
        claimed_max: 3,
        scores: &scores,
        probabilities: &weights,
        block_sums: &[1024, 1],
        partition_sum: 1025,
    };
    make().verify(bounds).unwrap();

    let mut future = weights.clone();
    future[1025] = 17;
    assert_eq!(
        PublicAttentionRow {
            probabilities: &future,
            ..make()
        }
        .verify(bounds),
        Err(IrError::InvalidAttentionPartition)
    ); // 0500
    assert!(matches!(
        PublicAttentionRow {
            j_star: 0,
            claimed_max: 2,
            ..make()
        }
        .verify(bounds),
        Err(IrError::SuboptimalAttentionMax { .. })
    )); // 0501
    assert!(matches!(
        PublicAttentionRow {
            claimed_max: 4,
            ..make()
        }
        .verify(bounds),
        Err(IrError::UnattainedAttentionMax { .. })
    )); // 0502
    for wrong_total in [1024, 1026] {
        assert_eq!(
            PublicAttentionRow {
                partition_sum: wrong_total,
                ..make()
            }
            .verify(bounds),
            Err(IrError::InvalidAttentionPartition)
        ); // 0503
    }
    for (model, h) in [(Vocabulary::Llama3_8B, 4), (Vocabulary::Maverick, 5)] {
        validate_gqa_group(model, h, 1).unwrap();
        assert_eq!(
            validate_gqa_group(model, h, 0),
            Err(MoeError::InvalidAttentionGeometry)
        ); // 0504
    }
    for wrong_blocks in [[0, 1], [1023, 2]] {
        assert_eq!(
            PublicAttentionRow {
                block_sums: &wrong_blocks,
                ..make()
            }
            .verify(bounds),
            Err(IrError::InvalidAttentionPartition)
        ); // 0505
    }
    assert!(matches!(
        PublicAttentionRow {
            j_star: 1025,
            ..make()
        }
        .verify(bounds),
        Err(IrError::NonCausalAttainedMax { .. })
    )); // 0506

    let low = -(1i64 << 30);
    let high = (1i64 << 30) - 100;
    assert_eq!(M31::from_i64(low - high), M31::from_i64(99));
    assert!(AttentionScoreBounds::new(low, high).is_err());
    let row = PublicAttentionRow {
        query_i: 1,
        j_star: 0,
        claimed_max: low,
        scores: &[low, high],
        probabilities: &[1, 2],
        block_sums: &[3],
        partition_sum: 3,
    };
    assert_eq!(row.verify(bounds), Err(IrError::AttentionScoreOutOfRange));
}

#[test]
fn nc_0124_public_kv_rejects_shifted_blocks_and_padded_decode_queries() {
    use oboro::moe::{
        eval_prefix_trie_causal_mask_mle, validate_dlsm_kv_merge, DlsmKvBlockDescriptor,
        PrefixTrieClusterHeader, PublicKvCheckpoint, RectangularAttentionPlan, Vocabulary,
        KV_BLOCK_ALIGNMENT,
    };

    let empty = PublicKvCheckpoint::empty([1; 64], [2; 32], [3; 32], 0, 1).unwrap();
    let prefix = empty
        .append(&empty.root(), 0, &[7; 1024], &[-5; 1024])
        .unwrap();
    let next = prefix
        .append(&prefix.root(), prefix.len(), &[1, 2, 3], &[4, 5, 6])
        .unwrap();
    let block = prefix.blocks().next().unwrap();
    let shifted = DlsmKvBlockDescriptor {
        start_key_abs: next.len(),
        ..block.clone()
    };
    assert_eq!(
        validate_dlsm_kv_merge(&block, &shifted),
        Err(MoeError::MisalignedKvBlockBoundary {
            block_start_key: 1027,
            alignment: KV_BLOCK_ALIGNMENT
        })
    );

    let plan = RectangularAttentionPlan::new(Vocabulary::Llama3_8B, 0, prefix.len(), 3).unwrap();
    assert_eq!(plan.key_range_at(1026).unwrap(), 0..1027);
    assert_eq!(
        plan.key_range_at(1027),
        Err(MoeError::InvalidAttentionGeometry)
    );

    let header = PrefixTrieClusterHeader {
        trie_edge_id: next.edge_id(),
        t_sys: prefix.len(),
        t_suf: next.len() - prefix.len(),
        fixed_fanout: 1,
        kv_sys_root: prefix.content_root(),
        kv_prev_root: prefix.root(),
        kv_next_root: next.root(),
    };
    let k0 = [Ext12M31::ZERO; 11];
    let last = [Ext12M31::ZERO, Ext12M31::ONE]; // suffix query 2, absolute position 1026
    let padding = [Ext12M31::ONE, Ext12M31::ONE]; // suffix query 3
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&header, &last, &k0).unwrap(),
        Ext12M31::ONE
    );
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&header, &padding, &k0).unwrap(),
        Ext12M31::ZERO
    );
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&header, &last[..1], &k0),
        Err(MoeError::InvalidKvGeometry)
    );
}

#[test]
fn nc_1342_both_public_selector_points_and_values_are_required() {
    use oboro::ir::bdt_gkr::{
        PublicSelectorMember, PublicSelectorPlan, PublicSelectorRead, SelectedProductEndpointClaims,
    };
    // The independently registered Boolean column [0,1] has MLE sigma(x)=x.
    let plan = PublicSelectorPlan::new(
        1,
        &[PublicSelectorMember {
            offset: 0,
            local_bits: 1,
            source_bits: 1,
            source_block: 0,
            selector: Some(PublicSelectorRead {
                bit_sources: &[0],
                entries: &[false, true],
            }),
        }],
    )
    .unwrap();
    let orig = Ext12M31::W;
    let fin = Ext12M31::W + Ext12M31::ONE;
    let original = SelectedProductEndpointClaims {
        orig_point: vec![orig],
        orig_claim_0: orig,
        fin_point: vec![fin],
        fin_claim_1: fin,
    };
    let check = |claim: &_| plan.verify_endpoints(&[orig], &[fin], claim);
    check(&original).unwrap();
    let other = Ext12M31::ZERO;
    for changed in [
        SelectedProductEndpointClaims {
            orig_claim_0: other,
            ..original.clone()
        },
        SelectedProductEndpointClaims {
            fin_claim_1: other,
            ..original.clone()
        },
        SelectedProductEndpointClaims {
            orig_point: vec![other],
            orig_claim_0: other,
            ..original.clone()
        },
        SelectedProductEndpointClaims {
            fin_point: vec![other],
            fin_claim_1: other,
            ..original
        },
    ] {
        assert_eq!(check(&changed), Err(IrError::Nc1342SelectorMismatch));
    }
}

#[test]
fn nc14_public_fraction_layer_rejects_relabelled_branches_and_forged_cubics() {
    use oboro::ir::bdt_gkr::{
        CheckInstanceId, ColData, PublicFractionSide, PublicFractionTree, PublicRangeCheck,
        PublicRangeRows,
    };
    let mut ids: Vec<i32> = (0..41).map(|i| i / 8 + i % 2).collect();
    let mut counts = [M31::ZERO; 41];
    for &value in &ids {
        counts[value as usize] += M31::ONE;
    }
    let input = ColData::Narrow(ids.clone());
    let id = CheckInstanceId((1 << 32) + 7);
    let plan = [PublicRangeCheck {
        id,
        start: 0,
        positions: 41,
        table_len: 41,
    }];
    let rows = [PublicRangeRows {
        id,
        start: 0,
        queries: &input,
        counts: &counts,
    }];
    let begin = |flags, side| {
        PublicFractionTree::<Ext12M31>::begin(
            test_transcript(b"nc14/fractions", flags),
            42,
            &plan,
            &rows,
            0,
            side,
        )
    };
    let regular = || begin(0, PublicFractionSide::Queries).unwrap();
    let (proof, end) = regular().prove().unwrap();
    assert_eq!(
        proof.iter().map(|p| p.rounds.len()).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(regular().verify(&proof).unwrap().claim, end.claim);
    // Swapping children preserves both parent gate identities. The authorized
    // clear source fixes the two endpoints individually, including their order.
    let mut swapped = proof.clone();
    swapped[0].children.swap(0, 1);
    assert!(matches!(
        regular().verify(&swapped),
        Err(IrError::InvalidLookup { .. })
    ));
    // Reciprocal scaling preserves the numerator and denominator of the join.
    let mut scaled = proof.clone();
    let pair = &mut scaled[2].children;
    pair[0].numerator += pair[0].numerator;
    pair[0].denominator += pair[0].denominator;
    pair[1].numerator = pair[1].numerator.halve();
    pair[1].denominator = pair[1].denominator.halve();
    assert!(matches!(
        regular().verify(&scaled),
        Err(IrError::InvalidLookup { .. })
    ));
    let mut changed = proof.clone();
    let cubic = &mut changed[1].rounds[0];
    cubic[0] += Ext12M31::ONE;
    cubic[1] -= Ext12M31::ONE;
    assert!(matches!(
        regular().verify(&changed),
        Err(IrError::InvalidLookup { .. })
    ));
    assert!(regular().verify(&proof[..2]).is_err());
    assert!(begin(0, PublicFractionSide::Multiplicities)
        .unwrap()
        .verify(&proof)
        .is_err());
    // Within an eight-leaf group this permutation preserves its rational
    // function at every alpha. The original epoch fixes the ordered rows
    // before alpha is sampled, so a proof from the previous order must fail.
    ids.swap(0, 1);
    let reordered = ColData::Narrow(ids);
    let other_rows = [PublicRangeRows {
        id,
        start: 0,
        queries: &reordered,
        counts: &counts,
    }];
    let other = PublicFractionTree::<Ext12M31>::begin(
        test_transcript(b"nc14/fractions", 0),
        42,
        &plan,
        &other_rows,
        0,
        PublicFractionSide::Queries,
    )
    .unwrap();
    assert!(other.verify(&proof).is_err());
    assert!(begin(RegimeFlags::ZK_TV0, PublicFractionSide::Queries).is_err());
    assert!(begin(RegimeFlags::B_SYNC, PublicFractionSide::Queries).is_err());
}

#[test]
fn nc14_one_shared_prefix_reveals_two_rows_with_identical_folded_weights() {
    use oboro::pcs::circle::eval_circle_coeff_row;
    use oboro::pcs::CirclePoint;

    let point = CirclePoint::subgroup_generator(7).unwrap();
    let inv_xy = (point.x * point.y).inv().unwrap();
    let mut ledger = MaskLedger::<Ext12M31>::new(17);
    let common = [9, 17, -11].map(M31::from_i64);
    let slot = ledger.register(0, MaskPayload::BaseCoeffRow(common.to_vec()));
    assert_eq!(ledger.consume_base_row_once(slot, 17, 0).unwrap(), common);
    assert_eq!(
        ledger.consume_base_row_once(slot, 17, 0).unwrap_err(),
        MaskLedgerError::DoubleReadLeakTv1 { slot }
    );
    ledger.finalize_epoch().unwrap();
    let open = |weight| {
        let row = [common[0], common[1], common[2], M31::from_i64(weight)];
        eval_circle_coeff_row(&row, 2, point)
    };
    // These sources give the same fold at r_high = 1/2. If a dishonest
    // entropy provider copies the prefix into both rows, one raw column
    // identifies the hidden difference for every value of that prefix.
    for ((a, b), diff) in [((5, -3), 8), ((1, 1), 0)] {
        assert_eq!((M31::from_i64(a) + M31::from_i64(b)).halve(), M31::ONE);
        assert_eq!((open(a) - open(b)) * inv_xy, M31::from_i64(diff));
    }
}

#[test]
fn nc14_four_openings_recover_the_signed_cell_of_an_overbudget_circle_row() {
    use oboro::pcs::circle::eval_circle_coeff_row;
    use oboro::pcs::mask_prefix::{MaskPrefixError, MaskPrefixLayout};
    use oboro::pcs::CirclePoint;

    let generator = CirclePoint::subgroup_generator(7).unwrap();
    let other = generator.mul_scalar(3);
    let layout = MaskPrefixLayout::new(1, 2, 6, 0, 1, 3).unwrap();
    assert_eq!((layout.mask_len(), layout.query_budget()), (3, 3));
    for (prefix, secret) in [([3, 11, 17], 5), ([19, 23, 29], -7)] {
        let row = [prefix[0], prefix[1], prefix[2], secret].map(M31::from_i64);
        let signed_slope = |point: CirclePoint| {
            let pos = eval_circle_coeff_row(&row, 2, point);
            let neg = eval_circle_coeff_row(&row, 2, point.conjugate());
            (pos - neg) * (point.y + point.y).inv().unwrap()
        };
        // In the physical [1, y, x, xy] row the conjugate differences are b + d*x.
        let recovered = (signed_slope(generator) - signed_slope(other))
            * (generator.x - other.x).inv().unwrap();
        assert_eq!(recovered, M31::from_i64(secret));
    }
    assert!(matches!(
        MaskPrefixLayout::new(1, 2, 6, 0, 1, 4),
        Err(MaskPrefixError::Tail(TailError::ColumnCapacityExceeded {
            l_msg: 1,
            r_rand: 5,
            capacity: 4,
        }))
    ));
}

#[test]
fn nc14_bare_quadratic_mask_product_distinguishes_equal_product_children() {
    use oboro::core::Ext16M31;
    use oboro::core::{wire::WireCursor, ExtensionField, WireError};
    use oboro::pcs::wire::{ObpProof, VerifyError};

    fn view<F: ExtensionField>(gamma: F, alpha: F) -> [F; 3] {
        let [a, b, other_a, other_b] = [2, 3, 1, 6].map(F::from_i64);
        assert_eq!(a * b, other_a * other_b);
        let matches =
            |a: F, b: F, [x, y, product]: [F; 3]| (x - a) * (y - b) == gamma * gamma * product;
        let observe = |beta| [a + gamma * alpha, b + gamma * beta, alpha * beta];
        // At fixed gamma and alpha exactly one beta passes both candidate tests.
        let collision = F::from_i64(3) * (alpha + gamma.inv().unwrap());
        assert!(matches(other_a, other_b, observe(collision)));
        let observations = observe(collision + F::ONE);
        assert!(matches(a, b, observations));
        assert!(!matches(other_a, other_b, observations));
        observations
    }

    let values = view(Ext12M31::W, Ext12M31::W + Ext12M31::ONE);
    view(Ext16M31::Z, Ext16M31::Z + Ext16M31::ONE);
    let mut proof =
        include_bytes!("../../../fuzz/corpus/fuzz_obp_decode/compact-structure").to_vec();
    ObpProof::from_obp_bytes(&proof, true).unwrap();
    let (header, payload) = ObroHeader::decode_prefix(&proof, true).unwrap();
    let mut reader = WireCursor::new(payload);
    for id in 0..3 {
        reader.read_section_allowing_flags(id, 1).unwrap();
    }
    let section = proof.len() - reader.remaining();
    let (_, body) = reader.read_section(3).unwrap();
    let original_len = body.remaining();
    let count = section + 8 + original_len - 12;
    let mut record = Vec::new();
    for x in values {
        x.write_le_bytes(&mut record);
    }
    proof[count..count + 4].copy_from_slice(&1u32.to_le_bytes());
    let new_len = original_len + record.len();
    proof[section + 4..section + 8].copy_from_slice(&(new_len as u32).to_le_bytes());
    proof.splice(count + 4..count + 4, record);
    let payload_len = (proof.len() - 16) as u64;
    proof[..16]
        .copy_from_slice(&ObroHeader::new(header.profile, header.flags, payload_len).encode());
    assert!(matches!(
        ObpProof::from_obp_bytes(&proof, true),
        Err(VerifyError::Wire(WireError::InvalidRegimeCombination {
            reason: "nonempty BDT-GKR transcript is unsupported"
        }))
    ));
}

#[test]
fn nc_g4e_public_residual_stitch_binds_every_source_row_and_its_context() {
    use oboro::ir::cqis::{CarriedResidual2Limb, ResidualBoundary, ResidualPacking};
    let packing = ResidualPacking::Low16High8;
    let expected = ResidualBoundary {
        model_manifest_digest: [10; 64],
        lut_digest: [8; 64],
        ir_static_digest: [1; 64],
        session_id: [2; 32],
        edge_id: [3; 32],
        epoch: 4,
        boundary_layer: 3,
        first_token: 17,
        tokens: 2,
        width: 2,
        packing,
    };
    let mut rows = [-1, 0, 1, 8_388_607].map(|v| packing.encode(v).unwrap());
    let previous = expected.public_digest(&rows).unwrap();
    assert!(expected.verify_input(&previous, &rows).is_ok());
    for changed in [
        ResidualBoundary {
            model_manifest_digest: [7; 64],
            ..expected
        },
        ResidualBoundary {
            lut_digest: [7; 64],
            ..expected
        },
    ] {
        assert!(changed.verify_input(&previous, &rows).is_err());
    }
    let other = ResidualBoundary {
        boundary_layer: 4,
        ..expected
    };
    assert!(other.verify_input(&previous, &rows).is_err());
    rows.swap(1, 2);
    assert!(expected.verify_input(&previous, &rows).is_err());
    rows.swap(1, 2);
    rows[0] = CarriedResidual2Limb::Low8High16 { low: 255, high: -1 };
    assert!(expected.verify_input(&previous, &rows).is_err());
    assert!(ResidualBoundary {
        first_token: u32::MAX,
        ..expected
    }
    .public_digest(&rows)
    .is_err());
}

#[test]
fn nc_e503_biased_reciprocal_root_carry_is_checked_in_the_integer_equations() {
    use oboro::ir::rmsnorm::rsqrt::RsqrtCarryWitness;
    let mut witness = RsqrtCarryWitness::for_mantissa(16_384).unwrap();
    assert_eq!(witness.lower_carries[2], 193);
    assert!(witness.verify(16_384).is_ok());
    witness.lower_carries[2] = 0;
    assert!(witness.verify(16_384).is_err());
}

#[test]
fn nc15_public_bf16_midpoint_sticky_tail_and_attained_exponent() {
    use oboro::ir::native_fp::{verify_public_bf16_dot, NativeFpError};
    let ones = [0x3f80; 3];
    for (tail, expected, other) in [(0, 0x3f80, 0x3f81), (0x2b80, 0x3f81, 0x3f80)] {
        // 1 + 2^-8 is the even-lower midpoint; adding 2^-40 crosses it.
        let row = [0x3f80, 0x3b80, tail];
        assert_eq!(
            verify_public_bf16_dot(&row, &ones, expected, Some(254)),
            Ok(())
        );
        assert_eq!(
            verify_public_bf16_dot(&row, &ones, other, Some(254)),
            Err(NativeFpError::ClaimMismatch)
        );
        assert_eq!(
            verify_public_bf16_dot(&row, &ones, expected, Some(253)),
            Err(NativeFpError::AnchorMismatch)
        );
    }
    assert_eq!(
        verify_public_bf16_dot(&[0x8001], &[0x0001], 0, Some(2)),
        Err(NativeFpError::ClaimMismatch)
    );
    for non_finite in [0x7f80, 0xff80, 0x7fc1] {
        assert_eq!(
            verify_public_bf16_dot(&[non_finite], &[0], 0, None),
            Err(NativeFpError::NonFinite)
        );
        assert_eq!(
            verify_public_bf16_dot(&[0], &[0], non_finite, None),
            Err(NativeFpError::NonFinite)
        );
    }
}

#[test]
fn public_native_projection_errors_preserve_the_sdk_code() {
    use oboro::ir::native_fp::NativeFpError;
    use oboro::{ErrorCode, OboroError, OboroErrorCode};
    for (error, code) in [
        (NativeFpError::ClaimMismatch, ErrorCode::IR_010),
        (NativeFpError::NonFinite, ErrorCode::IR_025),
        (NativeFpError::AnchorMismatch, ErrorCode::IR_025),
    ] {
        let wrapped = OboroError::from(error);
        assert_eq!(wrapped.code(), code);
        assert!(!wrapped.is_retryable());
    }
}

#[test]
fn nc15_public_unary_half_ulp_is_checked_at_every_served_position() {
    use oboro::ir::native_fp::{Bf16Unary, NativeFpError};
    use oboro::{ErrorCode, OboroError, OboroErrorCode};

    // Both sides of the binade boundary are valid for exp(-3/1024).
    let inputs = [0xbb40, 0x3b80, 0xbb40];
    let served = [0x3f7f, 0x3f81, 0x3f80];
    assert!(Bf16Unary::Exp.check_rows(&inputs, &served).is_ok());
    for i in 0..served.len() {
        let mut changed = served;
        changed[i] += 3;
        let err = Bf16Unary::Exp.check_rows(&inputs, &changed).unwrap_err();
        assert_eq!(err, NativeFpError::EnclosureMismatch);
        assert_eq!(OboroError::from(err).code(), ErrorCode::IR_026);
    }
    assert_eq!(
        Bf16Unary::Exp.check_rows(&inputs, &served[..2]),
        Err(NativeFpError::Shape)
    );
    for operation in [Bf16Unary::Exp, Bf16Unary::Sigmoid, Bf16Unary::Silu] {
        assert_eq!(operation.check(0, 0x7f80), Err(NativeFpError::NonFinite));
        assert_eq!(operation.check(0xffc1, 0), Err(NativeFpError::NonFinite));
    }
}

#[path = "support/interlevel.rs"]
mod interlevel;

#[path = "support/recursive_circle.rs"]
mod recursive_circle;

#[test]
fn nc_interlevel_sumcheck_binds_successor_and_both_openings() {
    use interlevel::{check_two_levels, cpu_columns};
    use oboro_core::Ext16M31;
    check_two_levels::<Ext12M31>(ArithmeticProfile::ExactCqis12M31WorldB, 1, 8, cpu_columns);
    check_two_levels::<Ext16M31>(ArithmeticProfile::ExactCqis16M31Td, 1, 8, cpu_columns);
    // Two row bits exercise round order on a successor with a different coset.
    check_two_levels::<Ext16M31>(ArithmeticProfile::ExactCqis16M31Td, 2, 9, cpu_columns);
}

#[cfg(feature = "proving")]
#[path = "support/bf16_projection.rs"]
mod bf16_projection;

#[path = "support/bf16_prefix.rs"]
mod bf16_prefix;

#[cfg(feature = "proving")]
#[path = "support/bf16_device_contractions.rs"]
mod bf16_device_contractions;

#[test]
fn nc_public_causal_replay_rejects_swapped_layer_traces_before_the_next_projection() {
    use oboro::ir::native_fp::NativeFpError;
    use oboro::public_bf16_singleton::{
        BlockAudit, CausalSequence, NormRole, ProjectionRole, SingletonShape, SingletonSource,
    };

    // Every residual and projection is identical. The layer index in the
    // trace must still distinguish all four lanes. A caller that validates
    // one audit at a time must see its failure before the next projection.
    #[derive(Default)]
    struct CheckedSource {
        expected: Vec<BlockAudit>,
        projections: usize,
    }
    impl SingletonSource for CheckedSource {
        type Error = NativeFpError;
        fn embedding(&mut self, _: u32) -> Result<Vec<u16>, Self::Error> {
            Ok(vec![0; 128])
        }
        fn norm(&mut self, _: NormRole) -> Result<Vec<u16>, Self::Error> {
            Ok(vec![0x3f80; 128])
        }
        fn project(
            &mut self,
            _: ProjectionRole,
            _: &[u16],
            rows: usize,
        ) -> Result<Vec<u16>, Self::Error> {
            self.projections += 1;
            Ok(vec![0; rows])
        }
        fn completed_block(&mut self, audit: &BlockAudit) -> Result<(), Self::Error> {
            if !self.expected.is_empty() && self.expected.get(audit.layer) != Some(audit) {
                return Err(NativeFpError::ClaimMismatch);
            }
            Ok(())
        }
    }
    let shape = SingletonShape {
        layers: 4,
        width: 128,
        ffn_width: 128,
        query_heads: 1,
        kv_heads: 1,
        head_width: 128,
        vocabulary_size: 2,
    };
    let new = || CausalSequence::new(&shape, 1e-5_f32.to_bits()).unwrap();
    let expected = new()
        .append(0, &mut CheckedSource::default())
        .unwrap()
        .blocks;
    assert_eq!(expected[0].state_sha512, expected[3].state_sha512);
    assert_ne!(expected[0].trace_sha512, expected[3].trace_sha512);
    let mut source = CheckedSource {
        expected,
        projections: 0,
    };
    let mut graph = new();
    let swap = |blocks: &mut [BlockAudit]| {
        let (head, tail) = blocks.split_at_mut(3);
        std::mem::swap(&mut head[0].trace_sha512, &mut tail[0].trace_sha512);
    };
    swap(&mut source.expected);
    assert!(matches!(
        graph.append(0, &mut source),
        Err(NativeFpError::ClaimMismatch)
    ));
    assert_eq!(source.projections, 7);
    swap(&mut source.expected);
    let retry = graph.append(0, &mut source).unwrap();
    assert_eq!(retry.blocks, source.expected);
}

#[test]
fn nc_public_singleton_rejects_source_swaps_and_incomplete_vocabulary() {
    use oboro::ir::native_fp::Bf16DigitGrid;
    use oboro::public_bf16_model::{
        projection_role, tile_templates, ModelRegistry, NORM_COUNT, PROJECTION_COUNT,
    };
    use oboro::{OboroError, VerifyError};
    let width = oboro::llama3_1_8b().d_model;
    let norms = vec![vec![0x3f80; width]; NORM_COUNT];
    let grid = Bf16DigitGrid::from_descriptor(-16, 6).unwrap();
    let mut projections: Vec<_> = (0..PROJECTION_COUNT)
        .map(|slot| tile_templates(projection_role(slot).unwrap(), grid, [slot as u8; 64]).unwrap())
        .collect();
    // Q and O have identical extents. A replacement must fail on its registered
    // role and tile IDs, before checking the synthetic raw inventory digest.
    projections.swap(0, 3);
    assert!(matches!(
        ModelRegistry::seal([0; 64], [0; 64], norms.clone(), projections.clone()),
        Err(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "projection tile differs from canonical role or geometry"
        }))
    ));
    projections.swap(0, 3);
    projections.last_mut().unwrap().pop().unwrap();
    assert!(matches!(
        ModelRegistry::seal([0; 64], [0; 64], norms, projections),
        Err(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "incorrect model tile count"
        }))
    ));
}

#[test]
fn nc_maverick_expert_substitution_rejected_against_independent_raw_inventory() {
    use oboro::core::sha512;
    use oboro::ir::native_fp::Bf16DigitGrid;
    use oboro::public_bf16_maverick::{FfnMatrix::Gate, ProjectionRole::Routed};
    use oboro::public_bf16_maverick_model::{
        projection_role, projection_slot, tile_templates, MaverickActiveRegistry,
        MaverickRawInventory, RegisteredProjection, INVENTORY_BYTES, NORM_COUNT, PROJECTION_COUNT,
    };
    use oboro::{OboroError, VerifyError};
    let route = [3; 24];
    let row = vec![0x3f80u16; 5120];
    let raw = sha512(&row.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let mut inventory = b"OBMI\x01\0\0\0".to_vec();
    for _ in 0..459 {
        inventory.extend(raw);
    }
    let banks = inventory.len();
    inventory.resize(INVENTORY_BYTES, 0);
    // Experts 3 and 4 have identical dimensions but distinct physical bytes.
    inventory[banks + 64 * 3..banks + 64 * 4].fill(3);
    inventory[banks + 64 * 4..banks + 64 * 5].fill(4);
    let pin = sha512(&inventory);
    let ledger = MaverickRawInventory::decode(&inventory, pin).unwrap();
    let grid = Bf16DigitGrid::from_words(&[0x3f80]).unwrap();
    let mut sources: Vec<_> = (0..PROJECTION_COUNT)
        .map(|i| {
            let role = projection_role(i, &route).unwrap();
            RegisteredProjection {
                physical_sha512: ledger.projection(role).unwrap(),
                tiles: tile_templates(role, grid, raw).unwrap(),
            }
        })
        .collect();
    let norms = vec![row; NORM_COUNT];
    MaverickActiveRegistry::seal(
        &inventory,
        pin,
        route,
        raw,
        [0; 64],
        norms.clone(),
        sources.clone(),
    )
    .unwrap();
    sources[projection_slot(Routed(1, 3, Gate)).unwrap()].physical_sha512 =
        ledger.projection(Routed(1, 4, Gate)).unwrap();
    assert!(matches!(
        MaverickActiveRegistry::seal(&inventory, pin, route, raw, [0; 64], norms, sources),
        Err(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "Maverick projection differs from physical source inventory"
        }))
    ));
}

#[cfg(feature = "proving")]
#[test]
fn nc_public_pair_rejects_receipts_from_another_position_prefix_or_mode() {
    use oboro::core::{sha512, WireLimits};
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16ProjectionContractions;
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::prover::native_projection::Bf16DigitSource;
    use oboro::public_bf16_model::{pair_request_sha512, request_sha512};
    use oboro::public_bf16_projection::{
        Bf16ProjectionAnchor, PublicBf16Projection, PublicProjectionContext,
    };

    let tokens = [42, 42];
    let request = |t, p| pair_request_sha512(t, p).unwrap();
    assert!(pair_request_sha512(tokens, 2).is_err());
    assert!(pair_request_sha512([42, 128256], 0).is_err());
    let mut context = PublicProjectionContext {
        registry_sha512: [8; 64],
        request_sha512: request(tokens, 1),
        source_slot: 0,
        output_row_offset: 0,
    };
    let weights = [0x3f80u16; 64];
    let input = [0x3f80; 8];
    let contractions = Bf16ProjectionContractions::from_operands(&weights, &input).unwrap();
    let level = |level, log_rows, log_cols| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: 1800,
        cap_depth: 2,
        blowup_bits: 1,
    };
    let levels = vec![level(0, 2, 4), level(1, 2, 2)];
    let source = Bf16DigitSource::build(
        &CpuReferenceGpuBackend,
        &weights,
        8,
        contractions.weight_grid,
        &levels[0],
        16,
        vec![[1; 64]; 32],
    )
    .unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: source.tree.root(),
        raw_sha512: sha512(
            &weights
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        rows: 8,
        k: 8,
        low_output_bits: 1,
        weight_grid: contractions.weight_grid,
        levels,
        source_ids: vec![16, 17],
    };
    let stmt = PublicBf16Projection {
        anchor: &anchor,
        activation: &input,
        output_bits: &contractions.output_bits,
        pair_sums: &contractions.sums,
    };
    let limits = WireLimits::default();
    let receipt = stmt
        .prove_receipt(
            &context,
            &CpuReferenceGpuBackend,
            &source.packed,
            &source.tree,
            &source.columns,
            vec![vec![[2; 64]; 8]],
            &limits,
        )
        .unwrap();
    assert_eq!(
        anchor
            .verify_receipt(&context, &input, &receipt, &limits)
            .unwrap(),
        contractions.output_bits
    );
    for substitute in [
        request(tokens, 0),
        request([41, 42], 1),
        request([42, 43], 1),
        request_sha512(42),
    ] {
        context.request_sha512 = substitute;
        assert!(anchor
            .verify_receipt(&context, &input, &receipt, &limits)
            .is_err());
    }
}

#[path = "support/joint_bf16_vector.rs"]
mod joint_bf16_vector;

#[test]
fn nc_generation_request_binds_prompt_order_requested_length_and_final_prediction() {
    use oboro::public_bf16_model::{GenerationRequest, MAX_GENERATION_REQUEST_BYTES};
    let prompt = [128000, 9906];
    for count in [7, 31] {
        let reply: Vec<_> = (1..=count as u32).collect();
        let request = GenerationRequest::new(&prompt, count, &reply).unwrap();
        let bytes = request.encode();
        let pin = request.digest();
        assert_eq!(request.inputs().len(), count + 1);
        assert_eq!(request.inputs()[2..], reply[..count - 1]);
        assert_eq!(bytes.len(), 16 + 4 * (2 + count));
        assert_eq!(
            GenerationRequest::decode(&bytes, count, pin)
                .unwrap()
                .reply(),
            reply
        );
        assert!(bytes.len() <= MAX_GENERATION_REQUEST_BYTES);
        for at in [0, 4, 5, 8, 12, 16, 20] {
            let mut bad = bytes.clone();
            bad[at] ^= 1;
            assert!(GenerationRequest::decode(&bad, count, oboro_core::sha512(&bad)).is_err());
        }
        let mut changed = reply.clone();
        changed.swap(2, 3);
        let other = GenerationRequest::new(&prompt, count, &changed).unwrap();
        assert!(GenerationRequest::decode(&other.encode(), count, pin).is_err());
        changed[count - 1] = 100;
        let other = GenerationRequest::new(&prompt, count, &changed).unwrap();
        assert!(GenerationRequest::decode(&other.encode(), count, pin).is_err());
        let mut extra = bytes.clone();
        extra.push(0);
        for bad in [&bytes[..bytes.len() - 4], extra.as_slice()] {
            assert!(GenerationRequest::decode(bad, count, oboro_core::sha512(bad)).is_err());
        }
        assert!(GenerationRequest::decode(&bytes, if count == 7 { 31 } else { 7 }, pin).is_err());
        assert!(GenerationRequest::new(&[9906, 128000], count, &reply).is_err());
        assert!(GenerationRequest::new(&prompt, count, &reply[..count - 1]).is_err());
        changed[0] = 128256;
        assert!(GenerationRequest::new(&prompt, count, &changed).is_err());
    }
    assert!(GenerationRequest::new(&prompt, 32, &[1; 32]).is_err());
}

#[test]
fn nc_kv_append_rejects_an_altered_nonwinning_logit_and_wrong_served_decision() {
    use oboro::public_bf16_model::AppendClaim;
    use oboro::public_bf16_singleton::SingletonResult;
    let mut logits = vec![0u16; oboro::llama3_1_8b().vocab_size];
    logits[3] = 0x3f80;
    let expected = oboro_core::sha512(
        &logits
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let claim = AppendClaim {
        input_token: 7,
        expected_token: 3,
        logits_sha512: expected,
    };
    let mut served = SingletonResult {
        blocks: Vec::new(),
        token_id: 3,
        logits,
    };
    claim.check_output(&served).unwrap();
    // Signed zero leaves both the winning token and its value intact.
    *served.logits.last_mut().unwrap() = 0x8000;
    assert!(claim.check_output(&served).is_err());
    *served.logits.last_mut().unwrap() = 0;
    served.token_id = 4;
    assert!(claim.check_output(&served).is_err());
}

#[test]
fn nc_linked_reply_rejects_substituted_state_skipped_group_and_changed_boundary_word() {
    use oboro::core::sha512;
    use oboro::public_bf16_model::{
        ReplyPrefix, ReplyRequest, MAX_REPLY_PREFIX_BYTES, MAX_REPLY_REQUEST_BYTES,
    };
    let registry = [9; 64];

    // The complete 512 + 512 benchmark request: 1,023 evaluated positions in 32 groups.
    let prompt: Vec<u32> = (0..512).collect();
    let reply: Vec<u32> = (1000..1512).collect();
    let request = ReplyRequest::new(&prompt, &reply).unwrap();
    let wire = request.encode();
    assert_eq!(wire.len(), MAX_REPLY_REQUEST_BYTES);
    assert_eq!((request.inputs().len(), request.groups()), (1023, 32));
    let decoded = ReplyRequest::decode(&wire, request.digest()).unwrap();
    assert_eq!(decoded.reply(), reply);
    for at in [0, 4, 8, 12, 16, wire.len() - 1] {
        let mut bad = wire.clone();
        bad[at] ^= 1;
        assert!(ReplyRequest::decode(&bad, request.digest()).is_err());
        if at < 16 {
            assert!(ReplyRequest::decode(&bad, sha512(&bad)).is_err());
        }
    }
    for (p, r) in [(0, 512), (512, 0), (513, 1), (1, 513)] {
        assert!(ReplyRequest::new(&vec![1; p], &vec![1; r]).is_err());
    }
    assert!(ReplyRequest::new(&[128256], &[1]).is_err());

    // States are checked at the first boundary of a 20 + 512 request.
    let (prompt, short) = (&prompt[..20], request);
    let request = ReplyRequest::new(prompt, &reply).unwrap();
    let state = |position: u32, request: &ReplyRequest, kv_positions: usize| {
        let mut bytes = b"OBRK\x01\0\0\0".to_vec();
        bytes.extend(position.to_le_bytes());
        bytes.extend(registry);
        bytes.extend(request.digest());
        bytes.resize(bytes.len() + kv_positions * 32 * 2 * 1024 * 2, 0);
        bytes
    };
    let restore = |r: &ReplyRequest, b: &[u8], pin| ReplyPrefix::restore(registry, r, b, pin).ok();
    let honest = state(32, &request, 32);
    let pin = sha512(&honest);
    assert_eq!(MAX_REPLY_PREFIX_BYTES, 140 + 992 * 131072);
    let restored = restore(&request, &honest, pin).unwrap();
    assert_eq!(
        (restored.position(), restored.encode()),
        (32, honest.clone())
    );

    // Substituted cross-group state: one K word differs from the pinned bytes.
    let mut substituted = honest.clone();
    substituted[140] = 1;
    assert!(restore(&request, &substituted, pin).is_none());
    // Skipped group: the header claims the next boundary over the same K/V rows.
    let skipped = state(64, &request, 32);
    assert!(restore(&request, &skipped, sha512(&skipped)).is_none());
    // A state past the last evaluated position has no group left to precede.
    let finished = state(544, &request, 32);
    assert!(restore(&request, &finished, sha512(&finished)).is_none());
    // A state exported under another registry or for the other prompt.
    assert!(ReplyPrefix::restore([8; 64], &request, &honest, pin).is_err());
    assert!(restore(&short, &honest, pin).is_none());

    // Changed feedback word at the 31|32 boundary: a different request. Its state
    // cannot continue the original, and no group shares a receipt context.
    let mut changed = reply.clone();
    changed[13] ^= 1; // input at absolute position 33, predicted at 32
    let changed = ReplyRequest::new(prompt, &changed).unwrap();
    let foreign = state(32, &changed, 32);
    restore(&changed, &foreign, sha512(&foreign)).unwrap();
    assert!(restore(&request, &foreign, sha512(&foreign)).is_none());
    // Reordered groups: every group of every request and registry has its own context.
    let mut seen = std::collections::HashSet::new();
    for r in [&short, &request, &changed] {
        for model in [registry, [8; 64]] {
            for g in 0..r.groups() {
                assert!(seen.insert(r.group_sha512(model, g).unwrap()));
            }
            assert!(r.group_sha512(model, r.groups()).is_err());
        }
    }
}

#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[test]
fn nc_private_token_draws_charge_raw_retries_and_survive_process_exit() {
    use oboro::core::wire::IoDescriptors;
    use oboro::core::{Vocabulary, WireLimits};
    use oboro::pcs::mask_prefix::MaskPrefixLayout;
    use oboro::prover::{
        EpochError, EpochStorePolicy, FsWalEpochStore, PrivateOutputChecks,
        PrivateTokenDrawJournal, PrivateTokenPlan, ProverError, PzkIoWitness,
    };
    use std::{env, fs, process};
    const CHILD: &str = "OBORO_NC_PRIVATE_TOKEN_DRAW_JOURNAL";
    let (mut input, _) = private_v2::manifest_inputs();
    let witness = PzkIoWitness::new(input.statement.session_id, 0, vec![1, 2, 3]).unwrap();
    let IoDescriptors::PZk(requests) = &mut input.statement.io_descriptors else {
        unreachable!()
    };
    requests[0] = witness.descriptor().clone();
    let plan = PrivateTokenPlan {
        request_index: 0,
        source_id: 17,
        vocabulary: Vocabulary::Llama3_8B,
        checked_capacity: 16,
        layout: MaskPrefixLayout::new(16, 5, 6, 0, 3, 2).unwrap(),
    };
    let create = |path: &std::path::Path, q, policy| {
        PrivateTokenDrawJournal::create(
            &witness,
            plan,
            1,
            PrivateOutputChecks::FullCompletion,
            q,
            path,
            policy,
        )
    };
    let limits = WireLimits::default();
    if let Some(path) = env::var_os(CHILD) {
        let source = create(path.as_ref(), 2, EpochStorePolicy::AllowLocalEpochWal).unwrap();
        input.token_sources[0].root = *source.root();
        let _burned = source.reserve(&input, vec![5, 5], &limits).unwrap();
        process::exit(42);
    }
    let dir = env::temp_dir().join(format!("oboro-private-token-draws-{}", process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("generation.wal");
    assert!(matches!(
        create(&path, 2, EpochStorePolicy::default()),
        Err(ProverError::Epoch(EpochError::LocalWalNotAllowed))
    ));
    assert!(create(&path, 0, EpochStorePolicy::AllowLocalEpochWal).is_err());
    assert!(create(&path, 7, EpochStorePolicy::AllowLocalEpochWal).is_err());
    assert!(!path.exists());
    let source = create(&path, 2, EpochStorePolicy::AllowLocalEpochWal).unwrap();
    input.token_sources[0].root = *source.root();
    let mut swapped = input.clone();
    swapped.token_sources.swap(0, 1);
    assert!(source.reserve(&swapped, vec![5, 5], &limits).is_err());
    assert!(source.reserve(&input, vec![5], &limits).is_err());
    assert!(source.reserve(&input, vec![5, 5, 5], &limits).is_err());
    assert!(source.reserve(&input, vec![5, 64], &limits).is_err());
    assert!(source
        .reserve(
            &input,
            vec![5, 5],
            &WireLimits {
                max_batch_size: 1,
                ..limits
            }
        )
        .is_err());
    let mut slots = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..8 {
            handles.push(
                s.spawn(|| match source.reserve(&input, vec![5, 5], &limits) {
                    Ok(receipt) => {
                        assert_eq!(receipt.raw_draws(), &[5, 5]);
                        assert_eq!(receipt.root(), source.root());
                        Some(receipt.attempt())
                    }
                    Err(ProverError::Epoch(EpochError::EpochBudgetExhausted { .. })) => None,
                    Err(e) => panic!("unexpected token reservation error: {e}"),
                }),
            );
        }
        handles
            .into_iter()
            .filter_map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    slots.sort_unstable();
    assert_eq!(slots, [0, 1, 2]);
    let state = FsWalEpochStore::open(&path)
        .unwrap()
        .reservation_progress()
        .unwrap();
    assert_eq!((state.reserved(), state.remaining()), (3, 0));
    assert!(create(&path, 2, EpochStorePolicy::AllowLocalEpochWal).is_err());
    let larger = PrivateTokenPlan {
        layout: MaskPrefixLayout::new(16, 7, 8, 0, 65, 1).unwrap(),
        ..plan
    };
    let bounded_path = dir.join("bounded.wal");
    let _bounded = PrivateTokenDrawJournal::create(
        &witness,
        larger,
        1,
        PrivateOutputChecks::FullCompletion,
        1,
        &bounded_path,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    assert_eq!(
        FsWalEpochStore::open(&bounded_path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .capacity(),
        64
    );
    let child = dir.join("crashed.wal");
    let status = process::Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "nc_private_token_draws_charge_raw_retries_and_survive_process_exit",
        ])
        .env(CHILD, &child)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(42));
    let reopened = FsWalEpochStore::open(&child)
        .unwrap()
        .reservation_progress()
        .unwrap();
    assert_eq!((reopened.reserved(), reopened.remaining()), (1, 2));
    assert_ne!(state.model_root(), reopened.model_root());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn nc14_f13_rejects_relabelled_source_rows_with_equal_counts_and_weight_sum() {
    use oboro::ir::bdt_gkr::{
        CheckInstanceId, CutPartition, CutWeightKernelClaim, CutWeightMember, PublicCutWeightPlan,
        PublicSelectorMember, PublicSelectorRead,
    };
    let cut = CutPartition {
        instance_id: CheckInstanceId((1 << 32) + 77),
        start: 4,
        end: 8,
        weight_elements_read: 2,
    };
    let member = |block| CutWeightMember {
        source_id: 17,
        geometry: PublicSelectorMember {
            offset: 0,
            local_bits: 2,
            source_bits: 3,
            source_block: block,
            selector: Some(PublicSelectorRead {
                bit_sources: &[0],
                entries: &[false, true],
            }),
        },
    };
    // Two disjoint source blocks have identical raw selected sums, despite different wiring.
    let weights = [0, 1, 0, 4, 0, 2, 0, 3];
    assert_eq!(weights[1] + weights[3], weights[5] + weights[7]);
    let trusted = PublicCutWeightPlan::new(cut, &[member(1)]).unwrap();
    let wrong = PublicCutWeightPlan::new(cut, &[member(0)]).unwrap();
    let z = [Ext12M31::W, Ext12M31::W + Ext12M31::ONE];
    let y = [Ext12M31::ONE, Ext12M31::ZERO, Ext12M31::ONE];
    let honest = CutWeightKernelClaim {
        cut,
        source_id: 17,
        coefficient: (Ext12M31::ONE - z[0]) * z[1],
    };
    let verify = |claim: &_| trusted.verify_source_kernel(17, &z, &y, claim);
    verify(&honest).unwrap();
    let forged = wrong.source_kernel(17, &z, &y).unwrap();
    assert_eq!(forged, Ext12M31::ZERO);
    for claim in [
        CutWeightKernelClaim {
            coefficient: forged,
            ..honest
        },
        CutWeightKernelClaim {
            cut: CutPartition {
                instance_id: CheckInstanceId(77),
                ..cut
            },
            ..honest
        },
        CutWeightKernelClaim {
            cut: CutPartition {
                start: 14,
                end: 18,
                ..cut
            },
            ..honest
        },
        CutWeightKernelClaim {
            source_id: 18,
            ..honest
        },
    ] {
        assert_eq!(verify(&claim), Err(IrError::F13CutWeightAccountMismatch));
    }
}

#[cfg(feature = "proving")]
#[test]
fn nc14_private_weight_sumcheck_rejects_forged_rounds_and_retains_joint_openings() {
    use oboro::ir::bdt_gkr::{
        CheckInstanceId, CutPartition, CutWeightMember, PublicCutWeightPlan, PublicSelectorMember,
        PublicSelectorRead,
    };
    use oboro::private_cut_weights::{CutWeightStatement, PrivateCutMasks};
    let plan = PublicCutWeightPlan::new(
        CutPartition {
            instance_id: CheckInstanceId(1 << 50),
            start: 19,
            end: 23,
            weight_elements_read: 2,
        },
        &[CutWeightMember {
            source_id: 9,
            geometry: PublicSelectorMember {
                offset: 0,
                local_bits: 2,
                source_bits: 3,
                source_block: 1,
                selector: Some(PublicSelectorRead {
                    bit_sources: &[0],
                    entries: &[false, true],
                }),
            },
        }],
    )
    .unwrap();
    let z = [Ext12M31::W, Ext12M31::ONE];
    let statement = CutWeightStatement {
        plan: &plan,
        source_id: 9,
        source_root: [51; 64],
        check_point_msb: &z,
    };
    let header = ObroHeader::new(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        0,
    );
    let weights = [0, 5, -4, 9, 1, 7, 3, -8];
    let masks = PrivateCutMasks::prepare(3, 77, 0).unwrap();
    let root = masks.commitment();
    let messages = masks.prove(&header, &statement, &weights).unwrap();
    let verified = statement
        .replay(&header, &root, messages.masked_aggregate, &messages)
        .unwrap();
    let kernel = verified.claims().kernel;
    assert_eq!(verified.claims().source_root, [51; 64]);
    assert_eq!(verified.claims().schedule_digest, plan.schedule_digest());
    let check = |m: &_| {
        statement
            .replay(&header, &root, messages.masked_aggregate, m)
            .ok()
    };
    let mut changed = messages.clone();
    changed.rounds[1][0] += Ext12M31::ONE;
    assert!(check(&changed).is_none());
    changed = messages.clone();
    changed.rounds.pop();
    assert!(check(&changed).is_none());
    changed = messages.clone();
    changed.mask_correction += Ext12M31::ONE;
    assert!(check(&changed).is_none());
    assert!(statement
        .replay(
            &header,
            &root,
            messages.masked_aggregate + Ext12M31::ONE,
            &messages
        )
        .is_err());
    // This two-endpoint forgery preserves the complete masked terminal equality.
    // The returned state still requires the source and mask openings.
    changed = messages.clone();
    changed.masked_weight += Ext12M31::ONE;
    changed.mask_correction -= kernel;
    let pending = check(&changed).unwrap();
    assert_ne!(
        verified.claims().masked_weight,
        pending.claims().masked_weight
    );

    for invalid in [
        ObroHeader {
            profile: ArithmeticProfile::NativeBf16Ziv,
            ..header
        },
        ObroHeader {
            version: 90,
            ..header
        },
        ObroHeader {
            payload_len: 1,
            ..header
        },
        ObroHeader {
            flags: RegimeFlags::from_bits_checked(0).unwrap(),
            ..header
        },
        ObroHeader {
            flags: RegimeFlags::from_bits_checked(header.flags.bits() | RegimeFlags::B_SYNC)
                .unwrap(),
            ..header
        },
    ] {
        assert!(statement
            .replay(&invalid, &root, messages.masked_aggregate, &messages)
            .is_err());
    }
}

#[cfg(feature = "simd-sha512")]
#[test]
fn public_reply_request_pin_rejects_reordered_complete_sha512_blocks() {
    use oboro::public_bf16_model::ReplyRequest;
    use oboro_core::Sha512;
    use oboro_sha512_simd::RuntimeSha512;

    let prompt: Vec<u32> = (0..256).collect();
    let encoded = ReplyRequest::new(&prompt, &[42]).unwrap().encode();
    let pin = |bytes: &[u8]| {
        let mut hash = Sha512::new();
        hash.update_with::<RuntimeSha512>(bytes);
        hash.finalize()
    };
    let expected = pin(&encoded);
    ReplyRequest::decode(&encoded, expected).unwrap();
    let mut swapped = encoded;
    let (before, after) = swapped.split_at_mut(256);
    before[128..256].swap_with_slice(&mut after[..128]);
    ReplyRequest::decode(&swapped, pin(&swapped)).unwrap();
    assert!(ReplyRequest::decode(&swapped, expected).is_err());
}

#[test]
fn nc30_1_public_input_slices_reject_aliases_and_a_false_even_midpoint() {
    use oboro::ir::native_fp::input_slices::{InputSlices, PlaneNorm};
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid, NativeFpError};

    let weights = [0x3f80; 3];
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    let norms = PlaneNorm::from_tile(grid, &weights, 3).unwrap();
    let good = [0x3f80, 0, 0x3a80];
    let checked = InputSlices::new(grid, &norms, &good, 2, &[10]).unwrap();
    assert_eq!(checked.unverified_outputs(1, &[256]).unwrap(), [0x3f80]);
    // The true integer 256 and the purported 256 - p are equal in M31.
    for forged in [256 - i32::MAX, i32::MIN, i32::MAX, -i32::MAX] {
        assert_eq!(
            checked.unverified_outputs(1, &[forged]),
            Err(NativeFpError::Bound)
        );
    }
    assert!(InputSlices::new(grid, &norms, &good, 2, &[8]).is_err());

    // In units of 2^-10 the retained center is 1028, a tie that rounds
    // to 1.0. The omitted +1 actually rounds the full dot to 0x3f81.
    let x = [0x3f80, 0x3b80, 0x3a80];
    assert_eq!(bf16_dot(&weights, &x).unwrap().bits, 0x3f81);
    let ambiguous = InputSlices::new(grid, &norms, &x, 2, &[10]).unwrap();
    assert_eq!(
        ambiguous.unverified_outputs(1, &[257]),
        Err(NativeFpError::EnclosureMismatch)
    );
}

#[cfg(feature = "proving")]
#[path = "support/input_slice_opening.rs"]
mod input_slice_opening;

#[cfg(feature = "proving")]
#[test]
fn nc30_21_sliced_workers_cannot_restart_position_coefficients() {
    input_slice_opening::reset_worker_coefficient();
}

#[cfg(feature = "proving")]
#[test]
fn nc30_2_first_position_shifts_in_two_replies_fail_the_real_opening() {
    input_slice_opening::shifted_cohorts();
}

#[test]
fn nc30_7_public_slice_catalog_and_claims_reject_substitution_and_expansion() {
    use oboro::core::{sha512, WireLimits};
    use oboro::ir::native_fp::{input_slices::PlaneNorm, Bf16DigitGrid};
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::public_bf16_projection::{slices::RegisteredTile, Bf16ProjectionAnchor};

    fn frame(magic: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut bytes = magic.to_vec();
        bytes.extend([1, 0, 0, 0]);
        bytes.extend((body.len() as u64).to_le_bytes());
        bytes.extend(body);
        bytes
    }
    let level = |level, log_rows, log_cols| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: 1800,
        cap_depth: 2,
        blowup_bits: 1,
    };
    let limits = WireLimits::default();
    let weights = [0x3f80u16; 35];
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    // Only the frame reader is exercised here. This root authenticates
    // no opening, and no provisional word counts as a verified result.
    let anchor = Bf16ProjectionAnchor {
        root: sha512(b"nc30 standalone descriptor"),
        raw_sha512: sha512(
            &weights
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        rows: 5,
        k: 7,
        low_output_bits: 1,
        weight_grid: grid,
        levels: vec![level(0, 2, 4), level(1, 2, 2)],
        source_ids: vec![16, 17],
    };
    let n = PlaneNorm::from_tile(grid, &weights, 7).unwrap()[0];
    let id = sha512(&anchor.encode(&limits).unwrap());
    let mut body = id.to_vec();
    body.push(n.max);
    body.extend(n.one.to_le_bytes());
    body.extend(n.squared.to_le_bytes());
    let catalog = frame(b"OBNX", &body);
    let pin = sha512(&catalog);
    let tile = RegisteredTile::single(&anchor, &pin, &catalog, &limits).unwrap();
    assert_eq!(tile.location(), (id, 0, 0));
    assert_eq!(tile.catalog_pin(), pin);
    for capped in [
        WireLimits {
            max_sources: 0,
            ..limits
        },
        WireLimits {
            max_obm_bytes: catalog.len() - 1,
            ..limits
        },
        WireLimits {
            max_obp_bytes: catalog.len() - 1,
            ..limits
        },
    ] {
        assert!(RegisteredTile::single(&anchor, &pin, &catalog, &capped).is_err());
    }
    assert!(PlaneNorm::default().validate(0).is_err());
    assert!(PlaneNorm::default().validate(16_385).is_err());
    assert!(PlaneNorm::default().validate(usize::MAX).is_err());
    // All-zero triples satisfy the local inequalities. Only the
    // independent pin catches this attempted removal of a nonzero row.
    let mut changed = catalog.clone();
    changed[80..].fill(0);
    assert!(RegisteredTile::single(&anchor, &pin, &changed, &limits).is_err());
    for at in [0, 4, 5, 6, 7, 8, 15, 16, 79] {
        let mut bad = catalog.clone();
        bad[at] ^= 1;
        assert!(RegisteredTile::single(&anchor, &sha512(&bad), &bad, &limits).is_err());
    }
    body[64] = 255;
    let bad = frame(b"OBNX", &body);
    assert!(RegisteredTile::single(&anchor, &sha512(&bad), &bad, &limits).is_err());
    for len in [72, 74] {
        let mut b = catalog[16..].to_vec();
        b.resize(len, 0);
        let bad = frame(b"OBNX", &b);
        assert!(RegisteredTile::single(&anchor, &sha512(&bad), &bad, &limits).is_err());
    }
    let inputs = [vec![0; 7]];
    let claims = frame(b"OBPX", &[0, 1, 7, 0]);
    let exact = WireLimits {
        max_obp_bytes: 16 + 3 + 5 * 4,
        ..limits
    };
    let small = WireLimits {
        max_obp_bytes: exact.max_obp_bytes - 1,
        ..limits
    };
    assert_eq!(
        tile.unverified_outputs(&inputs, &claims, &exact).unwrap(),
        [vec![0; 5]]
    );
    assert!(tile.unverified_outputs(&inputs, &claims, &small).is_err());
    let disabled = WireLimits {
        max_batch_size: 0,
        ..limits
    };
    assert!(tile
        .unverified_outputs(&inputs, &claims, &disabled)
        .is_err());
    assert!(tile.unverified_outputs(&[], &claims, &limits).is_err());
    assert!(tile
        .unverified_outputs(&[vec![0; 6]], &claims, &limits)
        .is_err());
    for at in [0, 4, 5, 6, 7, 8, 15] {
        let mut bad = claims.clone();
        bad[at] ^= 1;
        assert!(tile.unverified_outputs(&inputs, &bad, &limits).is_err());
    }
    for body in [
        &[0, 1, 7][..],
        &[0, 1, 7, 0, 0],
        &[0, 1, 7, 1, 0],
        &[41, 1, 7, 0],
        &[1, 0, 0],
        &[0, 1, 1, 0],
        &[0, 1, 17, 0],
        &[0, 255, 1, 0],
    ] {
        assert!(tile
            .unverified_outputs(&inputs, &frame(b"OBPX", body), &limits)
            .is_err());
    }
    #[cfg(feature = "proving")]
    {
        use oboro::public_bf16_projection::slices::PositionClaims;
        let positions = [PositionClaims {
            cut: 0,
            widths: &[7],
            sums: &[0; 5],
        }];
        assert_eq!(
            tile.encode_claims(&inputs, &positions, &exact).unwrap(),
            claims
        );
        assert!(tile.encode_claims(&inputs, &positions, &small).is_err());
        assert!(tile.encode_claims(&inputs, &positions, &disabled).is_err());
    }
}

#[test]
fn nc30_11_a_proposed_cut_cannot_decide_cancellation_at_zero() {
    use oboro::ir::native_fp::{
        bf16_dot,
        input_slices::{InputSlices, PlaneNorm, SliceSchedule},
        Bf16DigitGrid, NativeFpError,
    };
    let w = [0x3f80, 0xbf80, 0];
    let x = [0x3f80, 0x3f80, (127 - 30) << 7];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, 3).unwrap();
    let chosen = SliceSchedule::suggest(grid, &norms, &x, 1)
        .unwrap()
        .unwrap();
    assert!(chosen.cut > 0);
    // The true dot cancels. The norm bound alone cannot tell the sign
    // of a discarded residual, even though all honest products are zero.
    let plan = InputSlices::new(grid, &norms, &x, chosen.cut, &chosen.widths).unwrap();
    assert_eq!(
        plan.unverified_outputs(1, &vec![0; chosen.widths.len()]),
        Err(NativeFpError::EnclosureMismatch)
    );
    let full = InputSlices::diagonals(grid, &x).unwrap();
    assert_eq!(bf16_dot(&w, &x).unwrap().bits, 0);
    assert_eq!(
        full.unverified_outputs(1, &vec![0; full.groups().len()])
            .unwrap(),
        [0]
    );
}

#[test]
fn nc30_13_a_negative_low_digit_cannot_hide_a_positive_carry() {
    use oboro::ir::native_fp::{
        input_slices::{InputSlices, PlaneNorm},
        Bf16DigitGrid, NativeFpError,
    };
    let w = [0x3f80, 0];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, 2).unwrap();
    // In units of 2^-15 these are +32768 and 1. Truncating to a
    // single signed digit would turn the first word into -32768.
    let words = [0x3f80, (127 - 15) << 7];
    assert!(matches!(
        InputSlices::new(grid, &norms, &words, 0, &[16]),
        Err(NativeFpError::InvalidEncoding)
    ));
    let plan = InputSlices::new(grid, &norms, &words, 0, &[16, 2]).unwrap();
    assert_eq!(plan.groups().next().unwrap(), [i16::MIN, 1]);
    assert_eq!(plan.unverified_outputs(1, &[-32768, 1]).unwrap(), [0x3f80]);
    let negative = [0xbf80, words[1]];
    let plan = InputSlices::new(grid, &norms, &negative, 0, &[16]).unwrap();
    assert_eq!(plan.unverified_outputs(1, &[-32768]).unwrap(), [0xbf80]);
}

#[test]
fn nc30_15_zero_padding_cannot_consume_a_live_weight_plane() {
    use oboro::ir::native_fp::{
        input_slices::{InputSlices, PlaneNorm},
        Bf16DigitGrid, NativeFpError,
    };
    // X = [256, 1], W = [128, 1]. For the top plane X[0] starts
    // above seven zero bits and lands on the signed midpoint.
    let w = [0x4300, 0x3f80];
    let x = [0x3f80, (127 - 8) << 7];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, 2).unwrap();
    assert_eq!(grid.len(), 2);
    for (lo, hi) in [(7, 9), (6, 10), (2, 14)] {
        // The entire lower plane fits. Dropping the final carry of
        // the higher plane would let the same two widths pass.
        assert!(matches!(
            InputSlices::new(grid, &norms, &x, 0, &[lo, hi]),
            Err(NativeFpError::InvalidEncoding)
        ));
        let plan = InputSlices::new(grid, &norms, &x, 0, &[lo, hi, 2]).unwrap();
        let d = -(1 << (hi - 1));
        assert_eq!(i32::from(plan.groups().nth(1).unwrap()[2]), d);
        assert_eq!(plan.unverified_outputs(1, &[1, d, 1]).unwrap(), [0x4300]);
    }

    // All bits of plane one are above this schedule. Every low digit
    // of that plane is zero, yet the remaining quotient is nonzero.
    assert!(matches!(
        InputSlices::new(grid, &norms, &[0x3f80; 2], 0, &[3, 4]),
        Err(NativeFpError::InvalidEncoding)
    ));
}

#[cfg(feature = "proving")]
#[test]
fn nc30_16_uncorrected_signed_byte_passes_rounding_but_fails_registered_opening() {
    input_slice_opening::omitted_signed_correction();
}

#[cfg(feature = "proving")]
#[test]
fn nc30_17_batched_frames_cannot_swap_even_when_every_rounded_word_agrees() {
    input_slice_opening::swapped_batched_frames();
}

/// The cached low 16 bits suffice to test a width. They cannot decide
/// that a plane has been consumed or justify dropping its exact carry.
#[test]
fn nc30_18_low_width_cache_cannot_hide_a_live_high_coefficient() {
    use oboro::ir::native_fp::{
        input_slices::{InputSlices, PlaneNorm, SliceSchedule},
        Bf16DigitGrid, NativeFpError,
    };
    let w = [0x3f80, 0];
    let x = [0x3f80, (127 - 16) << 7];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, 2).unwrap();
    // In the input grid the first coordinate equals 65536. After a
    // 16-bit group its low digit is zero but the next quotient is one.
    let s = SliceSchedule::suggest(grid, &norms, &x, 1)
        .unwrap()
        .unwrap();
    assert_eq!(s.cut, 0);
    assert_eq!(s.widths, [16, 16]);
    let plan = InputSlices::new(grid, &norms, &x, s.cut, &s.widths).unwrap();
    assert_eq!(plan.unverified_outputs(1, &[0, 1]).unwrap(), [0x3f80]);
    assert!(matches!(
        InputSlices::new(grid, &norms, &x, 0, &s.widths[..1]),
        Err(NativeFpError::InvalidEncoding)
    ));
    assert_eq!(plan.unverified_outputs(1, &[0]), Err(NativeFpError::Shape));
    // Repeating the same weight row leaves its norms unchanged.
    // In the second group the entire low cache is zero. Its exact
    // quotient is still [65536, 0]. The third group must survive.
    let x = [0x3f80, (127 - 32) << 7];
    let rows = 8192;
    let s = SliceSchedule::suggest(grid, &norms, &x, rows)
        .unwrap()
        .unwrap();
    assert_eq!((s.cut, s.widths.as_slice()), (0, &[16, 16, 16][..]));
    let plan = InputSlices::new(grid, &norms, &x, s.cut, &s.widths).unwrap();
    assert_eq!(plan.groups().nth(1).unwrap(), [0, 0]);
    assert_eq!(
        plan.unverified_outputs(rows, &[0, 0, 1].repeat(rows))
            .unwrap(),
        vec![0x3f80; rows]
    );
    assert!(matches!(
        InputSlices::new(grid, &norms, &x, 0, &s.widths[..2]),
        Err(NativeFpError::InvalidEncoding)
    ));
}

#[cfg(feature = "proving")]
#[test]
fn nc30_19_rounded_last_retry_still_requires_all_columns_and_an_opening() {
    input_slice_opening::forged_final_retry();
}

#[cfg(feature = "proving")]
#[test]
fn nc30_20_an_issuer_chosen_zero_residual_bound_changes_a_verified_output() {
    input_slice_opening::forged_norm_pin();
}

#[cfg(feature = "proving")]
#[test]
fn nc30_22_unsigned_midpoint_and_missing_carry_keep_the_dot_but_fail_the_opening() {
    input_slice_opening::unsigned_midpoint();
}

#[cfg(feature = "proving")]
#[test]
fn nc30_23_streamed_padding_change_preserves_products_but_fails_authentication() {
    input_slice_opening::stale_streamed_source();
}

#[test]
fn nc31_1_zero_in_the_field_is_not_a_zero_grouped_dot() {
    use oboro::ir::native_fp::input_slices::{GroupedDiagonals, PlaneNorm};
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid, NativeFpError};

    let weights = [0xbf80, 0x4200]; // -1, 32
    let x = [0x3f80, 0x4c80]; // 1, 2^26
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    let norms = PlaneNorm::from_tile(grid, &weights, 2).unwrap();
    let plan = GroupedDiagonals::new(grid, &norms, &x).unwrap();
    let exact = bf16_dot(&weights, &x).unwrap().bits;
    assert_eq!(exact, 0x4f00);
    let all = plan.schedule(0b1111).unwrap();
    assert_eq!(
        plan.unverified_outputs(1, all, &[-1, 0, 0, 1024]).unwrap(),
        [exact]
    );

    // The true merged coefficient is p. Its bound is 2^31 + 32, so
    // both a magnitude check and the field equality allow a forged 0.
    assert_eq!(-1 + 1024 * 128i64.pow(3), i64::from(i32::MAX));
    let merged = plan.schedule(1).unwrap();
    for g in [0, i32::MIN, i32::MAX] {
        assert_eq!(
            plan.unverified_outputs(1, merged, &[g]),
            Err(NativeFpError::Bound)
        );
    }
}

#[test]
fn nc31_2_omitting_a_negative_tail_cannot_change_the_sign_of_zero() {
    use oboro::ir::native_fp::input_slices::{GroupedDiagonals, PlaneNorm};
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid, NativeFpError};

    let weights = [0x8001, 0];
    let x = [0x3e80, 0x4200];
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    let norms = PlaneNorm::from_tile(grid, &weights, 2).unwrap();
    let plan = GroupedDiagonals::new(grid, &norms, &x).unwrap();
    assert_eq!(bf16_dot(&weights, &x).unwrap().bits, 0x8000);
    let (schedule, claims) = plan.group(1, &[-1, 0]).unwrap();
    assert_eq!(schedule.mask(), 1);
    assert_eq!(
        plan.unverified_outputs(1, schedule, &claims).unwrap(),
        [0x8000]
    );
    let omit = plan.schedule(2).unwrap();
    assert_eq!(
        plan.unverified_outputs(1, omit, &[0]),
        Err(NativeFpError::EnclosureMismatch)
    );
}

#[cfg(feature = "proving")]
#[test]
fn nc31_3_grouped_auxiliaries_precede_both_schedule_and_digit_challenges() {
    input_slice_opening::grouped::challenge_order();
}

#[cfg(feature = "proving")]
#[test]
fn nc31_4_grouped_batches_bind_reply_boundaries_and_padded_columns() {
    input_slice_opening::grouped::batch_and_padding();
}

#[cfg(feature = "proving")]
#[test]
fn nc31_5_grouped_schedules_reject_extra_bits_changed_pins_and_bad_extents() {
    input_slice_opening::grouped::framing();
}

#[cfg(feature = "proving")]
#[test]
fn nc31_6_a_changed_retained_coordinate_keeps_every_claim_byte_but_fails_the_opening() {
    input_slice_opening::grouped::retained_coordinates();
}

#[cfg(feature = "proving")]
#[test]
fn nc31_7_grouped_position_coefficients_do_not_restart_at_chunk_boundaries() {
    input_slice_opening::grouped::chunk_boundary();
}

#[cfg(feature = "proving")]
#[test]
fn nc31_8_zero_cut_rejects_last_row_bf16_overflow() {
    input_slice_opening::grouped::finite_zero_cut();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_22_reordered_group_boundary_inputs_with_identical_integer_claims_are_rejected() {
    input_slice_opening::indexed::reordered_prefix();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_1_indexed_openings_bind_rows_positions_and_reply_boundaries() {
    input_slice_opening::indexed::batch_and_padding();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_2_indexed_row_swap_with_unchanged_rounding_needs_both_challenge_barriers() {
    input_slice_opening::indexed::challenge_order();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_3_indexed_masks_ranks_and_restored_extents_are_checked() {
    input_slice_opening::indexed::framing();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_4_indexed_masks_can_trade_ranks_between_positions() {
    input_slice_opening::indexed::local_mask_order();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_5_indexed_device_errors_and_forged_terminals_stop_issuance() {
    input_slice_opening::indexed::resident_failures();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_6_sharing_bounds_cannot_force_a_neighbors_rounding_cut() {
    input_slice_opening::indexed::isolated_cut();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_7_indexed_chunks_keep_global_product_offsets_and_local_ranks() {
    input_slice_opening::indexed::uneven_chunks();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_8_device_packed_rank_swap_with_same_rounded_outputs_is_rejected() {
    input_slice_opening::indexed::packed_rank_swap();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_9_indexed_frame_hashes_bind_each_lane_and_the_final_context() {
    input_slice_opening::indexed::ordered_hashes();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_10_indexed_nonzero_padding_fails_with_an_honest_terminal_opening() {
    input_slice_opening::indexed::nonzero_padding();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_11_indexed_resident_rank_shift_rejected_before_expansion() {
    input_slice_opening::indexed::resident_rank_shift();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_12_indexed_resident_group_shift_and_directory_rejected() {
    input_slice_opening::indexed::resident_claim_shift();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_13_indexed_reissued_wire_sum_with_same_bf16_word_is_rejected() {
    input_slice_opening::indexed::retained_sum_differs_from_wire();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_14_indexed_rejects_reuse_after_zero_sign_change() {
    input_slice_opening::indexed::changed_activation();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_15_indexed_first_fold_alias_rejected_with_honest_terminal() {
    input_slice_opening::indexed::first_fold_alias();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_16_indexed_rejects_stale_tree_with_identical_weights_and_claims() {
    input_slice_opening::indexed::stale_registered_tree();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_17_indexed_rejects_biased_terminal_and_nonzero_input_padding() {
    input_slice_opening::indexed::terminal_bias();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_18_indexed_panel_boundary_shift_rejected_at_identical_flat_payload() {
    input_slice_opening::indexed::panel_boundary(false);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_19_indexed_late_directory_and_cross_panel_substitution_rejected() {
    input_slice_opening::indexed::panel_boundary(true);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_20_indexed_final_digest_substitutions_rejected() {
    use input_slice_opening::indexed::{resident_digests, FrameUse};
    resident_digests(FrameUse::Fresh);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_23_indexed_frame_rejects_stale_header_mask_and_tail() {
    use input_slice_opening::indexed::{resident_digests, FrameUse};
    resident_digests(FrameUse::Stale);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_24_unused_ninth_rank_cannot_hide_a_fold_or_offset() {
    input_slice_opening::indexed::unused_ninth_rank();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_25_interleaved_openings_reject_both_context_swaps() {
    use input_slice_opening::indexed::{resident_digests, FrameUse};
    resident_digests(FrameUse::Interleaved);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_38_product_handoff_rejects_another_groups_seal_and_opening() {
    use input_slice_opening::indexed::{resident_digests, FrameUse};
    resident_digests(FrameUse::Handoff);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_26_hidden_product_cannot_set_the_recursive_opening_value() {
    input_slice_opening::indexed::hidden_product();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_27_balanced_rank_shifts_fail_with_an_honest_terminal() {
    input_slice_opening::indexed::cross_rank();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_28_concurrent_groups_reject_crossed_openings_for_identical_frames() {
    input_slice_opening::indexed::cross_member(&[1, 3]);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_31_three_groups_reject_all_six_crossed_openings() {
    input_slice_opening::indexed::cross_member(&[1, 3, 5]);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_29_cached_activation_hashes_reject_a_sign_change_on_the_final_zero() {
    use input_slice_opening::indexed::{resident_digests, FrameUse};
    resident_digests(FrameUse::Cached);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_32_same_binary_ranks_cannot_use_an_overlong_sparse_block() {
    input_slice_opening::indexed::noncanonical_binary_ranks();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_34_cached_rows_do_not_authorize_nonzero_binary_rank_padding() {
    input_slice_opening::indexed::cached_rank_padding();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_33_multi_layer_owner_rejects_crossed_sources_for_identical_frames() {
    input_slice_opening::indexed::cross_layer(1, 2);
}

#[cfg(feature = "proving")]
#[test]
fn nc32_37_three_groups_reject_all_six_crossed_layer_sources() {
    for left in 1..=3 {
        for right in 1..=3 {
            if left != right {
                input_slice_opening::indexed::cross_layer(left, right);
            }
        }
    }
}

#[cfg(feature = "proving")]
#[test]
fn nc32_35_terminal_first_rank_cannot_include_the_padded_rows() {
    input_slice_opening::indexed::padded_first_rank();
}

#[cfg(feature = "proving")]
#[test]
fn nc32_40_indexed_source_rejects_changed_digit_padding_under_the_original_root() {
    input_slice_opening::indexed::checked_digit_suffix();
}

#[test]
fn nc32_39_directed_decode_rejects_rounded_away_products_on_both_sides_of_a_tie() {
    use oboro::ir::native_fp::{verify_public_bf16_dot, NativeFpError};
    // A binary32 RN FMA loses the signed 2^-88 tail at either midpoint.
    let x = [0x3f80, 0x3f80, 0x2980];
    for sign in [0, 0x8000] {
        for (base, tail, wrong) in [(0x3f80, 0x2980, 0x3f80), (0x3f81, 0xa980, 0x3f82)] {
            let w = [base ^ sign, 0x3b80 ^ sign, tail ^ sign];
            assert_eq!(
                verify_public_bf16_dot(&w, &x, 0x3f81 ^ sign, Some(254)),
                Ok(())
            );
            assert_eq!(
                verify_public_bf16_dot(&w, &x, wrong ^ sign, Some(254)),
                Err(NativeFpError::ClaimMismatch)
            );
        }
    }
}

#[cfg(feature = "proving")]
#[test]
fn nc33_indexed_sessions_reject_transplanted_short_groups_and_same_word_cuts() {
    input_slice_opening::indexed::session_tail();
}

#[test]
fn nc14_masked_fraction_root_rejects_false_parent_and_mixed_product_correction() {
    use oboro::ir::bdt_gkr::{
        masked_root::{FractionRootBinding, MaskedRootResponse},
        CheckInstanceId, FractionRoot, PublicFractionSide, PublicRangeCheck,
    };
    type F = Ext12M31;
    let f = F::from_i64;
    let pair = |n, d| FractionRoot {
        numerator: f(n),
        denominator: f(d),
    };
    let add = |a: FractionRoot<F>, b: FractionRoot<F>, s: F| FractionRoot {
        numerator: a.numerator + s * b.numerator,
        denominator: a.denominator + s * b.denominator,
    };
    let bilinear = |a: FractionRoot<F>, b: FractionRoot<F>, eta: F| {
        a.numerator * b.denominator
            + a.denominator * b.numerator
            + eta * a.denominator * b.denominator
    };
    let expect = FractionRootBinding {
        epoch: 3,
        partition: PublicRangeCheck {
            id: CheckInstanceId((1 << 48) + 7),
            start: 16,
            positions: 41,
            table_len: 41,
        },
        side: PublicFractionSide::Queries,
        ordered_source: [43; 64],
        mask_source: [89; 64],
    };
    let private = RegimeFlags::default_zk_cached().bits();
    let begin = |binding: FractionRootBinding, parent| {
        binding
            .bind(
                test_transcript(b"nc14/masked-fraction-root", private),
                parent,
            )
            .unwrap()
    };
    let left = pair(2, 3);
    let right = pair(5, 7);
    let parent = pair(29, 21);
    let prior_blind = pair(11, -4);
    let left_pad = pair(-9, 6);
    let right_pad = pair(13, -7);
    let p = f(5);
    let q = f(-2);
    let blinded = add(parent, prior_blind, F::ONE);
    let present = |blinded_parent, change_delta: bool, change_bridge: bool, swap: bool| {
        let start = begin(expect, blinded_parent);
        let eta = start.eta();
        let delta = [
            bilinear(left, right_pad, eta) + bilinear(left_pad, right, eta) - p,
            bilinear(left_pad, right_pad, eta) - q,
        ];
        let mut claimed = delta;
        if change_delta {
            claimed[1] += F::ONE;
        }
        let challenge = start.bind_corrections(claimed).unwrap();
        let g = challenge.slope();
        let x = add(left, left_pad, g);
        let y = add(right, right_pad, g);
        let mut bridge = -(prior_blind.numerator + eta * prior_blind.denominator) + g * (p + g * q);
        if change_bridge {
            bridge += F::ONE;
        }
        challenge.check(MaskedRootResponse {
            left: if swap { y } else { x },
            right: if swap { x } else { y },
            parent_mask: bridge,
        })
    };
    let honest = present(blinded, false, false, false).unwrap();
    let c = honest.claims();
    assert_eq!(c.binding, expect);
    assert_eq!(
        c.next_masked_claim,
        add(
            c.response.left,
            FractionRoot {
                numerator: c.response.right.numerator - c.response.left.numerator,
                denominator: c.response.right.denominator - c.response.left.denominator
            },
            c.next_coordinate
        )
    );
    assert!(present(add(blinded, pair(1, 0), F::ONE), false, false, false).is_err());
    assert!(present(blinded, true, false, false).is_err());
    assert!(present(blinded, false, true, false).is_err());
    // Commutativity permits honestly interchanged branches in the scalar
    // equation. This yields only pending, ordered source openings at a new branch.
    let swapped = present(blinded, false, false, true).unwrap();
    assert_eq!(swapped.claims().response.left, c.response.right);
    assert_ne!(swapped.claims().next_coordinate, c.next_coordinate);
    for other in [
        FractionRootBinding {
            partition: PublicRangeCheck {
                id: CheckInstanceId(7),
                ..expect.partition
            },
            ..expect
        },
        FractionRootBinding {
            ordered_source: [44; 64],
            ..expect
        },
        FractionRootBinding {
            mask_source: [90; 64],
            ..expect
        },
        FractionRootBinding {
            side: PublicFractionSide::Multiplicities,
            ..expect
        },
    ] {
        assert_ne!(begin(other, blinded).eta(), c.eta);
    }
    for positions in [0, 8, (1 << 30) + 1] {
        let binding = FractionRootBinding {
            partition: PublicRangeCheck {
                positions,
                ..expect.partition
            },
            ..expect
        };
        assert!(binding
            .bind(
                test_transcript(b"nc14/masked-fraction-root", private),
                blinded
            )
            .is_err());
    }
    let eta = begin(expect, blinded).eta();
    let corrections = [
        bilinear(left, right_pad, eta) + bilinear(left_pad, right, eta) - p,
        bilinear(left_pad, right_pad, eta) - q,
    ];
    assert_ne!(
        begin(expect, blinded)
            .bind_corrections([corrections[0] + F::ONE, corrections[1]])
            .unwrap()
            .slope(),
        c.slope
    );
    assert!(expect
        .bind(test_transcript(b"nc14/masked-fraction-root", 0), blinded)
        .is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn nc32_41_wide_scratch_cannot_be_charged_twice_with_one_byte_missing() {
    use oboro_cuda::{CudaError, HbmArena};
    for mib in [81_559, 95_830, 275_040] {
        let arena = HbmArena::new(mib << 20);
        assert_eq!(arena.cap_bytes(), 32_000_000_000);
        let size = 3 << 30;
        let pressure = arena.reserve(arena.cap_bytes() - 2 * size + 1).unwrap();
        let first = arena.reserve(size).unwrap();
        let held = arena.usage();
        assert!(matches!(
            arena.clone().reserve(size),
            Err(CudaError::HbmBudgetExceeded { .. })
        ));
        assert_eq!(arena.usage(), held);
        drop(first);
        drop(pressure);
        assert_eq!(arena.usage().reserved_bytes, 0);
    }
}

#[test]
fn nc32_42_reject_reordered_or_transposed_source_strips() {
    use oboro::pcs::{MerkleError, Q44OpeningBundle, SaltedMerkleTree512};
    let columns: Vec<Vec<_>> = (0..8u32)
        .map(|q| (0..256).map(|r| M31::new(256 * q + r)).collect())
        .collect();
    let tree =
        SaltedMerkleTree512::build(7, &columns, (0..8u8).map(|i| [i; 64]).collect()).unwrap();
    let queries = [7, 2, 7];
    let proof = tree.open_q44(2, &queries, &columns).unwrap();
    let verify = |x: &Q44OpeningBundle| {
        SaltedMerkleTree512::verify_q44(&tree.root(), 7, 256, 3, &queries, x)
    };
    verify(&proof).unwrap();
    let mut swapped = proof.clone();
    swapped.opened_columns[0].rotate_left(128);
    assert_eq!(verify(&swapped), Err(MerkleError::RootMismatch));
    let mut transposed = proof;
    let (a, b) = transposed.opened_columns.split_at_mut(1);
    a[0][128..].swap_with_slice(&mut b[0][..128]);
    assert_eq!(verify(&transposed), Err(MerkleError::RootMismatch));
}
