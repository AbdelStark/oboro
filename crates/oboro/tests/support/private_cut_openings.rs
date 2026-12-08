use oboro::core::{
    sample_uniform_ext, sha512, EntropySource, ExtensionField, OsCsprng, Redacted, WireLimits,
};
use oboro::ir::bdt_gkr::{
    CheckInstanceId, CutPartition, CutWeightMember, PublicCutWeightPlan, PublicSelectorMember,
    PublicSelectorRead,
};
use oboro::pcs::{
    mask_prefix::MaskPrefixLayout,
    wire::manifest::{ModelBlueprintDescriptor, ObmCertificate, SourceDescriptorWire},
    CircleFftPlan, SaltedMerkleTree512,
};
use oboro::private_cut_weights::{CutOpeningAuthorization, RegisteredCutOpenings};
use oboro::{ArithmeticProfile, EpochStore, FsWalEpochStore, ObroHeader, RegimeFlags, M31};

#[test]
fn nc14_registered_f13_rejects_jointly_shifted_endpoints_and_nonoriginal_columns() {
    type F = oboro::core::Ext16M31;
    const Q: usize = 900;
    const QC: usize = 900;
    const LOG: u32 = 11;
    const DEPTH: u32 = LOG + 2;
    const CAP: u8 = 4;
    const SOURCE: u32 = 71;
    let profile = ArithmeticProfile::ExactCqis16M31Td;
    let header = ObroHeader::new(profile, RegimeFlags::default_zk_cached(), 0);
    let z = [F::Z, F::Z + F::ONE];
    let geometry = PublicSelectorMember {
        offset: 0,
        local_bits: 2,
        source_bits: 3,
        source_block: 1,
        selector: Some(PublicSelectorRead {
            bit_sources: &[0],
            entries: &[false, true],
        }),
    };
    let plan = PublicCutWeightPlan::new(
        CutPartition {
            instance_id: CheckInstanceId(1 << 50),
            start: 19,
            end: 23,
            weight_elements_read: 2,
        },
        &[CutWeightMember {
            source_id: SOURCE,
            geometry,
        }],
    )
    .unwrap();
    // Independently register original row-major W, one certification mask and
    // one online mask in the physical Circle codeword before F13 starts.
    let physical = MaskPrefixLayout::new(4, LOG, DEPTH, QC, 1, Q).unwrap();
    let mut rng = OsCsprng::new().unwrap();
    let data = Redacted::new(
        [[-5i64, 3, 7, -2], [11, 4, -3, 9]]
            .iter()
            .map(|logical| {
                let words = logical.map(M31::from_i64);
                let mut row = physical.encode_row(&words, &mut rng).unwrap();
                std::mem::take(row.expose_secret_mut())
            })
            .collect::<Vec<_>>(),
    );
    let mut masks = Redacted::new(vec![vec![F::ZERO; physical.width()]; 2]);
    for row in masks.expose_secret_mut() {
        for value in &mut row[..physical.mask_len() + 4] {
            *value = sample_uniform_ext(&mut rng).unwrap();
        }
    }
    let size = 1 << DEPTH;
    let mut columns = Redacted::new(vec![vec![M31::ZERO; 2 + 2 * F::DEGREE]; size]);
    let fft = CircleFftPlan::new(DEPTH).unwrap();
    let mut evals = Redacted::new(vec![M31::ZERO; size]);
    for (i, row) in data.expose_secret().iter().enumerate() {
        fft.forward_eval_m31(row, evals.expose_secret_mut())
            .unwrap();
        for (c, &v) in columns
            .expose_secret_mut()
            .iter_mut()
            .zip(evals.expose_secret())
        {
            c[i] = v;
        }
    }
    let mut mask_evals = Redacted::new(vec![F::ZERO; size]);
    for (i, row) in masks.expose_secret().iter().enumerate() {
        fft.forward_eval_ext(row, mask_evals.expose_secret_mut())
            .unwrap();
        let start = 2 + i * F::DEGREE;
        for (c, &v) in columns
            .expose_secret_mut()
            .iter_mut()
            .zip(mask_evals.expose_secret())
        {
            c[start..start + F::DEGREE].copy_from_slice(&v.to_m31_limbs());
        }
    }
    let mut salts = vec![[0u8; 64]; size];
    for s in &mut salts {
        rng.fill_bytes(s).unwrap();
    }
    let tree = SaltedMerkleTree512::build(SOURCE, columns.expose_secret(), salts).unwrap();
    let base = [14; 64];
    let cert = ObmCertificate {
        profile,
        flags: header.flags,
        blueprint: ModelBlueprintDescriptor {
            model_id: 0xffff,
            num_layers: 0,
            d_model: 0,
            d_ff_dense: 0,
            d_ff_expert: 0,
            num_routed_experts: 0,
            num_shared_experts: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            vocab_size: 0,
            vocab_padded: 0,
            irope_chunk_size: 0,
            num_sources: 1,
            uniform_log_cols_m0: LOG as u8,
            blowup_bits: 2,
            epochs_p: 1,
            r_rand: physical.mask_len() as u32,
            q_cert: QC as u32,
            q_open: Q as u32,
            ir_static_digest: CutOpeningAuthorization::registered_ir(&base, &plan, SOURCE, CAP),
        },
        sources: vec![SourceDescriptorWire {
            source_id: SOURCE,
            layer_idx: u16::MAX,
            expert_idx: u16::MAX,
            rows_data: 2,
            rows_mask: (2 * F::DEGREE) as u32,
            cols_msg: 4,
            root: tree.root(),
        }],
        reg_proof_bytes: vec![],
        shard_map: None,
    };
    let model_id = tree.root();
    let manifest = cert.to_verifier_obm_bytes().unwrap();
    let auth = CutOpeningAuthorization {
        manifest_sha512: sha512(&manifest),
        compiled_base_ir: base,
        source_id: SOURCE,
        epoch: 0,
        cap_depth: CAP,
    };
    let limits = WireLimits::default();
    let reg = RegisteredCutOpenings::from_verifier_manifest(&plan, &z, &auth, &manifest, &limits)
        .unwrap();
    let tiny = WireLimits {
        max_obp_bytes: 2 * physical.width() * F::WIRE_BYTES - 1,
        ..limits
    };
    assert!(
        RegisteredCutOpenings::<F>::from_verifier_manifest(&plan, &z, &auth, &manifest, &tiny)
            .is_err()
    );
    // This same coefficient width, domain, and two-tree schedule crosses
    // the 360-bit floor in Ext16 and falls below it in Ext12.
    let mut lower = cert.clone();
    lower.profile = ArithmeticProfile::ExactCqis12M31WorldB;
    lower.sources[0].rows_mask = 24;
    let lower = lower.to_verifier_obm_bytes().unwrap();
    let lower_auth = CutOpeningAuthorization {
        manifest_sha512: sha512(&lower),
        ..auth
    };
    let short = [oboro::Ext12M31::W; 2];
    assert!(matches!(
        RegisteredCutOpenings::from_verifier_manifest(&plan, &short, &lower_auth, &lower, &limits),
        Err(oboro::OboroError::Pcs(oboro::PcsError::Udr(
            oboro::pcs::UdrError::InsufficientPolicy3Security
        )))
    ));
    let bad = CutOpeningAuthorization {
        manifest_sha512: [0; 64],
        ..auth
    };
    assert!(RegisteredCutOpenings::<F>::from_verifier_manifest(
        &plan, &z, &bad, &manifest, &limits
    )
    .is_err());
    let bad = CutOpeningAuthorization {
        compiled_base_ir: [0; 64],
        ..auth
    };
    assert!(RegisteredCutOpenings::<F>::from_verifier_manifest(
        &plan, &z, &bad, &manifest, &limits
    )
    .is_err());
    let bad = CutOpeningAuthorization { epoch: 1, ..auth };
    assert!(RegisteredCutOpenings::<F>::from_verifier_manifest(
        &plan, &z, &bad, &manifest, &limits
    )
    .is_err());
    let path = std::env::temp_dir().join(format!(
        "oboro-f13-cut-{}-{:02x?}",
        std::process::id(),
        &tree.root()[..8]
    ));
    let store = FsWalEpochStore::create(&model_id, &path, 1).unwrap();
    let malformed = ObroHeader::new(profile, header.flags, 1);
    let throwaway = Redacted::new(vec![F::ZERO; physical.width()]);
    assert!(reg
        .prove_with_original_source(
            &malformed,
            &data,
            throwaway,
            |_| panic!("malformed header reached original opening"),
            &store,
        )
        .is_err());
    let epoch_mask = Redacted::new(masks.expose_secret_mut().pop().unwrap());
    let proof = reg
        .prove_with_original_source(
            &header,
            &data,
            epoch_mask,
            |qs| tree.open_q44(CAP, qs, columns.expose_secret()),
            &store,
        )
        .unwrap();
    assert!(store.reserve_expected_epoch(&model_id, 1, 0).is_err());
    let verify = |m: &_, e: &_| {
        reg.verify(
            &header,
            &proof.mask_root,
            proof.messages.masked_aggregate,
            m,
            e,
        )
        .ok()
    };
    let counts = verify(&proof.messages, &proof.evidence).unwrap();
    assert_eq!(counts.raw_draws, Q);
    assert_eq!(
        counts.distinct_columns_per_root,
        proof.evidence.model_opening.opened_columns.len()
    );
    assert!(counts.epoch_record_input_bytes > 2 * physical.width() * F::WIRE_BYTES);
    for (cap, accepted) in [
        (counts.epoch_record_input_bytes, true),
        (counts.epoch_record_input_bytes - 1, false),
    ] {
        let limits = WireLimits {
            max_obp_bytes: cap,
            ..limits
        };
        let bounded =
            RegisteredCutOpenings::from_verifier_manifest(&plan, &z, &auth, &manifest, &limits)
                .unwrap();
        assert_eq!(
            bounded
                .verify(
                    &header,
                    &proof.mask_root,
                    proof.messages.masked_aggregate,
                    &proof.messages,
                    &proof.evidence
                )
                .is_ok(),
            accepted
        );
    }
    let pending = reg
        .replay_arithmetic(
            &header,
            &proof.mask_root,
            proof.messages.masked_aggregate,
            &proof.messages,
        )
        .unwrap();
    let mut shifted = proof.messages.clone();
    shifted.masked_weight += F::ONE;
    shifted.mask_correction -= pending.claims().kernel;
    reg.replay_arithmetic(
        &header,
        &proof.mask_root,
        proof.messages.masked_aggregate,
        &shifted,
    )
    .unwrap();
    assert!(verify(&shifted, &proof.evidence).is_none());
    let mut forged = proof.evidence;
    forged.model_opening.opened_columns[0][0] += M31::ONE;
    assert!(verify(&proof.messages, &forged).is_none());
    forged.model_opening.opened_columns[0][0] -= M31::ONE;
    forged.mask_opening.opened_columns[0][F::DEGREE] += M31::ONE;
    assert!(verify(&proof.messages, &forged).is_none());
    forged.mask_opening.opened_columns[0][F::DEGREE] -= M31::ONE;
    forged.mixed_model[0] += F::ONE; // outside the message: both scalar equations still hold.
    assert!(verify(&proof.messages, &forged).is_none());
    drop(store);
    std::fs::remove_file(path).unwrap();
}
