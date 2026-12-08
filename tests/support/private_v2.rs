//! Ordered V2 statement shared by verifier and SDK negative controls.
use oboro_core::wire::{
    CheckedOutputRule, IoDescriptors, MoeSubMode, PrivateInferenceInputV2, PrivateRequestIo,
    PrivateTokenSourceV2, PublicStatement,
};
use oboro_core::{ArithmeticProfile, RegimeFlags};

pub fn inputs() -> PrivateInferenceInputV2 {
    PrivateInferenceInputV2 {
        profile: ArithmeticProfile::ExactCqis12M31WorldB,
        flags: RegimeFlags::default_zk_cached(),
        statement: PublicStatement {
            session_id: [1; 32],
            trie_edge_id: [2; 32],
            e_epoch: 3,
            t_new: 64,
            t_ctx: 1024,
            t_chk: 16,
            world_b_numerator: 347_463,
            model_manifest_digest: [4; 64],
            ir_static_digest: [5; 64],
            lut_digest: [6; 64],
            rope_2d_root: [7; 64],
            kv_sys_root: [8; 64],
            kv_prev_root: [9; 64],
            kv_next_root: [10; 64],
            moe_sub_mode: MoeSubMode::DenseNone,
            io_descriptors: IoDescriptors::PZk(vec![
                PrivateRequestIo {
                    io_commitment: [11; 64],
                    padded_t_act: 64,
                },
                PrivateRequestIo {
                    io_commitment: [12; 64],
                    padded_t_act: 64,
                },
            ]),
        },
        token_sources: vec![
            PrivateTokenSourceV2 {
                root: [13; 64],
                output_rule: CheckedOutputRule::GreedyArgmaxLowestIndex,
            },
            PrivateTokenSourceV2 {
                root: [14; 64],
                output_rule: CheckedOutputRule::CanonicalInverseCdf {
                    sampling_seed: [15; 32],
                    top_p_q16: 0x1234,
                    temperature_q16: 0xabcd,
                },
            },
        ],
    }
}

/// The prefix KAT above predates a serialized model fixture. Consumers that
/// load a genuine OBRM bind the exact checked-in manifest's bytes and compiled IR.
pub fn manifest_inputs() -> (PrivateInferenceInputV2, &'static [u8]) {
    use oboro_pcs::wire::{ObmCertificate, ObmDecodeMode};
    let bytes = include_bytes!("../../fuzz/corpus/fuzz_obm_decode/demo-manifest");
    let manifest = ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::VerifierOnly).unwrap();
    let mut input = inputs();
    input.statement.model_manifest_digest = oboro_core::sha512(bytes);
    input.statement.ir_static_digest = manifest.blueprint.ir_static_digest;
    (input, bytes)
}
