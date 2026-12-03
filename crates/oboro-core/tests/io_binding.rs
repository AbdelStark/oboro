//! RFC-0014 public audit vectors. Digest constants were generated independently
//! with Python hashlib.sha512 and little-endian struct.pack counts and words.

use oboro_core::wire::{CheckedOutputRule, IoCommitmentMode, PublicIoContext};

#[test]
fn public_greedy_and_inverse_cdf_preimages_match_independent_vectors() {
    let context = PublicIoContext {
        session_id: std::array::from_fn(|i| 32 + i as u8),
        request_index: 37,
        trie_edge_id: std::array::from_fn(|i| 64 + i as u8),
        kv_sys_root: [0xa1; 64],
        kv_prev_root: [0xb2; 64],
        kv_next_root: [0xc3; 64],
    };
    let inverse = CheckedOutputRule::CanonicalInverseCdf {
        sampling_seed: std::array::from_fn(|i| i as u8),
        top_p_q16: 0x1234,
        temperature_q16: 0xabcd,
    };
    let mut inverse_bytes = vec![2];
    inverse_bytes.extend(0..32);
    inverse_bytes.extend([0x34, 0x12, 0xcd, 0xab]);
    let cases = [
        (
            CheckedOutputRule::GreedyArgmaxLowestIndex,
            vec![1],
            316,
            concat!(
                "cca184fdba4f9afbfaa61b299460426ac636297443830a9e4dced12747e0c35c",
                "2c7a1c52ab547c037c66ddb10f401d4fccf5be76b75b95d00e4ec510ec50d099"
            ),
        ),
        (
            inverse,
            inverse_bytes,
            352,
            concat!(
                "52442138f21826d6e04bddb2d8a18e789bc1c04de104fcec4225713e13a0caf5",
                "8063a1efc620471b5dd4fe7cfb675ff866e70c03693b60c38e96592d87a87c55"
            ),
        ),
    ];
    for (output_rule, rule_bytes, preimage_len, expected_hex) in cases {
        let request = IoCommitmentMode::PublicAudit {
            prompt_tokens: vec![0x1234, 17],
            output_tokens: vec![65537, 7, 9],
            checked_positions: vec![2, 0],
            output_rule,
        };

        // Preserve the literal encodings and the authorized order of offsets.
        let mut bytes = b"OBORO-IO-PPUB-V1:".to_vec();
        bytes.extend([2, 0, 0, 0, 0x34, 0x12, 0, 0, 17, 0, 0, 0]);
        bytes.extend([3, 0, 0, 0, 1, 0, 1, 0, 7, 0, 0, 0, 9, 0, 0, 0]);
        bytes.extend([2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        bytes.extend(rule_bytes);
        bytes.extend(32..64);
        bytes.extend([37, 0]);
        bytes.extend(64..96);
        bytes.extend([0xa1; 64]);
        bytes.extend([0xb2; 64]);
        bytes.extend([0xc3; 64]);
        assert_eq!(bytes.len(), preimage_len);
        assert_eq!(request.encode_public_preimage(&context).unwrap(), bytes);
        assert_eq!(
            IoCommitmentMode::decode_public_preimage(&bytes).unwrap(),
            (context.clone(), request.clone())
        );
        let digest: [u8; 64] = std::array::from_fn(|i| {
            u8::from_str_radix(&expected_hex[2 * i..2 * i + 2], 16).unwrap()
        });
        assert_eq!(request.public_io_digest(&context).unwrap(), digest);
    }
}
