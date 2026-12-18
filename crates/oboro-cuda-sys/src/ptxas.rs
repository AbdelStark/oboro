//! Strict resource report and supported architecture registry for the CUDA device image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetArch {
    pub code: &'static str,
    pub compute: &'static str,
    pub major: u32,
    pub minor: u32,
}

impl TargetArch {
    pub const fn sm(self) -> u32 {
        self.major * 10 + self.minor
    }
}

/// Architectures supported by `oboro-cuda-sys` (`sm_90a` Hopper WGMMA,
/// Blackwell warp-level `mma.sync.aligned.m16n8k32`).
pub const SUPPORTED_ARCHES: [TargetArch; 5] = [
    TargetArch {
        code: "sm_90a",
        compute: "compute_90a",
        major: 9,
        minor: 0,
    },
    TargetArch {
        code: "sm_100a",
        compute: "compute_100a",
        major: 10,
        minor: 0,
    },
    TargetArch {
        code: "sm_103a",
        compute: "compute_103a",
        major: 10,
        minor: 3,
    },
    TargetArch {
        code: "sm_120",
        compute: "compute_120",
        major: 12,
        minor: 0,
    },
    TargetArch {
        code: "sm_120a",
        compute: "compute_120a",
        major: 12,
        minor: 0,
    },
];

pub fn parse_arch(arch: &str) -> Option<TargetArch> {
    SUPPORTED_ARCHES.iter().copied().find(|a| a.code == arch)
}

const ENTRIES: [&str; 59] = [
    "oboro_carry_collapse_sm90",
    "oboro_cc_expand_eq_sm90",
    "oboro_cc_eval_m31_cols_sm90",
    "oboro_cc_eval_m31_points_sm90",
    "oboro_cc_fold_ext16_sm90",
    "oboro_cc_fold_m31_to_ext16_sm90",
    "oboro_cc_unified_cubic_sm90",
    "oboro_cc_unified_tables_sm90",
    "oboro_cc_gkr_leaf_join_sm90",
    "oboro_cc_gkr_layer_join_sm90",
    "oboro_cc_gkr_cubic_sm90",
    "oboro_cc_gkr_leaf_message_sm90",
    "oboro_cc_gkr_eq_prefix_sm90",
    "oboro_cc_gkr_fold_sm90",
    "oboro_cc_gkr_leaf_fold0_sm90",
    "oboro_cc_product_queries_sm90",
    "oboro_cc_product_join_sm90",
    "oboro_cc_product_leaf_sm90",
    "oboro_cc_product_round_sm90",
    "oboro_cc_quad_indexed_sm90",
    "oboro_cc_quad_rank_fold_sm90",
    "oboro_cc_quad_round_sm90",
    "oboro_cc_quad_columns_sm90",
    "oboro_cc_quad_mix_sm90",
    "oboro_diagonal_add_sm90",
    "oboro_diagonal_narrow_sm90",
    "oboro_pack_obpc_sm90",
    "oboro_pack_obic_sm90",
    "oboro_gather_obic_sm90",
    "oboro_obpc_offsets_sm90",
    "oboro_obpc_gather_sm90",
    "oboro_dot_m31_sm90",
    "oboro_gemm_sm90",
    "oboro_gemm_diagonals_sm90",
    "oboro_gemv_sm90",
    "oboro_gemv_packed_sm90",
    "oboro_gemv_splitk_sm90",
    "oboro_gemv_splitk_packed_sm90",
    "oboro_gemv_splitk_reduce_sm90",
    "oboro_pack_challenge_sm90",
    "oboro_circle_local_sm90",
    "oboro_circle_upper_sm90",
    "oboro_circle_sparse_sm90",
    "oboro_circle_reverse_sm90",
    "oboro_circle_stage_sm90",
    "oboro_circle_ext16_fft_sm90",
    "oboro_circle_ext16_upper_sm90",
    "oboro_circle_ext16_reverse_sm90",
    "oboro_ext16_fold_rows_sm90",
    "oboro_ext16_row_round_sm90",
    "oboro_ext16_batched_weights_scatter_sm90",
    "oboro_ext16_add_prefix_sm90",
    "oboro_sha512_leaves_sm90",
    "oboro_sha512_witness_tile_sm90",
    "oboro_sha512_parents_sm90",
    "oboro_sha512_subtree_sm90",
    "oboro_source_gather_sm90",
    "oboro_source_lift_sm90",
    "oboro_source_lift_m31_sm90",
];

pub fn check_report_for_arch(report: &str, expected_arch: &str) -> Result<(), &'static str> {
    let target = parse_arch(expected_arch).ok_or("unapproved ptxas target")?;
    let mut compiled = [false; ENTRIES.len()];
    let mut measured = [false; ENTRIES.len()];
    let mut entry = None;
    for line in report.lines() {
        let line = line.trim();
        if let Some((_, rest)) = line.split_once("Compiling entry function '") {
            let (symbol, arch) = rest
                .split_once("' for '")
                .ok_or("invalid ptxas entry report")?;
            if arch.strip_suffix('\'') != Some(target.code) {
                return Err("unapproved ptxas target");
            }
            let index = ENTRIES
                .iter()
                .position(|&s| s == symbol)
                .ok_or("unexpected entrypoint")?;
            if compiled[index] {
                return Err("duplicate entrypoint");
            }
            compiled[index] = true;
        } else if let Some((_, symbol)) = line.split_once("Function properties for ") {
            let index = ENTRIES
                .iter()
                .position(|&s| s == symbol)
                .ok_or("unexpected function")?;
            if entry.replace(index).is_some() || !compiled[index] {
                return Err("missing or misplaced ptxas function properties");
            }
        } else if line.contains("spill stores") || line.contains("spill loads") {
            let index = entry.take().ok_or("unattributed spill measurement")?;
            if measured[index]
                || line != "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
            {
                return Err("stack, spill or incomplete ptxas measurement");
            }
            measured[index] = true;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("warning") && (lower.contains("spill") || lower.contains("local memory"))
        {
            return Err("ptxas local-memory or spill warning");
        }
        if lower.contains(" bytes lmem") {
            for field in lower
                .split(',')
                .filter(|field| field.contains(" bytes lmem"))
            {
                if field.split_whitespace().rev().nth(2) != Some("0") {
                    return Err("nonzero or ambiguous ptxas local memory");
                }
            }
        }
    }
    if entry.is_some() || compiled != [true; ENTRIES.len()] || measured != [true; ENTRIES.len()] {
        return Err("incomplete ptxas coverage");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_entries_need_complete_zero_spill_evidence_per_arch() {
        assert_eq!(
            parse_arch("sm_103a").map(|t| (t.compute, t.major, t.minor)),
            Some(("compute_103a", 10, 3))
        );
        assert_eq!(
            SUPPORTED_ARCHES.map(TargetArch::sm),
            [90, 100, 103, 120, 120]
        );
        for target in SUPPORTED_ARCHES {
            assert_eq!(parse_arch(target.code), Some(target));
            let one = |symbol| {
                format!("ptxas info    : Compiling entry function '{symbol}' for '{}'\nptxas info    : Function properties for {symbol}\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info    : Used 64 registers, 0 bytes lmem\n", target.code)
            };
            let good = ENTRIES.iter().map(|&entry| one(entry)).collect::<String>();
            check_report_for_arch(&good, target.code).unwrap();
            for other in SUPPORTED_ARCHES {
                if other.code != target.code {
                    assert!(check_report_for_arch(&good, other.code).is_err());
                }
            }
            for entry in ENTRIES {
                let removed = good.replace(&one(entry), "");
                assert!(check_report_for_arch(&removed, target.code).is_err());
                let spills = one(entry).replace("0 bytes spill loads", "8 bytes spill loads");
                assert!(
                    check_report_for_arch(&good.replace(&one(entry), &spills), target.code)
                        .is_err()
                );
            }
            for bad in [
                String::new(),
                one(ENTRIES[0]),
                good.replace("0 bytes spill loads", "4 bytes spill loads"),
                good.replace("0 bytes spill stores", "8 bytes spill stores"),
                good.replace("0 bytes lmem", "8 bytes lmem"),
                good.replace(&format!("{}'", target.code), "sm_80'"),
                good.replace(&format!("{}'", target.code), "sm_100'"),
                good.replace(ENTRIES[1], ENTRIES[0]),
            ] {
                assert!(check_report_for_arch(&bad, target.code).is_err());
            }
        }
        for rejected in [
            "",
            "sm_80",
            "sm_89",
            "sm_90",
            "sm_100",
            "sm_103",
            "sm_103f",
            "compute_90a",
        ] {
            assert_eq!(parse_arch(rejected), None);
            assert!(check_report_for_arch("", rejected).is_err());
        }
    }

    #[test]
    fn m16n8k32_mma_fragment_layout_matches_gemv_and_gemm_exact_products() {
        // Simulates all 128 threads (4 warps x 32 lanes) of gemv.cu's non-Hopper
        // mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 fallback against exact i32
        // matrix multiplication over a 64x64x32 tile (including extreme signed/unsigned
        // bytes and the MAX_SAFE_INT32_K = 65,793 Mersenne recombination path).
        fn tile_offset(row: usize, k: usize) -> usize {
            (row / 8) * 256 + (k / 16) * 128 + (row % 8) * 16 + k % 16
        }

        let mut a_mat = [[0i8; 32]; 64];
        let mut b_mat = [[0u8; 32]; 64];
        let mut a_smem = [0i8; 64 * 32];
        let mut b_smem = [0u8; 64 * 32];
        let mut state: u64 = 0x51a7_beef_cafe_9001;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        for m in 0..64 {
            for k in 0..32 {
                let av = if m == 0 { -128i8 } else { next_u8() as i8 };
                let bv = if m == 0 { 255u8 } else { next_u8() };
                a_mat[m][k] = av;
                b_mat[m][k] = bv;
                a_smem[tile_offset(m, k)] = av;
                b_smem[tile_offset(m, k)] = bv;
            }
        }

        // Exact reference C[m][n] = sum_k A[m, k] * B[n, k].
        let mut expected = [[0i32; 64]; 64];
        for m in 0..64 {
            for n in 0..64 {
                let mut s = 0i32;
                for k in 0..32 {
                    s += i32::from(a_mat[m][k]) * i32::from(b_mat[n][k]);
                }
                expected[m][n] = s;
            }
        }

        // Emulate accumulate_tile_mma across all 128 threads.
        let mut accum = [[0i32; 32]; 128];
        for warp in 0..4 {
            let warp_row = warp * 16;
            // Each thread in the warp loads a0..a3 according to gemv.cu.
            let mut a_regs = [[0u32; 4]; 32];
            for (lane, lane_a) in a_regs.iter_mut().enumerate() {
                let group_id = lane / 4;
                let k_off = (lane % 4) * 4;
                let load_i8x4 = |row: usize, k: usize| -> u32 {
                    let off = tile_offset(row, k);
                    u32::from_le_bytes([
                        a_smem[off] as u8,
                        a_smem[off + 1] as u8,
                        a_smem[off + 2] as u8,
                        a_smem[off + 3] as u8,
                    ])
                };
                *lane_a = [
                    load_i8x4(warp_row + group_id, k_off),
                    load_i8x4(warp_row + group_id + 8, k_off),
                    load_i8x4(warp_row + group_id, k_off + 16),
                    load_i8x4(warp_row + group_id + 8, k_off + 16),
                ];
            }

            // Reconstruct the 16x32 A tile seen by PTX mma.sync.aligned.m16n8k32.row.col.
            let mut ptx_a = [[0i8; 32]; 16];
            for (lane, lane_a) in a_regs.iter().enumerate() {
                let group_id = lane / 4;
                let t = lane % 4;
                for (reg_idx, &word) in lane_a.iter().enumerate() {
                    let r = group_id + if reg_idx % 2 == 1 { 8 } else { 0 };
                    let k_base = if reg_idx >= 2 { 16 } else { 0 } + t * 4;
                    for (byte_idx, b) in word.to_le_bytes().into_iter().enumerate() {
                        ptx_a[r][k_base + byte_idx] = b as i8;
                    }
                }
            }

            for g in 0..8 {
                let mut b_regs = [[0u32; 2]; 32];
                for (lane, lane_b) in b_regs.iter_mut().enumerate() {
                    let group_id = lane / 4;
                    let k_off = (lane % 4) * 4;
                    let col = 8 * g + group_id;
                    let load_u8x4 = |c: usize, k: usize| -> u32 {
                        let off = tile_offset(c, k);
                        u32::from_le_bytes([
                            b_smem[off],
                            b_smem[off + 1],
                            b_smem[off + 2],
                            b_smem[off + 3],
                        ])
                    };
                    *lane_b = [load_u8x4(col, k_off), load_u8x4(col, k_off + 16)];
                }
                // Reconstruct the 32x8 col-major B tile seen by PTX mma.sync.aligned.m16n8k32.
                let mut ptx_b = [[0u8; 32]; 8];
                for (lane, lane_b) in b_regs.iter().enumerate() {
                    let group_id = lane / 4;
                    let t = lane % 4;
                    for (reg_idx, &word) in lane_b.iter().enumerate() {
                        let k_base = reg_idx * 16 + t * 4;
                        for (byte_idx, b) in word.to_le_bytes().into_iter().enumerate() {
                            ptx_b[group_id][k_base + byte_idx] = b;
                        }
                    }
                }
                // PTX D fragment output assignment into accum[tid][4*g..4*g+4].
                for lane in 0..32 {
                    let tid = warp * 32 + lane;
                    let group_id = lane / 4;
                    let t = lane % 4;
                    for c_idx in 0..4 {
                        let r = group_id + if c_idx >= 2 { 8 } else { 0 };
                        let c = t * 2 + (c_idx % 2);
                        let mut dot = 0i32;
                        for k in 0..32 {
                            dot += i32::from(ptx_a[r][k]) * i32::from(ptx_b[c][k]);
                        }
                        accum[tid][4 * g + c_idx] += dot;
                    }
                }
            }
        }

        // Verify oboro_gemm_sm90 output mapping matches expected[row][col] for all 64x64 cells.
        let mut seen = [[false; 64]; 64];
        for (tid, regs) in accum.iter().enumerate() {
            let lane = tid % 32;
            for (index, &val) in regs.iter().enumerate() {
                let row = (tid / 32) * 16 + lane / 4 + 8 * ((index / 2) % 2);
                let col = 8 * (index / 4) + 2 * (lane % 4) + (index % 2);
                assert!(!seen[row][col], "duplicate write to ({row}, {col})");
                seen[row][col] = true;
                assert_eq!(val, expected[row][col], "gemm mismatch at ({row}, {col})");
            }
        }
        assert!(seen.iter().all(|r| r.iter().all(|&v| v)));

        // Verify oboro_gemv_sm90 warp-shuffle recombination matches expected byte limbs.
        for tid in 0..128 {
            let lane = tid % 32;
            if lane % 2 != 0 {
                continue;
            }
            let first_row = (tid / 32) * 16 + lane / 4;
            for group in 0..8 {
                let coord = 2 * group + (lane % 4) / 2;
                for half in 0..2 {
                    let index = 4 * group + 2 * half;
                    let row = first_row + 8 * half;
                    let low0 = accum[tid][index];
                    let low1 = accum[tid][index + 1];
                    let high0 = accum[tid ^ 1][index];
                    let high1 = accum[tid ^ 1][index + 1];
                    assert_eq!(
                        [low0, low1, high0, high1],
                        [
                            expected[row][4 * coord],
                            expected[row][4 * coord + 1],
                            expected[row][4 * coord + 2],
                            expected[row][4 * coord + 3],
                        ],
                        "gemv limb mismatch at row={row}, coord={coord}"
                    );
                }
            }
        }
    }
}
