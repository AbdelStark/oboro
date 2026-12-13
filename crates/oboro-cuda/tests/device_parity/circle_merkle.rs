//! The scalar checks construct the VZP preimage and evaluate the Circle basis
//! directly. Device differentials additionally cover full-size batches and trees.
use oboro_core::{sha512, M31, M31_PRIME};
use oboro_cuda::{CpuReferenceGpuBackend, CudaError, FftDirection, GpuKernelBackend};
use oboro_pcs::circle::{eval_circle_coeff_row, CirclePoint};

fn words(n: usize, seed: u32) -> Vec<M31> {
    let mut x = seed;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            match i % 31 {
                0 => M31::ZERO,
                1 => M31::new(M31_PRIME - 1),
                _ => M31::new(x),
            }
        })
        .collect()
}

// Deterministic public test data only. Bind high and low index bits in the salt.
fn salts(n: usize) -> Vec<[u8; 64]> {
    (0..n)
        .map(|i| {
            let mut salt = core::array::from_fn(|b| (b * 37 + 11) as u8);
            salt[..8].copy_from_slice(&(i as u64).to_le_bytes());
            salt[56..].copy_from_slice(&(!(i as u64)).to_be_bytes());
            salt
        })
        .collect()
}

fn vzp_reference(source: u32, index: u64, salt: &[u8; 64], cells: &[M31]) -> [u8; 64] {
    let mut bytes = vec![0; 128];
    bytes[..10].copy_from_slice(b"OBORO-VZP1");
    bytes[10..14].copy_from_slice(&source.to_le_bytes());
    bytes[14..18].copy_from_slice(&(cells.len() as u32).to_le_bytes());
    bytes[18..26].copy_from_slice(&index.to_le_bytes());
    bytes[26..90].copy_from_slice(salt);
    for cell in cells {
        bytes.extend_from_slice(&cell.value().to_le_bytes());
    }
    sha512(&bytes)
}

fn parent_reference(left: &[u8; 64], right: &[u8; 64]) -> [u8; 64] {
    let mut bytes = [0; 129];
    bytes[0] = 1;
    bytes[1..65].copy_from_slice(left);
    bytes[65..].copy_from_slice(right);
    sha512(&bytes)
}

fn check_small_circle(backend: &impl GpuKernelBackend) {
    for log in 1..=5 {
        let n = 1 << log;
        let points = CirclePoint::standard_coset_domain(log).unwrap();
        let coeffs = words(3 * n, 0x4051_2378);
        let evals: Vec<_> = coeffs
            .chunks_exact(n)
            .flat_map(|row| {
                points
                    .iter()
                    .map(move |&p| eval_circle_coeff_row(row, log, p))
            })
            .collect();
        let mut forward = coeffs.clone();
        let mut inverse = evals.clone();
        backend
            .circle_fft_batch_m31(&mut forward, n, FftDirection::Forward)
            .unwrap();
        backend
            .circle_fft_batch_m31(&mut inverse, n, FftDirection::Inverse)
            .unwrap();
        assert_eq!(forward, evals);
        assert_eq!(inverse, coeffs);
    }
}

fn check_small_sha(backend: &impl GpuKernelBackend) {
    let source = 0x890a_cedf;
    let offset = u64::MAX - 34;
    let mut salt = salts(35);
    // Duplicate the first salt and change only its last byte.
    salt[1] = salt[0];
    salt[1][63] ^= 1;
    for rows in [0, 1, 27, 28, 31, 32, 33, 59, 60, 64, 65] {
        let cells = words(rows * 35, 0x6868_1234);
        let expected: Vec<_> = salt
            .iter()
            .enumerate()
            .map(|(i, s)| {
                vzp_reference(
                    source,
                    offset + i as u64,
                    s,
                    &cells[i * rows..(i + 1) * rows],
                )
            })
            .collect();
        let mut hashes = vec![[0; 64]; 35];
        backend
            .sha512_salted_leaves(source, rows as u32, offset, &cells, &salt, &mut hashes)
            .unwrap();
        assert_eq!(hashes, expected);
    }
    let mut parent = [[0; 64]; 17];
    backend
        .sha512_merkle_layer(&salt[..34], &mut parent)
        .unwrap();
    for (pair, result) in salt.chunks_exact(2).zip(parent) {
        assert_eq!(result, parent_reference(&pair[0], &pair[1]));
    }
    backend
        .sha512_salted_leaves(source, 0, u64::MAX, &[], &salt[..1], &mut parent[..1])
        .unwrap();
    assert_eq!(parent[0], vzp_reference(source, u64::MAX, &salt[0], &[]));
}

fn check_shapes(backend: &impl GpuKernelBackend) {
    let mut x = [M31::ONE; 8];
    let mut out = [[0x55; 64]; 2];
    for width in [0, 1, 3, 16, 1 << 24, usize::MAX] {
        assert!(matches!(
            backend.circle_fft_batch_m31(&mut x, width, FftDirection::Forward),
            Err(CudaError::InvalidKernelShape { .. })
        ));
        assert_eq!(x, [M31::ONE; 8]);
    }
    backend
        .circle_fft_batch_m31(&mut [], 1 << 23, FftDirection::Inverse)
        .unwrap();
    backend.sha512_merkle_layer(&[], &mut []).unwrap();
    backend
        .sha512_salted_leaves(0, 0, u64::MAX, &[], &[], &mut [])
        .unwrap();
    assert!(backend
        .sha512_merkle_layer(&[[1; 64]; 3], &mut out)
        .is_err());
    let salt = [[36; 64]; 2];
    assert!(backend
        .sha512_salted_leaves(3, 1, u64::MAX, &x[..2], &salt, &mut out)
        .is_err());
    assert!(backend
        .sha512_salted_leaves(3, 2, 0, &x[..3], &salt, &mut out)
        .is_err());
    assert!(backend
        .sha512_salted_leaves(3, 2, 0, &x[..4], &salt[..1], &mut out)
        .is_err());
    assert_eq!(out, [[0x55; 64]; 2]);
}

fn digits(n: usize, seed: u32) -> Vec<i8> {
    words(n, seed)
        .iter()
        .enumerate()
        .map(|(i, w)| match i % 29 {
            0 => -128,
            1 => 127,
            _ => w.value() as i8,
        })
        .collect()
}

// Signed digit rows, zero-extended and evaluated at every coset point, then hashed
// by column or read back by column: both against the direct basis and preimage.
fn check_small_source(backend: &impl GpuKernelBackend) {
    for (log, width, rows) in [(1, 1, 1), (3, 5, 3), (4, 8, 33), (5, 32, 2)] {
        let n = 1 << log;
        let packed = digits(rows * width, 0x51a7_e0d1);
        let points = CirclePoint::standard_coset_domain(log).unwrap();
        let columns: Vec<Vec<M31>> = points
            .iter()
            .map(|&p| {
                packed
                    .chunks_exact(width)
                    .map(|row| {
                        let row: Vec<_> = row.iter().map(|&d| M31::from_i64(d.into())).collect();
                        eval_circle_coeff_row(&row, log, p)
                    })
                    .collect()
            })
            .collect();
        let salt = salts(n);
        let mut hashes = vec![[0; 64]; n];
        backend
            .circle_source_leaves(77, &packed, width, &salt, &mut hashes)
            .unwrap();
        for (i, hash) in hashes.iter().enumerate() {
            assert_eq!(*hash, vzp_reference(77, i as u64, &salt[i], &columns[i]));
        }
        let asked = [n - 1, 0, n / 2, n / 2];
        let flat = backend
            .circle_source_columns(&packed, width, n, &asked)
            .unwrap();
        assert_eq!(flat, asked.map(|i| columns[i].clone()).concat());
        assert!(backend
            .circle_source_columns(&packed, width, n, &[n])
            .is_err());

        // Exercise canonical u32 M31 witness source (RFC-0015 Carry-Collapse rows)
        // across blowup = 1 and blowup = 2 zero-tail widths.
        let witness: Vec<M31> = (0..rows * width)
            .map(|i| M31::from_u64((i as u64).wrapping_mul(1_048_583).wrapping_add(17)))
            .collect();
        let w_columns: Vec<Vec<M31>> = points
            .iter()
            .map(|&p| {
                witness
                    .chunks_exact(width)
                    .map(|row| eval_circle_coeff_row(row, log, p))
                    .collect()
            })
            .collect();
        let mut w_hashes = vec![[0; 64]; n];
        backend
            .circle_m31_source_leaves(78, &witness, width, &salt, &mut w_hashes)
            .unwrap();
        for (i, hash) in w_hashes.iter().enumerate() {
            assert_eq!(*hash, vzp_reference(78, i as u64, &salt[i], &w_columns[i]));
        }
        let w_flat = backend
            .circle_m31_source_columns(&witness, width, n, &asked)
            .unwrap();
        assert_eq!(w_flat, asked.map(|i| w_columns[i].clone()).concat());
        assert!(backend
            .circle_m31_source_columns(&witness, width, n, &[n])
            .is_err());
    }
    let mut out = [[0x55; 64]; 4];
    let salt = salts(4);
    for (packed, width) in [(&[1i8; 6][..], 0), (&[1; 6], 5), (&[1; 6], 4), (&[][..], 2)] {
        assert!(backend
            .circle_source_leaves(1, packed, width, &salt, &mut out)
            .is_err());
        assert!(backend
            .circle_source_columns(packed, width, 4, &[0])
            .is_err());
        let w: Vec<M31> = packed
            .iter()
            .map(|&d| M31::from_i64(i64::from(d)))
            .collect();
        assert!(backend
            .circle_m31_source_leaves(1, &w, width, &salt, &mut out)
            .is_err());
        assert!(backend
            .circle_m31_source_columns(&w, width, 4, &[0])
            .is_err());
    }
    assert!(backend
        .circle_source_leaves(1, &[1; 6], 3, &salt[..3], &mut out[..3])
        .is_err());
    assert_eq!(out, [[0x55; 64]; 4]);
}

#[test]
fn scalar_batch_matches_direct_circle_basis_and_vzp_preimages() {
    let cpu = CpuReferenceGpuBackend;
    check_small_circle(&cpu);
    check_small_sha(&cpu);
    check_small_source(&cpu);
    check_shapes(&cpu);
}

#[cfg(feature = "cuda")]
fn check_selection(device: &oboro_cuda::CudaKernelBackend, log: u32, rows: usize, count: usize) {
    let n = 1usize << log;
    let width = n >> (1 + log % 2);
    // Opposite signs of reflected outputs, repeats, and an unsorted tail.
    let mut asked = vec![n - 1, 0, n / 2, n / 2 - 1, 8191, 8192, 0, n - 1];
    asked.extend((asked.len()..count).map(|i| (i * 7919 + 173) % n));
    let witness = words(rows * width, 0x9d3c_77e5 + log);
    let reference = CpuReferenceGpuBackend
        .circle_m31_source_columns(&witness, width, n, &asked)
        .unwrap();
    let strips: Vec<_> = witness.chunks_exact(width).collect();
    let selected = device
        .circle_m31_strips_columns(&strips, n, &asked)
        .unwrap();
    assert!(selected == reference, "strips, log N = {log}, q = {count}");
    if log <= 15 && rows < 128 {
        let flat = device
            .circle_m31_source_columns(&witness, width, n, &asked)
            .unwrap();
        assert!(flat == reference, "flat, log N = {log}, q = {count}");
        let packed = digits(rows * width, 0x0b0c_0d0e + log);
        assert!(
            device
                .circle_source_columns(&packed, width, n, &asked)
                .unwrap()
                == CpuReferenceGpuBackend
                    .circle_source_columns(&packed, width, n, &asked)
                    .unwrap(),
            "digits, log N = {log}, q = {count}"
        );
    }
}

#[cfg(feature = "cuda")]
fn check_small_selection(device: &oboro_cuda::CudaKernelBackend) {
    // Cross the sparse/dense cutoff and a partial second tile.
    for (log, rows, count) in [(14, 3, 2048), (14, 1, 2049), (15, 2, 131), (14, 129, 9)] {
        check_selection(device, log, rows, count);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a matching compiled CUDA image and supported GPU at ordinal zero"]
fn sparse_circle_columns_match_full_transform() {
    let _guard = super::DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let device = oboro_cuda::CudaKernelBackend::open(0).expect("CUDA device");
    check_small_selection(&device);
}

#[cfg(feature = "cuda")]
pub(super) fn check_hopper(device: &oboro_cuda::CudaKernelBackend) {
    check_small_selection(device);
    // Up to ten upper stages (two dense full-codeword passes).
    for (log, count) in [(19, 1500), (21, 901), (22, 900), (23, 901)] {
        check_selection(device, log, 1, count);
    }
    check_shapes(device);
    check_small_circle(device);
    check_small_sha(device);
    check_small_source(device);

    // The resident encoder against the host one: the shared-memory and global
    // transform paths (blowup = 1 and blowup = 2), a ragged hash tail, and columns from both ends.
    for (log, width, rows) in [
        (13, 1 << 12, 33),
        (13, 1 << 11, 17),
        (14, 1 << 13, 64),
        (14, 1 << 12, 19),
        (17, 1 << 16, 5),
    ] {
        let n = 1 << log;
        let packed = digits(rows * width, 0x0b0c_0d0e + log);
        let salt = salts(n);
        let mut reference = vec![[0; 64]; n];
        let mut actual = vec![[0; 64]; n];
        CpuReferenceGpuBackend
            .circle_source_leaves(9, &packed, width, &salt, &mut reference)
            .unwrap();
        device
            .circle_source_leaves(9, &packed, width, &salt, &mut actual)
            .unwrap();
        assert!(
            actual == reference,
            "source leaves, log N = {log}, width = {width}"
        );
        let asked: Vec<_> = (0..1500).map(|i| (i * 7919 + n - 1) % n).collect();
        assert!(
            device
                .circle_source_columns(&packed, width, n, &asked)
                .unwrap()
                == CpuReferenceGpuBackend
                    .circle_source_columns(&packed, width, n, &asked)
                    .unwrap(),
            "source columns, log N = {log}, width = {width}"
        );

        let witness: Vec<M31> = (0..rows * width)
            .map(|i| M31::from_u64((i as u64).wrapping_mul(2_654_435_761) ^ u64::from(log)))
            .collect();
        let mut w_ref = vec![[0; 64]; n];
        let mut w_act = vec![[0; 64]; n];
        CpuReferenceGpuBackend
            .circle_m31_source_leaves(11, &witness, width, &salt, &mut w_ref)
            .unwrap();
        device
            .circle_m31_source_leaves(11, &witness, width, &salt, &mut w_act)
            .unwrap();
        assert!(
            w_act == w_ref,
            "witness leaves, log N = {log}, width = {width}"
        );
        assert!(
            device
                .circle_m31_source_columns(&witness, width, n, &asked)
                .unwrap()
                == CpuReferenceGpuBackend
                    .circle_m31_source_columns(&witness, width, n, &asked)
                    .unwrap(),
            "witness columns, log N = {log}, width = {width}"
        );
    }

    for log in 1..=20 {
        let n = 1 << log;
        // The global path and the last shared-memory stage both get multiple rows.
        let batch = if log <= 14 { 3 } else { 1 };
        for direction in [FftDirection::Forward, FftDirection::Inverse] {
            let seed = if direction == FftDirection::Forward {
                0xca96_fad4
            } else {
                0x2d05_1987
            };
            let mut reference = words(n * batch, seed);
            let mut actual = reference.clone();
            CpuReferenceGpuBackend
                .circle_fft_batch_m31(&mut reference, n, direction)
                .unwrap();
            device
                .circle_fft_batch_m31(&mut actual, n, direction)
                .unwrap();
            let mismatch = actual.iter().zip(&reference).position(|(a, b)| a != b);
            assert_eq!(mismatch, None, "Circle {direction:?}, log N = {log}");
        }
    }

    // Every level's first node is the root of the prefix tree of that depth:
    // this covers all depths 1..=18 while hashing the full leaf batch only once.
    let count = 1 << 18;
    let rows = 3;
    let cells = words(count * rows, 0xd5a3_2fb7);
    let salt = salts(count);
    let first = 0x1_0000_1234;
    let mut reference = vec![[0; 64]; count];
    let mut actual = vec![[0; 64]; count];
    CpuReferenceGpuBackend
        .sha512_salted_leaves(3, rows as u32, first, &cells, &salt, &mut reference)
        .unwrap();
    device
        .sha512_salted_leaves(3, rows as u32, first, &cells, &salt, &mut actual)
        .unwrap();
    assert!(actual == reference, "VZP leaf mismatch");
    for depth in 1..=18 {
        let mut next = vec![[0; 64]; actual.len() / 2];
        device.sha512_merkle_layer(&actual, &mut next).unwrap();
        actual = next;
        let mut next = vec![[0; 64]; reference.len() / 2];
        CpuReferenceGpuBackend
            .sha512_merkle_layer(&reference, &mut next)
            .unwrap();
        reference = next;
        assert_eq!(actual[0], reference[0], "prefix tree root at depth {depth}");
        assert!(actual == reference, "Merkle node mismatch at depth {depth}");
    }

    // Carry-Collapse witness & fused zero-PCIe-round-trip leaves parity (Narrow16 & Wide23).
    for (force_wide23, k_width, s_p) in [(false, 64usize, 4usize), (true, 16_384, 3)] {
        let live_rows = 19usize;
        let padded_rows = live_rows.next_power_of_two();
        let mut diags = Vec::with_capacity(live_rows * s_p);
        let mut e0s = Vec::with_capacity(live_rows);
        for r in 0..live_rows {
            let e0 = -40 + (r as i32 % 5) * 2;
            e0s.push(e0);
            for s in 0..s_p {
                let v = if k_width == 16_384 && r == 0 && s == 0 {
                    2 * 16_384 * 127 * 127
                } else {
                    (((r * 37 + s * 13) as i32) - 250) * 19
                };
                diags.push(v);
            }
        }
        let ref_wit = CpuReferenceGpuBackend
            .carry_collapse_witness(&diags, &e0s, None, k_width, s_p, force_wide23)
            .unwrap();
        let dev_wit = device
            .carry_collapse_witness(&diags, &e0s, None, k_width, s_p, force_wide23)
            .unwrap();
        assert_eq!(dev_wit, ref_wit, "carry_collapse_witness GPU/CPU mismatch");

        let leaf_salts = salts(padded_rows * 4);
        let ref_comm = CpuReferenceGpuBackend
            .carry_collapse_witness_leaves(
                0xCC15,
                &diags,
                &e0s,
                None,
                k_width,
                s_p,
                force_wide23,
                &leaf_salts,
            )
            .unwrap();
        let dev_comm = device
            .carry_collapse_witness_leaves(
                0xCC15,
                &diags,
                &e0s,
                None,
                k_width,
                s_p,
                force_wide23,
                &leaf_salts,
            )
            .unwrap();
        assert_eq!(
            dev_comm, ref_comm,
            "carry_collapse_witness_leaves GPU/CPU mismatch"
        );

        let ref_sb = CpuReferenceGpuBackend
            .stage_b_carry_collapse_witness(&diags, &e0s, None, k_width, s_p, force_wide23)
            .unwrap();
        let dev_sb = device
            .stage_b_carry_collapse_witness(&diags, &e0s, None, k_width, s_p, force_wide23)
            .unwrap();
        assert_eq!(
            dev_sb, ref_sb,
            "stage_b_carry_collapse_witness GPU/CPU mismatch"
        );

        let ref_sb_comm = CpuReferenceGpuBackend
            .stage_b_carry_collapse_witness_leaves(
                0xCC16,
                &diags,
                &e0s,
                None,
                k_width,
                s_p,
                force_wide23,
                &leaf_salts,
            )
            .unwrap();
        let dev_sb_comm = device
            .stage_b_carry_collapse_witness_leaves(
                0xCC16,
                &diags,
                &e0s,
                None,
                k_width,
                s_p,
                force_wide23,
                &leaf_salts,
            )
            .unwrap();
        assert_eq!(
            dev_sb_comm, ref_sb_comm,
            "stage_b_carry_collapse_witness_leaves GPU/CPU mismatch"
        );
    }

    // Fused multi-level SMEM Merkle subtree parity (levels 1..=6, both modes).
    let sub_leaves = salts(256);
    for levels in 1u32..=6 {
        let num_subtrees = sub_leaves.len() >> levels;
        for emit_all in [false, true] {
            let out_len = if emit_all {
                sub_leaves.len() - num_subtrees
            } else {
                num_subtrees
            };
            let mut ref_out = vec![[0u8; 64]; out_len];
            let mut dev_out = vec![[0u8; 64]; out_len];
            CpuReferenceGpuBackend
                .sha512_merkle_subtree(&sub_leaves, levels, emit_all, &mut ref_out)
                .unwrap();
            device
                .sha512_merkle_subtree(&sub_leaves, levels, emit_all, &mut dev_out)
                .unwrap();
            assert_eq!(
                dev_out, ref_out,
                "sha512_merkle_subtree GPU/CPU mismatch levels={levels} emit_all={emit_all}"
            );
        }
    }

    // Ext16M31 Circle FFT, fold_rows, row_round, and batched_weights GPU/CPU parity.
    use oboro_core::Ext16M31;
    let gen_ext16 = |seed: usize| {
        Ext16M31::from_m31_limbs(std::array::from_fn(|l| {
            M31::from_u64(((seed * 41 + l * 97 + 13) as u64).wrapping_mul(2_654_435_761))
        }))
    };
    for log_n in [1u32, 4, 9, 10, 14, 18] {
        let n = 1usize << log_n;
        let orig: Vec<Ext16M31> = (0..n).map(gen_ext16).collect();
        for dir in [FftDirection::Forward, FftDirection::Inverse] {
            let mut ref_v = orig.clone();
            let mut dev_v = orig.clone();
            CpuReferenceGpuBackend
                .circle_fft_batch_ext16(&mut ref_v, n, dir)
                .unwrap();
            device.circle_fft_batch_ext16(&mut dev_v, n, dir).unwrap();
            assert_eq!(dev_v, ref_v, "ext16 circle {dir:?} mismatch log_n={log_n}");
        }
    }
    let data: Vec<Ext16M31> = (0..6 * 13).map(gen_ext16).collect();
    let wts: Vec<Ext16M31> = (0..6 * 13).map(|i| gen_ext16(i + 200)).collect();
    let ch = gen_ext16(900);
    assert_eq!(
        device.ext16_fold_rows(&data, 13, ch).unwrap(),
        CpuReferenceGpuBackend
            .ext16_fold_rows(&data, 13, ch)
            .unwrap()
    );
    assert_eq!(
        device.ext16_row_round(&data, &wts, 13).unwrap(),
        CpuReferenceGpuBackend
            .ext16_row_round(&data, &wts, 13)
            .unwrap()
    );
    let running: Vec<Ext16M31> = (0..256).map(gen_ext16).collect();
    let q_idx = [0usize, 7, 1023, 7, 512];
    let q_betas: Vec<Ext16M31> = (0..q_idx.len()).map(|i| gen_ext16(i + 400)).collect();
    assert_eq!(
        device
            .ext16_batched_weights(10, &running, &q_idx, &q_betas)
            .unwrap(),
        CpuReferenceGpuBackend
            .ext16_batched_weights(10, &running, &q_idx, &q_betas)
            .unwrap()
    );
}
