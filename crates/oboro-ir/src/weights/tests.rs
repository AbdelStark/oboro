use super::*;
use oboro_core::{ErrorCode, OboroErrorCode};

const CACHED: StorageRegime = StorageRegime::MCached {
    blowup_bits: 1,
    q_open: 616,
};

#[test]
fn llama3_layout_matches_tensor_shapes_and_row_ranges() {
    let plan = JoinedTailPlan::llama3_1_8b(CACHED).unwrap();
    let sources = plan.sources();
    assert_eq!(sources.len(), 226);
    let emb = sources[0];
    assert!(emb.is_transposed_emb());
    assert_eq!(
        (emb.rows_log2(), emb.j_lo_bits(), emb.k_dim()),
        (11, 1, None)
    );
    assert_eq!(emb.cell(0, 0).unwrap(), (0, 0));
    assert_eq!(emb.cell(1, 0).unwrap(), (0, 131_072));
    assert_eq!(emb.cell(2, 0).unwrap(), (1, 0));
    assert_eq!(emb.cell(4095, 128_255).unwrap(), (2047, 131_072 + 128_255));
    assert!(emb.cell(0, 128_256).is_err());
    let mut row_base = u64::from(emb.rows_data());
    let expected_layer = [
        (4096, 4096, 6, 6, 2),  // q
        (1024, 4096, 4, 6, 2),  // k
        (1024, 4096, 4, 6, 2),  // v
        (4096, 4096, 6, 6, 2),  // o
        (14336, 4096, 8, 6, 2), // gate
        (14336, 4096, 8, 6, 2), // up
        (4096, 14336, 8, 4, 4), // down
    ];
    for layer in 0..32 {
        assert_eq!(row_base, 2048 + 928 * layer as u64);
        let start = 1 + layer * 7;
        for (src, (j, k, row_bits, j_lo, digits)) in
            sources[start..start + 7].iter().zip(expected_layer)
        {
            assert_eq!(
                (src.output_dim(), src.k_dim(), src.num_digits()),
                (j, Some(k), Some(digits))
            );
            assert_eq!((src.rows_log2(), src.j_lo_bits()), (row_bits, j_lo));
            let (row, col) = src.cell(j - 1, k - 1).unwrap();
            assert_eq!(row, (j - 1) >> j_lo);
            assert_eq!(
                col,
                (((j - 1) % (1 << j_lo)) * k.next_power_of_two()) + k - 1
            );
            assert!(src.cell(j, 0).is_err());
            row_base += u64::from(src.rows_data());
        }
    }
    assert_eq!(row_base, 31_744);
    let head = sources[225];
    assert!(!head.is_transposed_emb());
    assert_eq!((head.output_dim(), head.k_dim()), (128_256, Some(4096)));
    assert_eq!(
        (head.rows_log2(), head.j_lo_bits(), head.num_digits()),
        (11, 6, Some(2))
    );
    for (id, src) in sources.iter().enumerate() {
        assert_eq!(src.source_id() as usize, id);
        assert_eq!(src.cols_log2(), 18);
    }
    assert_eq!(
        row_base + u64::from(head.rows_data()),
        plan.total_data_rows()
    );
}

#[test]
fn analytical_query_and_storage_counts_follow_the_selected_regime() {
    for (b, q, data_cells, stored_bytes) in [
        (1, 616, 20_815_872, 70_866_960_384),
        (2, 360, 12_165_120, 141_733_920_768),
    ] {
        let cached = StorageRegime::MCached {
            blowup_bits: b,
            q_open: q,
        };
        let stream = StorageRegime::MStream {
            blowup_bits: b,
            q_open: q,
        };
        let flags = RegimeFlags::default_zk_cached();
        let stream_flags =
            RegimeFlags::from_bits_checked(flags.bits() & !RegimeFlags::M_CACHED).unwrap();
        assert!(cached.validate_flags(flags).is_ok());
        assert!(stream.validate_flags(stream_flags).is_ok());
        assert_eq!(
            stream.validate_flags(flags).unwrap_err().code(),
            ErrorCode::IR_017
        );
        assert_eq!(
            cached.validate_flags(stream_flags).unwrap_err().code(),
            ErrorCode::IR_017
        );
        let cached = JoinedTailPlan::llama3_1_8b(cached).unwrap();
        let stream = JoinedTailPlan::llama3_1_8b(stream).unwrap();
        assert_eq!(cached.sources(), stream.sources());
        for plan in [&cached, &stream] {
            assert_eq!(plan.total_data_rows(), 33_792);
            assert_eq!(plan.padded_data_cells(), 8_858_370_048);
            assert_eq!(plan.queried_column_cells(), data_cells);
        }
        assert_eq!(cached.cached_data_dma_cells(), data_cells);
        assert_eq!(stream.cached_data_dma_cells(), 0);
        assert_eq!(cached.stored_data_codeword_bytes(), stored_bytes);
        assert_eq!(stream.stored_data_codeword_bytes(), 0);
    }
}

#[test]
fn checked_constructors_reject_invalid_geometry_before_use() {
    type Src = CertifiedModelSourceLayout;
    for (j, k, digits) in [(1, 32768, 2), (0, 32768, 0)] {
        assert!(matches!(
            Src::projection(0, j, k, digits),
            Err(IrError::ContractionSpanOverflow { .. })
        ));
    }
    for (j, k, digits) in [(0, 1, 2), (1, 0, 2), (1, 7, 3), (usize::MAX, 1, 2)] {
        assert_eq!(
            Src::projection(0, j, k, digits).unwrap_err().code(),
            ErrorCode::IR_017
        );
    }
    assert!(Src::transposed_embedding(0, 4096, COLS).is_ok()); // 30 variables
    assert!(Src::transposed_embedding(0, 4097, COLS).is_err());
    assert!(Src::transposed_embedding(0, 1, COLS + 1).is_err());
    let row = Src::projection(19, 17, 7, 2).unwrap();
    let plan = JoinedTailPlan::new_checked(vec![row], CACHED).unwrap();
    assert_eq!(plan.sources(), &[row]); // custom IDs need not start at zero
    for sources in [vec![], vec![row, row]] {
        assert_eq!(
            JoinedTailPlan::new_checked(sources, CACHED)
                .unwrap_err()
                .code(),
            ErrorCode::IR_017
        );
    }
    for (b, q) in [(0, 1), (3, 1), (255, 1), (1, 0)] {
        let mode = StorageRegime::MCached {
            blowup_bits: b,
            q_open: q,
        };
        assert_eq!(
            JoinedTailPlan::new_checked(vec![row], mode)
                .unwrap_err()
                .code(),
            ErrorCode::IR_017
        );
    }
}
