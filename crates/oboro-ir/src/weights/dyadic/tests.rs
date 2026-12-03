use super::*;

const CACHED: StorageRegime = StorageRegime::MCached {
    blowup_bits: 1,
    q_open: 616,
};

#[test]
fn logical_rectangles_cover_each_tensor_once_and_all_data_rows_are_disjoint() {
    for (profile, slab_count, rows, cells) in [
        (WeightLayoutProfile::Padded, 226, 33792, 8_858_370_048u64),
        (WeightLayoutProfile::ExactDyadic, 418, 30720, 8_053_063_680),
    ] {
        let layout = Llama3WeightLayout::new(profile, CACHED).unwrap();
        assert_eq!(layout.sources().len(), 226);
        assert_eq!(layout.slab_count(), slab_count);
        assert_eq!(layout.slabs().count(), slab_count);
        assert_eq!(layout.data_cells(), cells);
        let mut next_row = 0u64;
        let mut next_slab = 0u32;
        let mut tensor_elements = 0u64;
        for (i, source) in layout.sources().iter().enumerate() {
            assert_eq!(source.source_id() as usize, i);
            let mut covered = 0u64;
            for (s, slab) in source.slabs().iter().enumerate() {
                let g = slab.geometry();
                let js = slab.output_offset()..slab.output_offset() + g.output_dim();
                let ks = slab.address_offset()..slab.address_offset() + g.address_dim();
                assert!(js.end <= source.output_dim() && ks.end <= source.address_dim());
                for other in &source.slabs()[..s] {
                    let h = other.geometry();
                    let disjoint_j = js.end <= other.output_offset()
                        || other.output_offset() + h.output_dim() <= js.start;
                    let disjoint_k = ks.end <= other.address_offset()
                        || other.address_offset() + h.address_dim() <= ks.start;
                    assert!(disjoint_j || disjoint_k);
                }
                covered += g.output_dim() as u64 * g.address_dim() as u64;
                assert_eq!(g.source_id(), next_slab);
                assert_eq!(slab.row_base(), next_row);
                for j in [js.start, js.end - 1] {
                    for k in [ks.start, ks.end - 1] {
                        let found = layout.cell(i as u32, j, k).unwrap();
                        let (local_row, col) = g.cell(j - js.start, k - ks.start).unwrap();
                        assert_eq!(
                            found,
                            PhysicalWeightCell {
                                slab_id: next_slab,
                                slab_row: local_row,
                                column: col,
                                absolute_row: next_row + local_row as u64,
                            }
                        );
                    }
                }
                next_row += u64::from(g.rows_data());
                next_slab += 1;
            }
            assert_eq!(
                covered,
                source.output_dim() as u64 * source.address_dim() as u64
            );
            tensor_elements += covered;
            assert!(source.cell(source.output_dim(), 0).is_err());
            assert!(source.cell(0, source.address_dim()).is_err());
        }
        assert_eq!(tensor_elements, 8_029_995_008);
        assert_eq!(layout.data_rows(), rows);
        assert_eq!(next_row, rows);
        assert_eq!(next_slab as usize, slab_count);
        assert!(layout.cell(226, 0, 0).is_err());
    }
}

#[test]
fn ffn_gate_up_and_down_split_the_correct_axis_and_use_local_address_bits() {
    let layout = Llama3WeightLayout::new(WeightLayoutProfile::ExactDyadic, CACHED).unwrap();
    let spans = [(0, 8192), (8192, 4096), (12288, 2048)];
    for layer in 0..32 {
        for (slot, role) in [
            (5, WeightSourceRole::Gate),
            (6, WeightSourceRole::Up),
            (7, WeightSourceRole::Down),
        ] {
            let source = &layout.sources()[layer * 7 + slot];
            assert_eq!(source.role(), role);
            assert_eq!(source.layer(), Some(layer as u16));
            assert_eq!(source.slabs().len(), 3);
            for (s, slab) in source.slabs().iter().enumerate() {
                let g = slab.geometry();
                assert_eq!(g.rows_data(), [128, 64, 32][s]);
                let (off, len) = spans[s];
                let (j0, k0, jlen, klen, digits) = if role == WeightSourceRole::Down {
                    (0, off, 4096, len, 4)
                } else {
                    (off, 0, len, 4096, 2)
                };
                assert_eq!(
                    (
                        slab.output_offset(),
                        slab.address_offset(),
                        g.output_dim(),
                        g.address_dim(),
                        g.num_digits()
                    ),
                    (j0, k0, jlen, klen, Some(digits))
                );
                // For complete FFN slabs all 2^18 columns in every local data
                // row are genuine coefficients. Check first/last cells per row.
                let per_row = (1 << 18) / klen;
                for row in 0..g.rows_data() as usize {
                    for (j, k, col) in [
                        (row * per_row, 0, 0),
                        ((row + 1) * per_row - 1, klen - 1, (1 << 18) - 1),
                    ] {
                        let cell = source.cell(j0 + j, k0 + k).unwrap();
                        assert_eq!(
                            (cell.slab_id, cell.slab_row, cell.column, cell.absolute_row),
                            (g.source_id(), row, col, slab.row_base() + row as u64)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn registered_layout_digest_binds_base_policy_profile_and_entire_coordinate_frame() {
    let base = core::array::from_fn(|i| i as u8);
    let stream = StorageRegime::MStream {
        blowup_bits: 2,
        q_open: 360,
    };
    // Independent SHA-512 vectors for the fixed-width little-endian v1 frame
    // and base bytes 00..3f, including all 226 logical sources in both plans.
    for (profile,hex) in [
        (WeightLayoutProfile::Padded,"d02208a3144f8ab67e294852ddc97dd9f92be9fc01d9acad9ad9f4f1ee67de5c08ebd249a93fa47655d438db5164502406aba676a91c153568d4ddec09d80bed"),
        (WeightLayoutProfile::ExactDyadic,"734ef8bebc03fb8fc6194d09dc6d16b6bd7c6b9ef440f83bee6b9cd739132d50242b90917c7e5f48e49a84f4a985605e775419b53f960bf4322e0f325770dcbe"),
    ] {
        let expected=core::array::from_fn(|i|u8::from_str_radix(&hex[2*i..2*i+2],16).unwrap());
        for storage in [CACHED,stream] {
            let layout=Llama3WeightLayout::new(profile,storage).unwrap();
            layout.verify_static_digest(&base,&expected).unwrap();
            assert!(layout.verify_static_digest(&[0;64],&expected).is_err());
            let other_profile=if profile==WeightLayoutProfile::Padded { WeightLayoutProfile::ExactDyadic } else { WeightLayoutProfile::Padded };
            assert!(Llama3WeightLayout::new(other_profile,storage).unwrap().verify_static_digest(&base,&expected).is_err());
        }
    }
}

#[test]
fn maverick_hidden_intervals_cover_exactly_the_unpadded_axis() {
    let [first, second] = MAVERICK_HIDDEN_SLABS;
    assert_eq!(first, 0..4096);
    assert_eq!(second, 4096..5120);
    assert_eq!(first.end, second.start);
    assert_eq!(
        first.len() + second.len(),
        crate::llama4_maverick_17b_128e().d_model
    );
}
