use super::*;

// Independent SHA-512 digests of the registered preimages. Reference entries
// use the rounded mathematical functions, computed offline with decimal arithmetic.
const SILU: &str = "9a0f8151b3a9c8ede2904d845d966f8967a10726179bf36ce7f96386d8c9c052e6175a9fcc05a03d90110106c3a7fd1118e7c9d783ad8560a3d536a5a2e2767d";
const EXP1: &str = "2a37904ced81713bf6f8795a9fd59458fd94856ee658e02f3426141914a07f9825357da8d1bfdbb03d9eb33a8052cbaf5d07aba69c0b14e16efcd1fe4f8ac7ed";
const EXP14: &str = "d5d6102ffb79daf4b0f971eb446c78637b52dda4791ce29056e1d75a1a1319089d33385aeefb71c74399a56652aa499f2a57fe98f01876d88a89da9bde73b07a";

fn digest(hex: &str) -> [u8; 64] {
    std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
}

fn silu_entries() -> Vec<i16> {
    (i16::MIN..=i16::MAX)
        .map(|g| match g {
            i16::MIN..=-30584 => 0,
            -30583..=-13346 => -1,
            -13345..=6800 => 0,
            6801..=16717 => 1,
            16718..=24947 => 2,
            24948..=32593 => 3,
            32594..=i16::MAX => 4,
        })
        .collect()
}

fn exp_entries() -> [u16; 129] {
    let mut tab = [0; 129];
    tab[..2].copy_from_slice(&[2, 1]);
    tab
}

#[test]
fn signed_table_roots_cover_all_entries_the_operator_and_fractions() {
    // This digest and the sign/origin are correct, but F=0,E=1 cannot
    // represent the true activation at the positive end of the i16 domain.
    let zeros = vec![0i16; 65536];
    let impossible = digest("d77b1738aa669dd93d8580f774072373a91a1c6e64a6d0c32c04be9fe35a8c2e1e376cf924d70495a3cc4b895d54c97106b5480910f1887b38b3127d37d5361d");
    assert!(SiluTable::import(&zeros, 0, 1, &impossible).is_err());

    let mut values = silu_entries();
    let root = digest(SILU);
    let s = SiluTable::import(&values, 14, 1, &root).unwrap();
    assert_eq!((s.input_fraction_bits(), s.output_fraction_bits()), (14, 1));
    assert_eq!(
        [i16::MIN, -21000, 0, i16::MAX].map(|g| s.lookup(g)),
        [0, -1, 0, 4]
    );
    assert!(SiluTable::import(&values, 13, 1, &root).is_err());
    assert!(SiluTable::import(&values, 14, 2, &root).is_err());
    assert!(SiluTable::import(&values[1..], 14, 1, &root).is_err());
    values[65535] = 3;
    assert!(SiluTable::import(&values, 14, 1, &root).is_err());
    values[2] = i16::MIN;
    assert!(SiluTable::import(&values, 14, 1, &root).is_err());

    let mut p = exp_entries();
    let root = digest(EXP1);
    let e = DirectExpTable::import(&p, 7, 0, 1, &root).unwrap();
    assert_eq!((e.input_fraction_bits(), e.output_fraction_bits()), (0, 1));
    assert_eq!(e.lookup(128).unwrap(), 0);
    assert!(e.lookup(129).is_err());
    assert!(DirectExpTable::import(&p, 7, 1, 1, &root).is_err());
    assert!(DirectExpTable::import(&p, 7, 0, 1, &digest(SILU)).is_err());
    assert!(DirectExpTable::import(&p[..128], 7, 0, 1, &root).is_err());
    assert!(DirectExpTable::import(&p, 255, 0, 1, &root).is_err());
    p[1] = 0;
    assert!(DirectExpTable::import(&p, 7, 0, 1, &root).is_err());
}

#[test]
fn gated_product_and_quantized_down_digits_are_separately_recoverable() {
    let entries = silu_entries();
    let s = SiluTable::import(&entries, 14, 1, &digest(SILU)).unwrap();
    let mut gates = [6801; 128]; // table output +1
    let mut up = [0; 128];
    gates[1] = -21000; // table output -1
    gates[2] = 24948; // table output +3
    up[..4].copy_from_slice(&[-1, 253, 84, 253]);
    let group = s.swiglu_group(&gates, &up, 10).unwrap();
    let converted = group.conversion();
    assert_eq!(group.fraction_bits(), 11);
    assert_eq!((converted.winner(), converted.scale()), (1, 2));
    assert_eq!(&converted.codes()[..4], &[-1, -127, 126, 127]);
    for (i, (raw, restored)) in [(-1, -2), (-253, -254), (252, 252), (253, 254)]
        .into_iter()
        .enumerate()
    {
        DigitGrouping::Grouped4
            .verify_digits(raw, group.raw_digits()[i].as_slice())
            .unwrap();
        DigitGrouping::Grouped4
            .verify_digits(restored, converted.restored_digits(i).unwrap().as_slice())
            .unwrap();
    }
    assert!(converted.restored_digits(128).is_err());
    assert!(s.swiglu_group(&gates, &up, 31).is_err());
}

#[test]
fn dynamic_group_ties_choose_first_and_wide_restoration_checks_i32() {
    let zeros = RowConversion128::from_i16(&[0; 128]).unwrap();
    assert_eq!((zeros.winner(), zeros.scale()), (0, 0));
    assert_eq!(zeros.codes(), &[0; 128]);
    for x in [i16::MIN as i32, 1 << 30, -(1 << 30), i32::MIN, i32::MAX] {
        let mut row = [0; 128];
        row[126] = x;
        row[127] = x;
        let result = RowConversion128::new(&row).unwrap();
        assert_eq!(result.winner(), 126);
        assert_eq!(result.scale(), x.unsigned_abs().div_ceil(127));
        let code = i64::from(result.codes()[126]);
        let restored = i64::from(result.scale()) * code;
        let digits = result.restored_digits(126);
        match i32::try_from(restored) {
            Ok(raw) => DigitGrouping::Grouped4
                .verify_digits(raw, digits.unwrap().as_slice())
                .unwrap(),
            Err(_) => assert!(digits.is_err()),
        }
    }
}

#[test]
fn masked_and_cross_block_probabilities_use_one_partition_and_final_round() {
    let entries = exp_entries();
    let e = DirectExpTable::import(&entries, 7, 0, 1, &digest(EXP1)).unwrap();
    let mut scores = vec![i32::MAX; 2050];
    let mut values = vec![i32::MAX; 2050];
    scores[1024..2048].fill(-120);
    scores[1025] = 8;
    scores[2048] = 7;
    values[1025] = 3;
    values[2048] = -2;
    let r = e.causal_pv(&scores, &values, 1024, 2048, 0, 1).unwrap();
    assert_eq!(
        (r.winner, r.max_score, r.partition, r.output),
        (1025, 8, 3, 3)
    );
    assert_eq!(r.block_sums, [2, 1]);
    scores[2048] = 8;
    values[1025] = -1;
    values[2048] = -2;
    let r = e.causal_pv(&scores, &values, 1024, 2048, 0, 0).unwrap();
    assert_eq!((r.winner, r.partition, r.output), (1025, 4, -2));
    assert_eq!(r.block_sums, [2, 2]);
    for (values, fv, fo, expected) in [
        ([1, 2], 0, 0, 2),
        ([-1, -2], 0, 0, -2),
        ([1, 1], 1, 0, 1),
        ([-1, -1], 1, 0, -1),
        ([31, -31], 0, 30, 0),
        ([32767, 32767], 0, 0, 32767),
        ([-32768, -32768], 0, 0, -32768),
    ] {
        assert_eq!(
            e.causal_pv(&[0, 0], &values, 0, 1, fv, fo).unwrap().output,
            expected
        );
    }
}

#[test]
fn invalid_pv_geometry_exp_domain_and_output_range_are_rejected() {
    let entries = exp_entries();
    let e = DirectExpTable::import(&entries, 7, 0, 1, &digest(EXP1)).unwrap();
    for (scores, values, first, q, fv, fo) in [
        (&[][..], &[][..], 0, 0, 0, 0),
        (&[0][..], &[][..], 0, 0, 0, 0),
        (&[0][..], &[0][..], 0, 1, 0, 0),
        (&[0][..], &[0][..], 1024, 0, 0, 0),
        (&[0, 0][..], &[0, 0][..], 1, 1, 0, 0),
        (&[0][..], &[0][..], 0, 0, 31, 0),
        (&[0][..], &[0][..], 0, 0, 0, 31),
        (&[-129, 0][..], &[0, 0][..], 0, 1, 0, 0),
        (&[i32::MIN, i32::MAX][..], &[0, 0][..], 0, 1, 0, 0),
        (&[0][..], &[16384][..], 0, 0, 0, 1),
        (&[0][..], &[-32769][..], 0, 0, 0, 0),
    ] {
        assert!(matches!(
            e.causal_pv(scores, values, first, q, fv, fo),
            Err(IrError::InvalidCqis { .. })
        ));
    }
}

#[test]
fn partitions_are_wide_and_max_context_is_inclusive() {
    let mut entries = [0; 129];
    entries[..11].copy_from_slice(&[16384, 6027, 2217, 816, 300, 110, 41, 15, 5, 2, 1]);
    let e = DirectExpTable::import(&entries, 7, 0, 14, &digest(EXP14)).unwrap();
    let scores = vec![1; MAX_CONTEXT + 1];
    let values = &scores[..MAX_CONTEXT];
    let r = e
        .causal_pv(values, values, 0, MAX_CONTEXT - 1, 0, 0)
        .unwrap();
    assert_eq!((r.partition, r.output), (1u64 << 34, 1));
    assert_eq!(r.block_sums.len(), 1024);
    assert!(r.block_sums.iter().all(|&b| b == 1 << 24));
    assert!(e.causal_pv(&scores, &scores, 0, 0, 0, 0).is_err());
}
