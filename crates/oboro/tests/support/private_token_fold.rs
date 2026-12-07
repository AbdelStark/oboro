//! All openings and all masks here are synthetic public test inputs.
use super::*;
use oboro::core::wire::{IoCommitmentV1, PrivateRequestIo};
use oboro::pcs::mask_prefix::MaskPrefixLayout;
use oboro::verifier::{PrivateTokenFoldVerifierV2, PrivateTokenQ44SourceV2};

const ID: u32 = 18;
const DEPTH: u8 = 8;
const TW: usize = 128;
fn assignment() -> PrivateTokenQ44SourceV2 {
    PrivateTokenQ44SourceV2 {
        source_id: ID,
        layout: MaskPrefixLayout::new(T, 7, DEPTH.into(), 0, 1, Q).unwrap(),
        cap_depth: CAP,
        draws: Q,
    }
}
fn words() -> Vec<u32> {
    (0..17).map(|k| 301 + 23 * k).collect()
}
fn descriptor() -> PrivateRequestIo {
    IoCommitmentV1::commit(&[1; 32], 0, &[57; 64], &words()).unwrap()
}

struct TokenTables {
    base: Tables,
    token: Vec<Vec<M31>>,
    cols: Vec<Vec<M31>>,
    tree: SaltedMerkleTree512,
}

fn materials<F: ExtensionField>(g: usize) -> TokenTables {
    let source = assignment();
    let start = source.layout.mask_len();
    let used = start + T;
    let mut token = vec![vec![M31::ZERO; TW]; 4];
    for (i, row) in token.iter_mut().enumerate() {
        for (j, v) in row[..start].iter_mut().enumerate() {
            *v = M31::new((29 + 8 * i + j * j) as u32);
        }
    }
    token[0][start..start + 17].fill(M31::ONE);
    token[1][start + 13..start + 17].fill(M31::ONE);
    token[2][start + 13] = M31::ONE;
    token[2][start + 15] = M31::ONE;
    for (i, v) in words().into_iter().enumerate() {
        token[3][start + i] = M31::new(v);
    }
    let cols = physical_columns(&token, DEPTH);
    let tree = SaltedMerkleTree512::build(ID, &cols, vec![[32; 64]; cols.len()]).unwrap();
    let mut base = tables::<F>(g);
    for role in 0..4 {
        for limb in 0..F::DEGREE {
            let mut mask = vec![M31::ZERO; TW];
            for (j, m) in mask[..used].iter_mut().enumerate() {
                *m = M31::new((8 + 13 * role + 3 * limb + 5 * j + j * j + role * limb * j) as u32);
            }
            base.witness.push(mask);
        }
    }
    base.witness_cols = physical_columns(&base.witness, DEPTH);
    base.witness_tree =
        SaltedMerkleTree512::build(WID, &base.witness_cols, vec![[78; 64]; 1 << DEPTH]).unwrap();
    base.model_cols = physical_columns(&base.model, DEPTH);
    base.model_tree = commit(&base.model_cols);
    TokenTables {
        base,
        token,
        cols,
        tree,
    }
}
fn instance<F: ExtensionField>(
    g: usize,
    m: &TokenTables,
    source: PrivateTokenQ44SourceV2,
    client: [u8; 64],
) -> Fixture<F> {
    instance_with_descriptor(g, m, source, client, descriptor())
}
fn instance_with_descriptor<F: ExtensionField>(
    g: usize,
    m: &TokenTables,
    source: PrivateTokenQ44SourceV2,
    client: [u8; 64],
    descriptor: PrivateRequestIo,
) -> Fixture<F> {
    instance_with_originals(g, m, source, client, descriptor, m.base.witness_tree.root())
}
fn instance_with_originals<F: ExtensionField>(
    g: usize,
    m: &TokenTables,
    source: PrivateTokenQ44SourceV2,
    client: [u8; 64],
    descriptor: PrivateRequestIo,
    witness_root: [u8; 64],
) -> Fixture<F> {
    fixture_with_sources(
        g as u8,
        Some((witness_root, 0)),
        Some((client, descriptor)),
        |model| {
            model.blueprint.ir_static_digest =
                PrivateTokenFoldVerifierV2::registered_ir(&BASE_IR, WID, source);
            model.blueprint.epochs_p = EPOCHS as u32;
            model.blueprint.blowup_bits = 2;
            model.blueprint.r_rand = MASK as u32;
            model.blueprint.q_cert = 1;
            model.blueprint.q_open = Q as u32;
            for s in &mut model.sources {
                s.rows_mask = ((EPOCHS + 1) * F::DEGREE) as u32;
            }
            model.sources[0].root = m.base.model_tree.root();
        },
    )
}
fn all_rows<F: ExtensionField>(f: &Fixture<F>, t: &TokenTables, g: usize) -> Vec<Vec<F>> {
    let mut rows = combined(f, &t.base, g);
    let y = f.coins[f.coins.len() - 2];
    let start = g * T + (g + 2) * F::DEGREE;
    for role in 0..4 {
        rows.push(
            (0..TW)
                .map(|c| {
                    F::from_m31(t.token[role][c])
                        + y * pack(
                            (start + role * F::DEGREE..start + (role + 1) * F::DEGREE)
                                .map(|i| t.base.witness[i][c]),
                        )
                })
                .collect(),
        );
    }
    rows
}
fn sections<F: ExtensionField>(
    f: &mut Fixture<F>,
    t: &TokenTables,
    rows: &[Vec<F>],
    override_q: Option<&[usize]>,
) -> (Vec<u8>, Vec<u8>) {
    let (four, five, _) = sections_and_queries(f, t, rows, override_q);
    (four, five)
}
fn sections_and_queries<F: ExtensionField>(
    f: &mut Fixture<F>,
    t: &TokenTables,
    rows: &[Vec<F>],
    override_q: Option<&[usize]>,
) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
    let mut table = word(rows.len() as u32);
    for (i, row) in rows.iter().enumerate() {
        table.extend(word(i as u32));
        table.push(row.len().ilog2() as u8);
        table.extend(word(row.len() as u32));
        table.extend(row.iter().flat_map(|&v| enc(v)));
    }
    let mut h = Sha512::new();
    h.update(b"OBRO-V2-DIRECT-TOKEN-PSC-FOLD-1");
    h.update(&table);
    let root = h.finalize();
    let four = [word(1), vec![0, DEPTH], root.to_vec(), table].concat();
    f.transcript
        .absorb_bytes(b"v2/token-psc-1/plan", &[DEPTH, CAP])
        .unwrap();
    f.transcript
        .absorb_pcs_level_root(0, b"v2/token-psc-1/u1", &root)
        .unwrap();
    let q = f
        .transcript
        .squeeze_query_indices(0, b"v2/token-psc-1/columns", 1 << DEPTH, Q)
        .unwrap();
    let mut five = word(3);
    for (id, tree, cols) in [
        (1, &t.base.model_tree, &t.base.model_cols),
        (WID, &t.base.witness_tree, &t.base.witness_cols),
        (ID, &t.tree, &t.cols),
    ] {
        let q = if id == ID {
            override_q.unwrap_or(&q)
        } else {
            &q
        };
        let geom = Q44SegmentGeometry {
            source_id: id,
            active_rows: cols[0].len() as u32,
            tree_depth: DEPTH,
            cap_depth: CAP,
        };
        five.extend(
            tree.open_q44(CAP, q, cols)
                .unwrap()
                .encode_segment(geom, q, &WireLimits::default())
                .unwrap(),
        );
    }
    (four, five, q)
}

fn through_four<F: ExtensionField>(f: &Fixture<F>, four: &[u8]) -> Vec<u8> {
    let mut bytes = artifact(f, four, &[]);
    bytes.truncate(bytes.len() - 8);
    let len = bytes.len() - 16;
    bytes[..16].copy_from_slice(&f.expected.header(len as u64).encode());
    bytes
}
fn through_three<F: ExtensionField>(f: &Fixture<F>) -> Vec<u8> {
    let mut bytes = through_four(f, &[]);
    bytes.truncate(bytes.len() - 8);
    let n = bytes.len() - 16;
    bytes[..16].copy_from_slice(&f.expected.header(n as u64).encode());
    bytes
}
fn checked<'a, F: ExtensionField>(
    f: &'a Fixture<F>,
    source: PrivateTokenQ44SourceV2,
) -> Result<PrivateTokenFoldVerifierV2<'a>, VerifyError> {
    PrivateTokenFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        f.gate,
        WID,
        source,
        &WireLimits::default(),
    )
}
fn test<F: ExtensionField>(g: usize) {
    let t = materials::<F>(g);
    let source = assignment();
    let mut f = instance::<F>(g, &t, source, t.tree.root());
    let rows = all_rows(&f, &t, g);
    let (four, five, queries) = sections_and_queries(&mut f, &t, &rows, None);
    let bytes = artifact(&f, &four, &five);
    let check = checked(&f, source).unwrap();
    let prefix = through_four(&f, &four);
    let draw = check.prepare_draw::<F>(&f.lookup, &prefix).unwrap();
    assert_eq!(draw.witness_root(), &t.base.witness_tree.root());
    assert_eq!(draw.row_root(), &four[6..70]);
    let early = through_three(&f);
    let local = check
        .begin_local_projection::<F>(&f.lookup, &early, &t.base.witness_tree.root())
        .unwrap();
    assert_eq!(local.psc_y(), f.coins[f.coins.len() - 2]);
    let local = local
        .derive_draw(&rows[..g + 2], rows[g + 2..].try_into().unwrap())
        .unwrap();
    assert_eq!(local.row_root(), draw.row_root());
    assert_eq!(
        local.into_source_draws(ID, source.layout).unwrap().1,
        queries
    );
    assert!(check
        .begin_local_projection::<F>(&f.lookup, &prefix, &t.base.witness_tree.root())
        .is_err());
    let (authorized, q) = draw.into_source_draws(ID, source.layout).unwrap();
    assert_eq!(authorized, &f.expected);
    assert_eq!(q, queries);
    assert!(check.prepare_draw::<F>(&f.lookup, &bytes).is_err());
    let mut bad = four.clone();
    bad[6] ^= 1;
    assert!(check
        .prepare_draw::<F>(&f.lookup, &through_four(&f, &bad))
        .is_err());
    assert!(check
        .prepare_draw::<F>(&f.lookup, &through_four(&f, &[]))
        .is_err());
    let eq = (0..T).map(|i| eq(i, &f.coins[..6])).collect::<Vec<_>>();
    let at_time = std::array::from_fn(|r| {
        rows[g + 2 + r][source.layout.mask_len()..][..T]
            .iter()
            .zip(&eq)
            .fold(F::ZERO, |s, (&x, &w)| s + x * w)
    });
    let state = check.verify_supplied_fold::<F>(&f.lookup, &bytes).unwrap();
    assert_eq!(state.counts().raw_draws, Q);
    assert_eq!(state.time_point(), &f.coins[..6]);
    state
        .check_successor_claims(&sha512(&bytes), &f.coins[..6], at_time)
        .unwrap();
    for role in 0..4 {
        let mut bad = at_time;
        bad[role] += F::ONE;
        assert!(check
            .verify_supplied_fold::<F>(&f.lookup, &bytes)
            .unwrap()
            .check_successor_claims(&sha512(&bytes), &f.coins[..6], bad)
            .is_err());
    }
    assert!(check
        .verify_supplied_fold::<F>(&f.lookup, &bytes)
        .unwrap()
        .check_successor_claims(&[0; 64], &f.coins[..6], at_time)
        .is_err());
    assert!(check
        .verify_supplied_fold::<F>(&f.lookup, &bytes)
        .unwrap()
        .check_successor_claims(&sha512(&bytes), &f.coins[1..7], at_time)
        .is_err());
    // Correct root barrier and freshly authenticated paths for a wrong role,
    // a digit-only PSC substitution, and each tampered coefficient row.
    for role in 0..4 {
        let mut wrong = rows.clone();
        let start = g * T + (g + 2 + role) * F::DEGREE;
        let digit_psc = g * T;
        let y = f.coins[f.coins.len() - 2];
        wrong[g + 2 + role][0] += y
            * (pack::<F>((digit_psc..digit_psc + F::DEGREE).map(|i| t.base.witness[i][0]))
                - pack::<F>((start..start + F::DEGREE).map(|i| t.base.witness[i][0])));
        let mut forged = instance::<F>(g, &t, source, t.tree.root());
        let (a, b) = sections(&mut forged, &t, &wrong, None);
        assert!(matches!(
            check.verify_supplied_fold::<F>(&f.lookup, &artifact(&f, &a, &b)),
            Err(VerifyError::WitnessCodewordConsistencyFailed { .. })
        ));
    }
    let mut wrong = rows.clone();
    wrong.swap(g + 2, g + 5);
    let mut forged = instance::<F>(g, &t, source, t.tree.root());
    let (a, b) = sections(&mut forged, &t, &wrong, None);
    assert!(check
        .verify_supplied_fold::<F>(&f.lookup, &artifact(&f, &a, &b))
        .is_err());
    let mut forged = instance::<F>(g, &t, source, t.tree.root());
    let (a, b) = sections(&mut forged, &t, &rows, Some(&[1, 2, 3]));
    assert!(check
        .verify_supplied_fold::<F>(&f.lookup, &artifact(&f, &a, &b))
        .is_err());
    let mut other = instance::<F>(g, &t, source, [43; 64]);
    let other_rows = all_rows(&other, &t, g);
    let (a, b) = sections(&mut other, &t, &other_rows, None);
    assert!(matches!(
        checked(&other, source)
            .unwrap()
            .verify_supplied_fold::<F>(&other.lookup, &artifact(&other, &a, &b)),
        Err(VerifyError::Merkle(_))
    ));
    assert!(PrivateWitnessFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        f.gate,
        WID,
        CAP,
        &WireLimits::default()
    )
    .is_err());
    let mut bad = five.clone();
    bad[0] = 2;
    assert!(check
        .verify_supplied_fold::<F>(&f.lookup, &artifact(&f, &four, &bad))
        .is_err());
}
#[test]
fn nc_token_psc_fold_matches_original_escrow_source_unique_witness_blocks_and_masked_endpoints() {
    test::<Ext12M31>(2);
    test::<Ext12M31>(4);
    test::<Ext16M31>(2);
    test::<Ext16M31>(4);
}
#[test]
fn nc_token_psc_rejects_unregistered_layout_aliased_sources_and_early_draws() {
    type F = Ext12M31;
    let t = materials::<F>(2);
    let s = assignment();
    let f = instance::<F>(2, &t, s, t.tree.root());
    for bad in [
        PrivateTokenQ44SourceV2 { source_id: 1, ..s },
        PrivateTokenQ44SourceV2 {
            source_id: WID,
            ..s
        },
        PrivateTokenQ44SourceV2 { draws: 1, ..s },
        PrivateTokenQ44SourceV2 { cap_depth: 12, ..s },
        PrivateTokenQ44SourceV2 {
            layout: MaskPrefixLayout::new(T, 7, 9, 0, 1, Q).unwrap(),
            ..s
        },
        PrivateTokenQ44SourceV2 {
            layout: MaskPrefixLayout::new(16, 7, 8, 0, 1, Q).unwrap(),
            ..s
        },
        PrivateTokenQ44SourceV2 {
            layout: MaskPrefixLayout::new(T, 7, 8, 0, 1, 1).unwrap(),
            ..s
        },
    ] {
        assert!(checked(&f, bad).is_err()); // Bind the original compiler IR.
        let other = instance::<F>(2, &t, bad, t.tree.root());
        assert!(checked(&other, bad).is_err()); // Even with a matching IR, enforce geometry.
    }
    let mut f = instance::<F>(2, &t, s, t.base.witness_tree.root());
    let rows = all_rows(&f, &t, 2);
    let (a, b) = sections(&mut f, &t, &rows, None);
    assert!(matches!(
        checked(&f, s)
            .unwrap()
            .verify_supplied_fold::<F>(&f.lookup, &artifact(&f, &a, &b)),
        Err(VerifyError::InvalidPolicy { .. })
    ));
}
#[cfg(feature = "proving")]
#[test]
fn detached_token_rows_match_the_client_source_implementation() {
    use oboro::core::{Redacted, Vocabulary};
    use oboro::prover::{PrivateOutputChecks, PrivateTokenOpening, PrivateTokenPlan, PzkIoWitness};
    let t = materials::<Ext12M31>(2);
    let s = assignment();
    let w = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let plan = PrivateTokenPlan {
        request_index: 0,
        source_id: ID,
        vocabulary: Vocabulary::Llama3_8B,
        checked_capacity: 16,
        layout: s.layout,
    };
    let op = PrivateTokenOpening {
        masks: Redacted::new(std::array::from_fn(|i| {
            t.token[i][..s.layout.mask_len()].to_vec()
        })),
        salts: Redacted::new(vec![[32; 64]; 1 << DEPTH]),
    };
    assert_eq!(
        w.token_source_root(&plan, 13, PrivateOutputChecks::Subset(&[0, 2]), &op)
            .unwrap(),
        t.tree.root()
    );
}

#[path = "private_token_fold_translation.rs"]
mod translation;

#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[test]
fn nc_token_psc_preopening_actual_journal_charges_each_causal_draw_before_any_opening() {
    use oboro::core::Vocabulary;
    use oboro::prover::FsWalEpochStore;
    use oboro::prover::{
        EpochStorePolicy, PrivateOutputChecks, PrivateTokenDrawJournal, PrivateTokenPlan,
        PzkIoWitness,
    };
    let original = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let source = assignment();
    let plan = PrivateTokenPlan {
        request_index: 0,
        source_id: ID,
        vocabulary: Vocabulary::Llama3_8B,
        checked_capacity: 16,
        layout: source.layout,
    };
    let path = std::env::temp_dir().join(format!(
        "oboro-private-detached-journal-{}",
        std::process::id()
    ));
    let journal = PrivateTokenDrawJournal::create(
        &original,
        plan,
        13,
        PrivateOutputChecks::Subset(&[0, 2]),
        Q,
        &path,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    let t = materials::<Ext12M31>(2);
    let limits = WireLimits::default();
    // These are preopening data in a test. No membership or relation verdict is
    // available until the independently authenticated Section 5 is supplied.
    let run = |id: u32, root: [u8; 64]| {
        let declared = PrivateTokenQ44SourceV2 {
            source_id: id,
            ..source
        };
        let mut f = instance_with_descriptor::<Ext12M31>(
            2,
            &t,
            declared,
            root,
            original.descriptor().clone(),
        );
        let rows = all_rows(&f, &t, 2);
        let (four, _, q) = sections_and_queries(&mut f, &t, &rows, None);
        let check = checked(&f, declared).unwrap();
        let pending = check
            .prepare_draw::<Ext12M31>(&f.lookup, &through_four(&f, &four))
            .unwrap();
        journal.reserve_fold(pending, &limits).map(|burn| {
            assert_eq!(burn.raw_draws(), &q);
            assert_eq!(burn.root(), &root);
            burn.attempt()
        })
    };
    assert!(run(ID + 1, *journal.root()).is_err());
    assert!(run(ID, [99; 64]).is_err());
    assert_eq!(
        FsWalEpochStore::open(&path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved(),
        0
    );
    assert_eq!(run(ID, *journal.root()).unwrap(), 0);
    assert!(run(ID, *journal.root()).is_err());
    assert_eq!(
        FsWalEpochStore::open(&path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved(),
        1
    );
    std::fs::remove_file(path).unwrap();
}

#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[test]
fn nc_token_psc_custody_binds_original_witness_before_a_single_projection() {
    use oboro::core::Vocabulary;
    use oboro::prover::{
        EpochStorePolicy, FsWalEpochStore, PrivateOutputChecks, PrivateTokenDrawJournal,
        PrivateTokenPlan, PrivateTokenPscGeneration, PzkIoWitness,
    };
    type F = Ext16M31;
    let g = 4;
    let t = materials::<F>(g);
    let s = assignment();
    let words = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let path =
        std::env::temp_dir().join(format!("oboro-private-psc-custody-{}", std::process::id()));
    let journal = PrivateTokenDrawJournal::create(
        &words,
        PrivateTokenPlan {
            request_index: 0,
            source_id: ID,
            vocabulary: Vocabulary::Llama3_8B,
            checked_capacity: 16,
            layout: s.layout,
        },
        13,
        PrivateOutputChecks::Subset(&[0, 2]),
        Q,
        &path,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    let f0 = instance_with_descriptor::<F>(g, &t, s, *journal.root(), words.descriptor().clone());
    let verifier = checked(&f0, s).unwrap();
    let count = t.base.witness.len() - 4 * F::DEGREE;
    let base = &t.base.witness[..count];
    let cap = t.base.witness.len() * (1 << DEPTH);
    assert!(PrivateTokenPscGeneration::<F>::fresh(&verifier, base, cap - 1).is_err());
    assert!(PrivateTokenPscGeneration::<F>::fresh(&verifier, &base[..count - 1], cap).is_err());
    assert!(PrivateTokenPscGeneration::<Ext12M31>::fresh(&verifier, base, cap).is_err());
    let generate = || PrivateTokenPscGeneration::<F>::fresh(&verifier, base, cap).unwrap();
    let run = |generation: PrivateTokenPscGeneration<'_, '_, F>, root: [u8; 64], bad: bool| {
        let f = instance_with_originals::<F>(
            g,
            &t,
            s,
            *journal.root(),
            words.descriptor().clone(),
            root,
        );
        let mut r = combined(&f, &t.base, g);
        if bad {
            r[0][MASK] += F::ONE;
        }
        generation.burn(
            &journal,
            &f.lookup,
            &through_three(&f),
            &r,
            &WireLimits::default(),
        )
    };
    let one = generate();
    let two = generate();
    let original_root = *one.witness_root();
    assert_ne!(original_root, *two.witness_root());
    assert!(run(two, original_root, false).is_err());
    let bad = generate();
    let bad_root = *bad.witness_root();
    assert!(run(bad, bad_root, true).is_err());
    let spent = || {
        FsWalEpochStore::open(&path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved()
    };
    assert_eq!(spent(), 0);
    let receipt = run(one, original_root, false).unwrap();
    assert_eq!(receipt.witness_root(), &original_root);
    assert_eq!(receipt.token_root(), journal.root());
    assert_eq!(receipt.attempt(), 0);
    assert_eq!(receipt.raw_draws().len(), Q);
    assert_ne!(receipt.row_root(), &original_root);
    let next = generate();
    let next_root = *next.witness_root();
    assert!(run(next, next_root, false).is_err());
    assert_eq!(spent(), 1);
    std::fs::remove_file(path).unwrap();
}

#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[path = "private_token_openings.rs"]
mod retained;

#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[path = "private_center_projection.rs"]
mod center_projection;
#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[path = "private_model_lifetime.rs"]
mod model_lifetime;

#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
#[path = "private_self_registration.rs"]
mod self_registration;
