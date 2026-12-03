use super::*;
use crate::Vocabulary;
use oboro_core::{ArithmeticProfile, ChallengePhase, ObroHeader, RegimeFlags};

fn rooted(profile: ArithmeticProfile) -> Transcript512 {
    let mut tr = Transcript512::new(b"public/PV/test");
    tr.absorb_wire_header(&ObroHeader::new(profile, RegimeFlags::default_zk_cached(), 0).encode())
        .unwrap();
    tr.absorb_phase1_root(b"public fixture source", &[23; 64])
        .unwrap();
    tr
}

fn transcript() -> Transcript512 {
    rooted(ArithmeticProfile::ExactCqis12M31WorldB)
}

fn direct_fold(beta: F, values: &[F; 5]) -> F {
    values
        .iter()
        .enumerate()
        .fold(F::ZERO, |s, (i, &v)| s + beta.pow(i as u64) * v)
}

#[test]
fn post_absorb_beta_and_five_projections_match_independent_powers() {
    let claims = core::array::from_fn(|l| F::W * F::from_i64(l as i64 + 9));
    let digits =
        core::array::from_fn(|l| (0..7).map(|k| F::from_i64(((l + k) % 16) as i64)).collect());
    let run = |c: &[F; 5]| fold_pv_value_limbs_rlc(&mut transcript(), c, &digits).unwrap();
    let (beta, y, v) = run(&claims);
    assert_eq!(y, direct_fold(beta, &claims));
    for (i, value) in v.iter().enumerate() {
        assert_eq!(
            *value,
            direct_fold(beta, &core::array::from_fn(|l| digits[l][i]))
        );
    }
    let mut manual = transcript();
    manual.begin_typed_claim_batch::<F>(5).unwrap();
    for (l, claim) in claims.iter().enumerate() {
        assert!(manual.squeeze_batch_rlc_challenge::<F>(b"beta_pv").is_err());
        manual
            .absorb_virtual_claim(format!("value/sum/{l}").as_bytes(), *claim)
            .unwrap();
        let mut changed = claims;
        changed[l] += F::ONE;
        assert_ne!(run(&changed).0, beta);
    }
    assert_eq!(
        manual.squeeze_batch_rlc_challenge::<F>(b"beta_pv").unwrap(),
        beta
    );
}

#[test]
fn malformed_digits_shape_or_transcript_fail_before_challenge() {
    let claims = [F::ONE; 5];
    let mut digits = core::array::from_fn(|_| vec![F::from_i64(15)]);
    let mut tr = transcript();
    let seq = tr.sequence();
    for bad in [F::from_i64(16), -F::ONE, F::W] {
        digits[4][0] = bad;
        assert_eq!(
            fold_pv_value_limbs_rlc(&mut tr, &claims, &digits),
            Err(MoeError::InvalidPvLimb)
        );
        assert_eq!(tr.sequence(), seq);
    }
    digits[4].clear();
    assert_eq!(
        fold_pv_value_limbs_rlc(&mut tr, &claims, &digits),
        Err(MoeError::InvalidAttentionGeometry)
    );
    assert_eq!(tr.sequence(), seq);
    digits[4].push(F::ZERO);
    let mut wrong = rooted(ArithmeticProfile::ExactCqis16M31Td);
    let seq = wrong.sequence();
    assert!(matches!(
        fold_pv_value_limbs_rlc(&mut wrong, &claims, &digits),
        Err(MoeError::Transcript(_))
    ));
    assert_eq!(wrong.sequence(), seq);
    assert!(
        fold_pv_value_limbs_rlc(&mut Transcript512::new(b"unbound"), &claims, &digits).is_err()
    );
}

fn eq(point: &[F], index: usize) -> F {
    point.iter().enumerate().fold(F::ONE, |acc, (i, &r)| {
        acc * if (index >> i) & 1 == 1 { r } else { F::ONE - r }
    })
}

#[test]
fn a_single_probability_read_checks_all_public_outputs_and_the_integer_partition() {
    for model in [Vocabulary::Llama3_8B, Vocabulary::Maverick] {
        let graph = AttentionTileGraph::new(model, 3, 2).unwrap();
        let heads = graph.query_heads();
        let hr = vec![F::W; heads.next_power_of_two().ilog2() as usize];
        let ir = [F::from_i64(2); 10];
        let dr = [F::from_i64(-2); 7];
        let tile = PublicPvTile::new(&graph, &graph.tile(0, 0).unwrap(), &hr, &ir, &dr).unwrap();
        let digits = (0..8 * 2 * 128)
            .map(|idx| {
                let g = idx / 256;
                let j = idx / 128 % 2;
                let d = idx % 128;
                core::array::from_fn(|l| ((g + 3 * j + d + l * l) % 16) as u8)
            })
            .collect::<Vec<_>>();
        let mut p = Vec::new();
        let mut sums = Vec::new();
        let mut claims = [F::ZERO; 5];
        let d_mass: Vec<_> = (0..128).map(|d| eq(&dr, d)).collect();
        for h in 0..heads {
            let g = match model {
                Vocabulary::Llama3_8B => h / 4,
                Vocabulary::Maverick => h / 5,
            };
            for i in 0..2 {
                let row = [u16::MAX, if i == 0 { 0 } else { (h + 3) as u16 }];
                p.extend_from_slice(&row);
                sums.push(u32::from(row[0]) + u32::from(row[1]));
                let out_mass = eq(&hr, h) * eq(&ir, i);
                // Direct oracle: exact integer dot per channel and limb,
                // followed by interpolation of the head, query and channel outputs.
                for (d, &dm) in d_mass.iter().enumerate() {
                    let mass = out_mass * dm;
                    for l in 0..5 {
                        let dot = row
                            .iter()
                            .enumerate()
                            .map(|(j, &p)| {
                                u32::from(p) * u32::from(digits[(2 * g + j) * 128 + d][l])
                            })
                            .sum::<u32>();
                        claims[l] += mass.scale_m31(M31::from_u64(u64::from(dot)));
                    }
                }
            }
        }
        let digest = tile.source_digest(&digits, &p).unwrap();
        let mut reads = 0;
        let mut tr = tile
            .check(
                transcript(),
                &digest,
                &digits,
                p.iter().copied().inspect(|_| reads += 1),
                &sums,
                &claims,
            )
            .unwrap();
        assert_eq!(reads, heads * 2 * 2);
        tr.squeeze_ext12(ChallengePhase::Rlc, b"following-public-operation")
            .unwrap();

        let mut altered = claims;
        altered[4] += F::ONE;
        assert_eq!(
            tile.check(
                transcript(),
                &digest,
                &digits,
                p.iter().copied(),
                &sums,
                &altered
            )
            .unwrap_err(),
            MoeError::InvalidPvClaim
        );
        let mut altered = sums.clone();
        altered[0] -= 1;
        assert_eq!(
            tile.check(
                transcript(),
                &digest,
                &digits,
                p.iter().copied(),
                &altered,
                &claims
            )
            .unwrap_err(),
            MoeError::InvalidPvClaim
        );
        let mut future = p.clone();
        future[1] = 1;
        altered[0] = sums[0] + 1;
        let future_digest = tile.source_digest(&digits, &future).unwrap();
        assert_eq!(
            tile.check(
                transcript(),
                &future_digest,
                &digits,
                future,
                &altered,
                &claims
            )
            .unwrap_err(),
            MoeError::InvalidPvClaim
        );
        assert_eq!(
            tile.check(
                transcript(),
                &digest,
                &digits,
                p.iter().copied().take(p.len() - 1),
                &sums,
                &claims
            )
            .unwrap_err(),
            MoeError::InvalidAttentionGeometry
        );
        assert_eq!(
            tile.check(
                transcript(),
                &digest,
                &digits,
                p.iter().copied().chain([0]),
                &sums,
                &claims
            )
            .unwrap_err(),
            MoeError::InvalidAttentionGeometry
        );
        let mut wrong_digest = digest;
        wrong_digest[55] ^= 1;
        assert_eq!(
            tile.check(transcript(), &wrong_digest, &digits, p, &sums, &claims)
                .unwrap_err(),
            MoeError::InvalidPvClaim
        );
    }
}

#[test]
fn public_source_framing_has_a_stable_digest() {
    let graph = AttentionTileGraph::new(Vocabulary::Llama3_8B, 0, 1).unwrap();
    let tile = PublicPvTile::new(
        &graph,
        &graph.tile(0, 0).unwrap(),
        &[F::ZERO; 5],
        &[F::ZERO; 10],
        &[F::ZERO; 7],
    )
    .unwrap();
    let values = vec![[0, 1, 2, 3, 4]; 1024];
    let p: Vec<_> = (0u16..32).collect();
    let digest = tile.source_digest(&values, &p).unwrap();
    // Independently computed SHA-512 using the source tag, <7Q metadata,
    // 1,024 copies of [0,1,2,3,4], and <32H probabilities in ascending order.
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex,"12477c30f68e56cbb4556941d837778ee06445388d03d03378f22bffc6dbd878fcc268b072f11524003688ad83a9302a0d6e520acfa21a5180e9d0853943ff8d");
    let sums: Vec<_> = p.iter().copied().map(u32::from).collect();
    let mut actual = tile
        .check(
            transcript(),
            &digest,
            &values,
            p.iter().copied(),
            &sums,
            &[F::ZERO; 5],
        )
        .unwrap();
    // Independent SHA-512 of statement tag, trusted source digest, 22 zero
    // Ext12 points (48 bytes each) and <32I row partitions.
    let digest_hex = "237ef187ed6355f07f65e30a5bcfb9aec58b1cb575903607a28dfc14b228abfe02f162a2e8b48a313d5376d76176baf270664bfca21193798407223b29abf09b";
    let statement_digest =
        core::array::from_fn(|i| u8::from_str_radix(&digest_hex[2 * i..2 * i + 2], 16).unwrap());
    let mut replay = transcript();
    replay.begin_typed_claim_batch::<F>(5).unwrap();
    replay
        .absorb_digest(b"public/PV/tile-statement", &statement_digest)
        .unwrap();
    for l in 0..5 {
        replay
            .absorb_virtual_claim(format!("value/sum/{l}").as_bytes(), F::ZERO)
            .unwrap();
    }
    replay.squeeze_batch_rlc_challenge::<F>(b"beta_pv").unwrap();
    assert_eq!(
        actual
            .squeeze_ext12(ChallengePhase::Rlc, b"continuation")
            .unwrap(),
        replay
            .squeeze_ext12(ChallengePhase::Rlc, b"continuation")
            .unwrap()
    );
    // All coordinates select head zero (whose probability and projections vanish).
    // Choosing another source with the same clear claims still changes the trusted digest.
    let mut other = values;
    other[1023][4] = 9;
    assert_eq!(
        tile.check(transcript(), &digest, &other, p, &sums, &[F::ZERO; 5])
            .unwrap_err(),
        MoeError::InvalidPvClaim
    );
    other[0][0] = 16;
    assert_eq!(
        tile.source_digest(&other, &[0; 32]),
        Err(MoeError::InvalidPvLimb)
    );
}

#[test]
fn full_key_block_reaches_the_signed_integer_span_bound() {
    let partition = 1_024u32 * u32::from(u16::MAX);
    let dot = partition * 15;
    assert_eq!(dot, 1_006_617_600);
    check_integer_span(i128::from(dot)).unwrap();
    let digits = core::array::from_fn(|_| vec![F::from_i64(15); CAUSAL_TILE_DIM]);
    let claims = [F::from_i64(i64::from(dot)); 5];
    let (_, claimed, v) = fold_pv_value_limbs_rlc(&mut transcript(), &claims, &digits).unwrap();
    let observed = v.iter().fold(F::ZERO, |s, &v| {
        s + v.scale_m31(M31::from_u64(u64::from(u16::MAX)))
    });
    assert_eq!(observed, claimed);
}
