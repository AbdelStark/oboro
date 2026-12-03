//! Finite model of the two wire evaluations at each depth of an eight-leaf
//! product tree. The observable is six field elements at fixed off-Boolean
//! challenges. Sumcheck messages, handoff checks, commitments and PCS openings
//! require a separate joint-distribution argument for an inference protocol.

const P: i32 = 5;
const PAIR_VIEWS: usize = 25;

fn lerp(a: i32, b: i32, x: i32) -> i32 {
    (a + x * (b - a)).rem_euclid(P)
}

// Each leaf is max - score. At least one zero leaf makes the root zero.
// Starting at the root, compute sibling evaluations at zero, one and two
// gate-index coordinates. Consecutive indices select adjacent left/right wires.
fn wire_pairs(scores: [i32; 8]) -> [[i32; 2]; 3] {
    let maximum = scores.into_iter().max().unwrap();
    let leaves = scores.map(|x| maximum - x);
    let pairs: [i32; 4] = std::array::from_fn(|i| leaves[2 * i] * leaves[2 * i + 1] % P);
    let halves = [pairs[0] * pairs[1] % P, pairs[2] * pairs[3] % P];
    assert_eq!(halves[0] * halves[1] % P, 0);
    let middle = std::array::from_fn(|side| lerp(pairs[side], pairs[2 + side], 3));
    let bottom = std::array::from_fn(|side| {
        let low = lerp(leaves[side], leaves[2 + side], 4);
        let high = lerp(leaves[4 + side], leaves[6 + side], 4);
        lerp(low, high, 2)
    });
    [halves, middle, bottom]
}

// At fixed challenges, the pair at each depth depends only on its own two
// fresh masks. The histogram for a complete six-wire view (a,b,c) is therefore
// exactly counts[0][a] * counts[1][b] * counts[2][c].
fn joint_histogram_factors(scores: [i32; 8], blind_each_depth: bool) -> [[u8; PAIR_VIEWS]; 3] {
    let wires = wire_pairs(scores);
    std::array::from_fn(|depth| {
        let mut counts = [0; PAIR_VIEWS];
        for pair_tape in 0..P * P {
            let mask = [pair_tape % P, pair_tape / P];
            let pair: [i32; 2] = std::array::from_fn(|side| {
                let value = wires[depth][side];
                if depth == 0 {
                    // The root's virtual axis interpolates a child and its fresh mask.
                    lerp(value, mask[side], 2)
                } else if blind_each_depth {
                    // The lower wire mask vanishes at both Boolean endpoints.
                    let x = if depth == 1 { 3 } else { 4 };
                    (value + x * (1 - x) * mask[side]).rem_euclid(P)
                } else {
                    value
                }
            });
            counts[(P * pair[0] + pair[1]) as usize] += 1;
        }
        counts
    })
}

#[test]
fn all_six_masked_wire_evaluations_have_the_same_joint_f5_distribution() {
    // Each row has the same maximum, with different attaining positions and ties.
    let rows = [
        [4, 3, 3, 3, 3, 3, 3, 3],
        [3, 3, 3, 3, 3, 3, 3, 4],
        [3, 4, 2, 1, 0, 2, 4, 3],
        [4; 8],
    ];
    for row in rows {
        let counts = joint_histogram_factors(row, true);
        assert_eq!(counts, [[1; PAIR_VIEWS]; 3]);
        let support: usize = counts
            .iter()
            .map(|layer| layer.iter().filter(|&&n| n != 0).count())
            .product();
        assert_eq!(support, 15_625);
    }

    // The top two wires alone have the same distribution in these two cases.
    // Leaving the other four wires clear makes their joint supports disjoint.
    let left = joint_histogram_factors(rows[0], false);
    let right = joint_histogram_factors(rows[1], false);
    assert_eq!(left[0], right[0]);
    assert_eq!(left[0], [1; PAIR_VIEWS]);
    assert!(left[1].iter().zip(right[1]).all(|(&a, b)| a == 0 || b == 0));
}
