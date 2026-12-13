use super::*;
#[test]
fn search_agrees_with_exhaustive_bounds_including_ties() {
    let norms = [PlaneNorm {
        max: 127,
        one: 127 * 16,
        squared: 127 * 127 * 16,
    }; 8];
    let x: Vec<_> = (0..16)
        .map(|j| {
            let v = 1i128 << (3 * j);
            if j % 2 == 0 {
                v + 7
            } else {
                -v - 5
            }
        })
        .collect();
    let best = |threshold: u128| widest(0, 40, |cut| residual_bound(&norms, &x, cut) <= threshold);
    let all: Vec<_> = (0..=40)
        .map(|cut| residual_bound(&norms, &x, cut))
        .collect();
    assert!(all.windows(2).all(|p| p[0] <= p[1]));
    for &v in &all {
        for t in [v, v.saturating_sub(1)] {
            assert_eq!(best(t) as usize, all.iter().rposition(|&y| y <= t).unwrap());
        }
    }
    let q: Vec<_> = (0..8).map(|_| Plane::new(&x, 0, 0)).collect();
    let all: Vec<_> = (2..=16).map(|b| digit_bound(&norms, &q, b)).collect();
    assert!(all.windows(2).all(|p| p[0] <= p[1]));
    for &v in &all {
        let width = widest_digit(|b| digit_bound(&norms, &q, b) <= v);
        assert_eq!(
            width as usize,
            2 + all.iter().rposition(|&y| y <= v).unwrap()
        );
    }
}

#[test]
fn large_grid_and_zero_inputs_obey_the_public_limits() {
    let k = 16_384;
    let norms = [PlaneNorm {
        max: 127,
        one: 127 * k as u32,
        squared: 127 * 127 * k as u32,
    }; 8];
    let grid = Bf16DigitGrid::from_descriptor(-55, 8).unwrap();
    let mut x = vec![0x3fff; k];
    x[0] = (127 - 54) << 7;
    let high = vec![(1i128 << 56) - 1; k];
    let _ = target(&norms, &high, 1);
    let _ = residual_bound(&norms, &high, 40);
    let plan = SliceSchedule::suggest(grid, &norms, &x, MAX_ROWS);
    if let Some(schedule) = plan.unwrap() {
        InputSlices::new(grid, &norms, &x, schedule.cut, &schedule.widths).unwrap();
    }
    assert!(SliceSchedule::suggest(grid, &norms, &x, 0).is_err());
    assert!(SliceSchedule::suggest(grid, &norms, &x, MAX_ROWS + 1).is_err());
    assert!(SliceSchedule::suggest(grid, &norms[..7], &x, 1).is_err());
    assert!(SliceSchedule::suggest(grid, &norms, &[], 1).is_err());
    x[0] = 0x7f80;
    assert!(SliceSchedule::suggest(grid, &norms, &x, 1).is_err());
    let zero = [0x8000, 0];
    let norms = [PlaneNorm::default(); 8];
    let schedule = SliceSchedule::suggest(grid, &norms, &zero, 2)
        .unwrap()
        .unwrap();
    let exact = InputSlices::new(grid, &norms, &zero, schedule.cut, &schedule.widths).unwrap();
    assert_eq!(exact.unverified_outputs(2, &[0, 0]).unwrap(), [0, 0]);
}
fn reference_residual(norms: &[PlaneNorm], x: &[i128], cut: u8) -> u128 {
    if cut == 0 {
        return 0;
    }
    norms
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let mut tail = Norm::default();
            for &v in x {
                tail.add(balanced_digit(v << (7 * i), cut));
            }
            w.dot_bound(tail)
        })
        .sum()
}

fn reference_digits(norms: &[PlaneNorm], q: &[i128], k: usize, bits: u8) -> i128 {
    let mut total = 0;
    for (&w, plane) in norms.iter().zip(q.chunks_exact(k)) {
        let mut terms = Norm::default();
        for &x in plane {
            terms.add(balanced_digit(x, bits));
        }
        total += w.dot_bound(terms) as i128;
    }
    total
}

fn reference_schedule(norms: &[PlaneNorm], x: &[i128], rows: usize) -> Option<SliceSchedule> {
    let threshold = target(norms, x, rows);
    let cut = widest(0, MAX_CUT, |m| reference_residual(norms, x, m) <= threshold);
    let mut q = Vec::new();
    for i in 0..norms.len() {
        q.extend(x.iter().map(|&v| split(v << (7 * i), cut).0));
    }
    let mut offset = cut;
    let mut widths = Vec::new();
    while widths.is_empty() || q.iter().any(|&v| v != 0) {
        if widths.len() == MAX_GROUPS || offset > MAX_OFFSET {
            return None;
        }
        let b = widest(2, 16, |b| {
            check_integer_span(2 * reference_digits(norms, &q, x.len(), b)).is_ok()
        });
        for v in &mut q {
            *v = (*v - balanced_digit(*v, b)) >> b;
        }
        offset += b;
        widths.push(b);
    }
    Some(SliceSchedule { cut, widths })
}

#[test]
fn cached_digits_keep_every_half_tie_and_the_live_carry() {
    let x: Vec<i128> = (0..56)
        .flat_map(|i| {
            let h = 1i128 << i;
            [-h - 1, -h, -h + 1, h - 1, h, h + 1]
        })
        .collect();
    let norms = [PlaneNorm {
        max: 127,
        one: 127 * x.len() as u32,
        squared: 127 * 127 * x.len() as u32,
    }; 8];
    for cut in 0..=MAX_CUT {
        assert_eq!(
            residual_bound(&norms, &x, cut),
            reference_residual(&norms, &x, cut)
        );
        for i in 0..8 {
            let shift = 7 * i;
            let mut plane = Plane::new(&x, shift, cut);
            let mut wide: Vec<_> = x.iter().map(|&v| split(v << shift, cut).0).collect();
            for bits in [2, 16, 12, 10, 13, 16, 15, 2, 16, 16] {
                for b in 2..=16 {
                    let mut expected = Norm::default();
                    for &q in &wide {
                        expected.add(balanced_digit(q, b));
                    }
                    let got = plane.digits(b);
                    assert_eq!(
                        (got.max, got.one, got.squared),
                        (expected.max, expected.one, expected.squared)
                    );
                }
                plane.advance(bits);
                for q in &mut wide {
                    *q = (*q - balanced_digit(*q, bits)) >> bits;
                }
                for (j, &v) in wide.iter().enumerate() {
                    let actual = plane.q.get(j).copied().unwrap_or(0);
                    assert_eq!(i128::from(actual) << plane.padding, v);
                }
            }
        }
    }
}

#[test]
fn exact_schedules_match_full_width_greedy_search() {
    for k in [1, 7, 128, 1023, 4096, MAX_NATIVE_DOT_LEN] {
        let mut input: Vec<u16> = (0..k)
            .map(|j| {
                let sign = if j % 3 == 0 { 0x8000 } else { 0 };
                sign | ((127 - (j % 48) as u16) << 7) | (j * 17 % 128) as u16
            })
            .collect();
        let d = if k == 1 { 1 } else { 8 };
        let grid = Bf16DigitGrid::from_descriptor(-55, d).unwrap();
        let norms = vec![
            PlaneNorm {
                max: 127,
                one: 127 * k as u32,
                squared: 127 * 127 * k as u32
            };
            d
        ];
        for rows in [MAX_ROWS, 1] {
            let (_, x) = checked_inputs(grid, &norms, &input).unwrap();
            let expected = reference_schedule(&norms, &x, rows);
            let got = SliceSchedule::suggest(grid, &norms, &input, rows).unwrap();
            assert_eq!(got, expected);
            input.fill(0x8000);
        }
    }
    for cap in 2..=16 {
        assert_eq!(widest_digit(|b| b <= cap), cap);
    }
}

#[test]
fn scale_residuals_before_flooring_the_norm() {
    // M=2, A=5, Q=7 for [2,1,1,1]. For three equal distances the
    // minimum comes from sqrt(21), which is not an integer.
    let norms = [
        PlaneNorm::default(),
        PlaneNorm {
            max: 2,
            one: 5,
            squared: 7,
        },
    ];
    let x = [1, 1, -1, 0];
    let bound = residual_bound(&norms, &x, 8);
    assert_eq!(bound, 586);
    assert_eq!(bound, reference_residual(&norms, &x, 8));
    assert_ne!(bound, 128 * floor_sqrt(21));
}

#[test]
fn residual_extrema_cross_the_narrow_squared_norm_boundary() {
    let k = MAX_NATIVE_DOT_LEN;
    let norm = PlaneNorm {
        max: 127,
        one: 127 * k as u32,
        squared: 127 * 127 * k as u32,
    };
    for b in [24, 25, 26, 39, 40] {
        let v = 1i128 << (b - 1);
        let x = [v, -v].repeat(k / 2);
        let expected = 127 * k as u128 * v as u128;
        assert_eq!(residual_bound(&[norm], &x, b), expected);
        assert_eq!(reference_residual(&[norm], &x, b), expected);
    }
}
