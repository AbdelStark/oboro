//! Fixed public coins and previously fixed sampled points. Every input is synthetic.
//! Hash commitments, Merkle authentication and FS coin derivation are outside this lemma.
use super::*;

const M: usize = 3;
const Q_POS: [usize; 2] = [2, 11];

#[derive(Clone, PartialEq, Eq)]
struct Tape {
    model: Vec<Vec<M31>>,
    witness: Vec<Vec<M31>>,
}
struct Coins<F> {
    time: Vec<F>,
    output: Vec<F>,
    k: [F; M],
    beta: F,
    y: F,
    gamma: F,
}
struct Logical<F> {
    digits: Vec<Vec<F>>,
    weight: Vec<F>,
    masks: Vec<Vec<F>>,
    weight_mask: Vec<F>,
    u: Vec<F>,
    r: Vec<F>,
}

fn block<F: ExtensionField>(rows: &[Vec<M31>], start: usize, width: usize) -> Vec<F> {
    (0..width)
        .map(|c| pack((start..start + F::DEGREE).map(|row| rows[row][c])))
        .collect()
}
fn set_block<F: ExtensionField>(rows: &mut [Vec<M31>], start: usize, c: usize, value: F) {
    for (i, x) in unpack(value).into_iter().enumerate() {
        rows[start + i][c] = x;
    }
}
fn dot<F: ExtensionField>(x: &[F], y: &[F]) -> F {
    sum(x.iter().zip(y).map(|(&a, &b)| a * b))
}
fn mle<F: ExtensionField>(v: &[F], point: &[F]) -> F {
    sum(v.iter().enumerate().map(|(i, &x)| x * eq(i, point)))
}

fn eq_weights<F: ExtensionField>(point: &[F]) -> Vec<F> {
    (0..1 << point.len()).map(|i| eq(i, point)).collect()
}
fn logical<F: ExtensionField>(t: &Tape, c: &Coins<F>, g: usize) -> Logical<F> {
    let times = eq_weights(&c.time);
    let outputs = eq_weights(&c.output);
    let d = (0..g)
        .map(|z| {
            (0..K)
                .map(|k| sum((0..T).map(|i| times[i].scale_m31(t.witness[z * T + i][MASK + k]))))
                .collect()
        })
        .collect();
    let w = (0..K)
        .map(|k| sum((0..16).map(|j| outputs[j].scale_m31(t.model[j / 2][MASK + (j % 2) * K + k]))))
        .collect();
    let masks = (0..g)
        .map(|z| block::<F>(&t.witness, g * T + z * F::DEGREE, WIDTH)[MASK..MASK + K].to_vec())
        .collect();
    let wm = block::<F>(&t.model, DATA + (EPOCH + 1) * F::DEGREE, WIDTH);
    let weight_mask = (0..K)
        .map(|k| (F::ONE - c.output[0]) * wm[MASK + k] + c.output[0] * wm[MASK + K + k])
        .collect();
    let start = g * T + g * F::DEGREE;
    Logical {
        digits: d,
        weight: w,
        masks,
        weight_mask,
        u: block::<F>(&t.witness, start, WIDTH)[MASK..MASK + 3 * M + 2 + g].to_vec(),
        r: block::<F>(&t.witness, start + F::DEGREE, WIDTH)[MASK..MASK + 3 * M + 2 + g].to_vec(),
    }
}

fn psi<F: ExtensionField>(u: &[F], x: &[F], y: F, beta: F) -> F {
    let mut total = F::ZERO;
    for (i, &r) in x.iter().enumerate() {
        let w = &u[3 * i..3 * i + 3];
        total += (w[0] + r * w[1] + r * r * w[2]) * x[i + 1..].iter().fold(F::ONE, |a, &x| a * x);
    }
    for (g, &a) in u[3 * M + 2..].iter().enumerate() {
        total += a * beta.pow(g as u64) * x.iter().fold(F::ONE, |s, &r| s * r);
    }
    total + y * u[3 * M] + y * y * u[3 * M + 1]
}
fn polynomial<F: ExtensionField>(l: &Logical<F>, x: &[F], y: F, beta: F) -> F {
    let a = sum(l
        .digits
        .iter()
        .zip(&l.masks)
        .enumerate()
        .map(|(g, (d, m))| beta.pow(g as u64) * (mle(d, x) + y * mle(m, x))));
    a * (mle(&l.weight, x) + y * mle(&l.weight_mask, x)) + psi(&l.u, x, y, beta)
}
fn round<F: ExtensionField>(l: &Logical<F>, c: &Coins<F>, i: usize) -> [F; 3] {
    [0, 1, 2].map(|x| {
        sum((0..1 << (M - i - 1)).map(|tail| {
            let mut r = c.k[..i].to_vec();
            r.push(F::from_i64(x));
            for b in 0..M - i - 1 {
                r.push(F::from_i64((tail >> b) & 1));
            }
            polynomial(l, &r, F::ZERO, c.beta)
        }))
    })
}
fn terminal<F: ExtensionField>(l: &Logical<F>, c: &Coins<F>) -> [F; 3] {
    [0, 1, 2].map(|y| polynomial(l, &c.k, F::from_i64(y), c.beta))
}

// Each selected physical data row gets independent prefix corrections. The
// fixed two-point example uses the nonsingular first two basis columns 1,y.
fn fix_samples(old: &[Vec<M31>], new: &mut [Vec<M31>]) {
    let gen = CirclePoint::subgroup_generator(u32::from(LOG_DOMAIN) + 1).unwrap();
    let pts = Q_POS.map(|q| gen.mul_scalar(2 * q as u64 + 1));
    let before = columns(old);
    let after = columns(new);
    let denom = (pts[1].y - pts[0].y).inv().unwrap();
    for (i, row) in new.iter_mut().enumerate() {
        let d = Q_POS.map(|q| before[q][i] - after[q][i]);
        let slope = (d[1] - d[0]) * denom;
        row[0] += d[0] - slope * pts[0].y;
        row[1] += slope;
    }
}
// Transfer a changed physical projected data row into the fresh PSC row.
fn cancel_projection<F: ExtensionField>(
    before: &[Vec<M31>],
    after: &mut [Vec<M31>],
    data: std::ops::Range<usize>,
    mask: usize,
    bits: &[F],
    y: F,
) {
    let mult = -y.inv().unwrap();
    let projected = eq_weights(bits);
    let old_mask = block::<F>(before, mask, WIDTH);
    for (c, &m) in old_mask.iter().enumerate() {
        let shift = sum(data
            .clone()
            .enumerate()
            .map(|(i, row)| projected[i].scale_m31(after[row][c] - before[row][c])));
        set_block(after, mask, c, m + mult * shift);
    }
}
fn nonconstant<F: ExtensionField>(v: [F; 3]) -> [F; 2] {
    let c2 = (v[2] - v[1] - v[1] + v[0]).halve();
    [v[1] - v[0] - c2, c2]
}

// Use the target's logical data only. Prefix masks stay on the original
// tape and move by the deterministic translation. This permits an inverse check.
fn translate<F: ExtensionField>(old: &Tape, target: &Tape, c: &Coins<F>, g: usize) -> Tape {
    let mut new = old.clone();
    for i in 0..DATA {
        new.model[i][MASK..USED].copy_from_slice(&target.model[i][MASK..USED]);
    }
    for i in 0..g * T {
        new.witness[i][MASK..MASK + K].copy_from_slice(&target.witness[i][MASK..MASK + K]);
    }
    fix_samples(&old.model[..DATA], &mut new.model[..DATA]);
    fix_samples(&old.witness[..g * T], &mut new.witness[..g * T]);
    cancel_projection(
        &old.model,
        &mut new.model,
        0..DATA,
        DATA + (EPOCH + 1) * F::DEGREE,
        &c.output[1..],
        c.y,
    );
    for group in 0..g {
        cancel_projection(
            &old.witness,
            &mut new.witness,
            group * T..(group + 1) * T,
            g * T + group * F::DEGREE,
            &c.time,
            c.y,
        );
    }
    let a = logical::<F>(old, c, g);
    let mut b = logical::<F>(&new, c, g);
    for group in 0..g {
        b.u[3 * M + 2 + group] +=
            dot(&a.digits[group], &a.weight) - dot(&b.digits[group], &b.weight);
    }
    for i in 0..M {
        let v = round(&a, c, i);
        let w = round(&b, c, i);
        let [linear, quadratic] = nonconstant([v[0] - w[0], v[1] - w[1], v[2] - w[2]]);
        b.u[3 * i + 1] += linear;
        b.u[3 * i + 2] += quadratic;
    }
    // The final monomial constant occurs in every Boolean evaluation and
    // all earlier constants are prescribed zero. Restore total Stele sum zero.
    let mut total = F::ZERO;
    for j in 0..M {
        let w = &b.u[3 * j..3 * j + 3];
        total += F::from_i64(1 << j) * (w[0] + w[0] + w[1] + w[2]);
    }
    b.u[3 * (M - 1)] -= total * F::from_i64(1 << M).inv().unwrap();
    let v = terminal(&a, c);
    let w = terminal(&b, c);
    assert_eq!(v[0], w[0]);
    let [linear, quadratic] = nonconstant([v[0] - w[0], v[1] - w[1], v[2] - w[2]]);
    b.u[3 * M] += linear;
    b.u[3 * M + 1] += quadratic;
    let us = g * T + g * F::DEGREE;
    let rs = us + F::DEGREE;
    for (i, &u) in b.u.iter().enumerate() {
        set_block(&mut new.witness, us, MASK + i, u);
    }
    fix_samples(&old.witness[us..rs], &mut new.witness[us..rs]);
    let before = block::<F>(&old.witness, us, WIDTH);
    let after = block::<F>(&new.witness, us, WIDTH);
    let r = block::<F>(&old.witness, rs, WIDTH);
    let mul = -c.gamma.inv().unwrap();
    for i in 0..WIDTH {
        set_block(&mut new.witness, rs, i, r[i] + mul * (after[i] - before[i]));
    }
    new
}

#[derive(PartialEq, Eq)]
struct View<F> {
    algebra: Vec<F>,
    rows: Vec<Vec<F>>,
    model_columns: Vec<Vec<M31>>,
    witness_columns: Vec<Vec<M31>>,
}
fn view<F: ExtensionField>(t: &Tape, c: &Coins<F>, g: usize) -> View<F> {
    let l = logical(t, c, g);
    let mut algebra: Vec<_> = (0..g)
        .map(|i| dot(&l.digits[i], &l.weight) + l.u[3 * M + 2 + i])
        .collect();
    for i in 0..M {
        algebra.extend(round(&l, c, i));
    }
    algebra.extend(terminal(&l, c));
    algebra.push(psi(&l.r, &c.k, c.y, c.beta));
    let times = eq_weights(&c.time);
    let mut rows: Vec<Vec<_>> = (0..g)
        .map(|i| {
            let m = block::<F>(&t.witness, g * T + i * F::DEGREE, WIDTH);
            (0..WIDTH)
                .map(|col| {
                    sum((0..T).map(|r| times[r].scale_m31(t.witness[i * T + r][col])))
                        + c.y * m[col]
                })
                .collect()
        })
        .collect();
    rows.push(folded(&t.model, &c.output[1..], c.y, EPOCH));
    let us = g * T + g * F::DEGREE;
    rows.push(
        block::<F>(&t.witness, us, WIDTH)
            .into_iter()
            .zip(block(&t.witness, us + F::DEGREE, WIDTH))
            .map(|(u, r)| u + c.gamma * r)
            .collect(),
    );
    let opened = |s: &[Vec<M31>]| {
        let cols = columns(s);
        Q_POS.map(|q| cols[q].clone()).to_vec()
    };
    View {
        algebra,
        rows,
        model_columns: opened(&t.model),
        witness_columns: opened(&t.witness),
    }
}

fn run<F: ExtensionField>(g: usize, nonbase: F) {
    let tables = tables::<F>(g);
    let old = Tape {
        model: tables.model,
        witness: tables.witness,
    };
    let mut target = old.clone();
    // Two worlds differ in every logical matrix row and every private digit.
    for (j, m) in target.model[..DATA].iter_mut().enumerate() {
        for (k, v) in m[MASK..USED].iter_mut().enumerate() {
            *v += M31::from_i64((1 + j + 2 * k) as i64);
        }
    }
    for (t, row) in target.witness[..g * T].iter_mut().enumerate() {
        for (k, v) in row[MASK..MASK + K].iter_mut().enumerate() {
            *v -= M31::from_i64((2 + t + k) as i64);
        }
    }
    // Include Boolean and collision-degenerate coordinates. Only y and gamma
    // must be invertible. No step divides by a sampled sumcheck coordinate or beta.
    for (beta, k, y, gamma) in [
        (
            nonbase,
            [nonbase, F::from_i64(3), F::from_i64(0)],
            nonbase + F::ONE,
            F::from_i64(7),
        ),
        (F::ZERO, [F::ZERO, F::ONE, F::ONE], F::ONE, nonbase),
        (F::ONE, [F::ONE, F::ZERO, F::ZERO], nonbase, F::ONE),
    ] {
        let c = Coins {
            time: vec![
                nonbase,
                F::ONE,
                F::from_i64(2),
                F::ZERO,
                F::from_i64(4),
                nonbase + F::ONE,
            ],
            output: vec![F::from_i64(5), nonbase, F::from_i64(-2), F::ONE],
            k,
            beta,
            y,
            gamma,
        };
        let changed = translate(&old, &target, &c, g);
        let a = view(&old, &c, g);
        let b = view(&changed, &c, g);
        assert!(a.algebra == b.algebra);
        assert!(a.rows == b.rows);
        assert!(a.model_columns == b.model_columns);
        assert!(a.witness_columns == b.witness_columns);
        assert!(translate(&changed, &old, &c, g) == old);
    }
}
#[test]
fn private_singleton_joint_fixed_coin_view_has_reversible_tape_translation() {
    run::<Ext12M31>(2, Ext12M31::W);
    run::<Ext12M31>(4, Ext12M31::W);
    let mut word = [0u8; 64];
    word[4] = 1;
    let ext = Ext16M31::read_le_bytes(&word).unwrap();
    run::<Ext16M31>(2, ext);
    run::<Ext16M31>(4, ext);
}
