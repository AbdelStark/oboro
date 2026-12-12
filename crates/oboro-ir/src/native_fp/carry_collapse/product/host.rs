//! Adjacent product tree with implicit zero-query tails. Original leaves stay in M31.
use super::{IrError, ProductEvaluator, F, M31};
use crate::native_fp::carry_collapse::{cell::cc_workers, sumcheck::fill_eq_suffix_levels};

type Pair = [F; 2];

/// Exponentiate once per distinct multiplicity. The histogram has already
/// been validated in integer arithmetic before drawing alpha.
pub(super) fn table_product(alpha: F, mu: &[(u16, u32)]) -> F {
    let mut sorted = mu.to_vec();
    sorted.sort_unstable_by_key(|&(_, count)| count);
    let alpha2 = alpha * alpha;
    let group = |slice: &[(u16, u32)]| {
        let mut acc = F::ONE;
        for entries in slice.chunk_by(|x, y| x.1 == y.1) {
            let mut product = F::ONE;
            let mut pairs = entries.chunks_exact(2);
            for pair in &mut pairs {
                let a = M31::new(u32::from(pair[0].0));
                let b = M31::new(u32::from(pair[1].0));
                product *= alpha2 - alpha.scale_m31(a + b) + F::from_m31(a * b);
            }
            if let Some(&(v, _)) = pairs.remainder().first() {
                product *= alpha - F::from_i64(i64::from(v));
            }
            acc *= product.pow(u64::from(entries[0].1));
        }
        acc
    };
    let workers = cc_workers(sorted.len(), 2048);
    if workers == 1 {
        return group(&sorted);
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = sorted
            .chunks(sorted.len().div_ceil(workers))
            .map(|part| s.spawn(move || group(part)))
            .collect();
        handles
            .into_iter()
            .fold(F::ONE, |a, h| a * h.join().unwrap())
    })
}

struct Level {
    pairs: Vec<Pair>,
    live: usize,
    pad: F,
}

pub(super) struct HostProduct<'a> {
    queries: &'a [M31],
    alpha: F,
    root: F,
    levels: Vec<Level>,
    suffix: Vec<Vec<F>>,
    remaining: usize,
    state: Vec<Pair>,
    scratch: Vec<Pair>,
}

impl<'a> HostProduct<'a> {
    pub(super) fn new(queries: &'a [M31], mut live: usize, alpha: F) -> Self {
        let mut levels: Vec<Level> = Vec::new();
        let mut pad = alpha;
        let mut n = queries.len();
        while n >= 4 {
            n /= 2;
            live = live.div_ceil(2);
            pad *= pad;
            let count = live.div_ceil(2);
            // One extra pair supplies the missing sibling group for an odd tail.
            let mut pairs = vec![[pad; 2]; count.next_multiple_of(2)];
            if let Some(prev) = levels.last() {
                blocks(&mut pairs[..count], |start, dst| {
                    let src = &prev.pairs[2 * start..2 * (start + dst.len())];
                    F::product_join_pairs_into(src, dst);
                    []
                });
            } else {
                blocks(&mut pairs[..count], |start, dst| {
                    for (out, q) in dst.iter_mut().zip(queries[4 * start..].chunks_exact(4)) {
                        *out = core::array::from_fn(|i| {
                            let (a, b) = (q[2 * i], q[2 * i + 1]);
                            pad - alpha.scale_m31(a + b) + F::from_m31(a * b)
                        });
                    }
                    []
                });
            }
            levels.push(Level {
                pairs,
                live: count,
                pad,
            });
        }
        let root = match levels.last() {
            Some(level) => level.pairs[0][0] * level.pairs[0][1],
            None => queries
                .iter()
                .fold(F::ONE, |a, &q| a * (alpha - F::from_m31(q))),
        };
        Self {
            queries,
            alpha,
            root,
            levels,
            suffix: Vec::new(),
            remaining: 0,
            state: Vec::new(),
            scratch: Vec::new(),
        }
    }

    // The fold and its next message use the same pairs. Keep them on
    // the same worker, padding at most one sibling at the end of the tail.
    fn fold(&mut self, r: F, emit: bool) -> Pair {
        let first = self.state.is_empty();
        let live = if first {
            self.scratch.len()
        } else {
            self.state.len() / 2
        };
        let count = if emit { live.next_multiple_of(2) } else { live };
        let pad = self.levels.last().map_or(self.alpha, |l| l.pad);
        self.scratch.resize(count, [F::ZERO; 2]);
        // A shrinking ping-pong buffer retains an old entry at this index.
        if live < count {
            self.scratch[live] = [pad; 2];
        }
        let src = if first {
            self.levels.last().map(|l| l.pairs.as_slice())
        } else {
            Some(self.state.as_slice())
        };
        let eq = &self.suffix[self.remaining];
        let (queries, alpha) = (self.queries, self.alpha);
        let msg = blocks(&mut self.scratch, |start, dst| {
            let len = dst.len().min(live - start);
            if let Some(src) = src {
                F::fold_interleaved_array_into(
                    &src[2 * start..2 * (start + len)],
                    &mut dst[..len],
                    r,
                );
            } else {
                for (out, q) in dst[..len]
                    .iter_mut()
                    .zip(queries[4 * start..].chunks_exact(4))
                {
                    *out = core::array::from_fn(|i| {
                        alpha - F::from_m31(q[i]) + r.scale_m31(q[i] - q[i + 2])
                    });
                }
            }
            if emit {
                F::product_round(&eq[start / 2..(start + dst.len()) / 2], dst, None)
            } else {
                [F::ZERO; 2]
            }
        });
        std::mem::swap(&mut self.state, &mut self.scratch);
        msg
    }
}

impl ProductEvaluator for HostProduct<'_> {
    fn root(&self) -> F {
        self.root
    }

    fn begin_layer(&mut self, point: &[F]) -> Result<(), IrError> {
        self.remaining = point.len();
        fill_eq_suffix_levels(point, self.remaining - 1, &mut self.suffix);
        Ok(())
    }

    fn round(&mut self, previous: Option<F>) -> Result<Pair, IrError> {
        self.remaining -= 1;
        if let Some(r) = previous {
            return Ok(self.fold(r, true));
        }
        let mut parents = self.levels.pop().unwrap();
        parents.pairs.truncate(parents.live);
        let eq = &self.suffix[self.remaining];
        let msg = if let Some(children) = self.levels.last() {
            blocks(&mut parents.pairs, |start, pairs| {
                F::product_round(
                    &eq[start..start + pairs.len()],
                    &children.pairs[2 * start..2 * (start + pairs.len())],
                    Some(pairs),
                )
            })
        } else {
            let queries = self.queries;
            let [c, d, e] = blocks(&mut parents.pairs, |start, pairs| {
                leaf_message(
                    &eq[start..start + pairs.len()],
                    &queries[4 * start..4 * (start + pairs.len())],
                )
            });
            [c + self.alpha * d, e]
        };
        self.scratch = parents.pairs;
        Ok(msg)
    }

    fn children(&mut self, last: Option<F>) -> Result<Pair, IrError> {
        if let Some(r) = last {
            self.fold(r, false);
            debug_assert_eq!(self.state.len(), 1);
            let out = self.state[0];
            self.state.clear();
            Ok(out)
        } else if let Some(l) = self.levels.last() {
            Ok(l.pairs[0])
        } else {
            Ok(core::array::from_fn(|i| {
                self.alpha - F::from_m31(self.queries[i])
            }))
        }
    }
}

fn leaf_message(eq: &[F], queries: &[M31]) -> [F; 3] {
    const B: usize = 128;
    let mut out = [F::ZERO; 3];
    let mut terms = [[M31::ZERO; B]; 3];
    for (weights, qs) in eq.chunks(B).zip(queries.chunks(B * 4)) {
        for (i, p) in qs.chunks_exact(4).enumerate() {
            let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
            terms[0][i] = c * d - a * b;
            terms[1][i] = a + b - c - d;
            terms[2][i] = (a - c) * (b - d);
        }
        for (v, t) in out.iter_mut().zip(&terms) {
            *v += F::scale_dot_m31(weights, &t[..weights.len()]);
        }
    }
    out
}

fn blocks<const K: usize>(
    dst: &mut [Pair],
    f: impl Fn(usize, &mut [Pair]) -> [F; K] + Sync,
) -> [F; K] {
    let workers = cc_workers(dst.len(), 4096);
    if workers == 1 {
        return f(0, dst);
    }
    let size = dst.len().div_ceil(workers).next_multiple_of(128);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = dst
            .chunks_mut(size)
            .enumerate()
            .map(|(i, part)| s.spawn(move || f(i * size, part)))
            .collect();
        handles.into_iter().fold([F::ZERO; K], |a, h| {
            let b = h.join().unwrap();
            core::array::from_fn(|i| a[i] + b[i])
        })
    })
}
