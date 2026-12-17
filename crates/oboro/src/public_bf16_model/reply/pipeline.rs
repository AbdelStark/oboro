//! Pass each layer history to exactly one successor, in group order.
use super::{invalid, OboroError, ReplaySequence, ReplayStripe};
use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;

pub(super) enum Mode<'a> {
    Serial(&'a mut ReplaySequence),
    Pipeline(Option<Receiver<ReplayStripe>>, Option<Sender<ReplayStripe>>),
}

pub(super) fn groups<T: Send, R: Send>(
    work: Vec<T>,
    graph: &mut ReplaySequence,
    workers: usize,
    run: impl Fn(usize, T, Mode<'_>) -> Result<R, OboroError> + Sync,
) -> Result<Vec<R>, OboroError> {
    if workers < 2 || work.len() < 2 {
        return work
            .into_iter()
            .enumerate()
            .map(|(i, g)| run(i, g, Mode::Serial(graph)))
            .collect();
    }
    thread::scope(|scope| {
        let run = &run;
        let mut incoming = None;
        let n = work.len();
        let mut results = Vec::with_capacity(n);
        let mut pending = VecDeque::new();
        let join = |task: thread::ScopedJoinHandle<'_, Result<R, OboroError>>| {
            task.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
        };
        for (i, g) in work.into_iter().enumerate() {
            if pending.len() == workers {
                results.push(join(pending.pop_front().unwrap())?);
            }
            let previous = incoming.take();
            let next = (i + 1 < n).then(|| {
                let (tx, rx) = channel();
                incoming = Some(rx);
                tx
            });
            let mode = Mode::Pipeline(previous, next);
            pending.push_back(thread::Builder::new().spawn_scoped(scope, move || run(i, g, mode))?);
        }
        for task in pending {
            results.push(join(task)?);
        }
        Ok(results)
    })
}

pub(super) fn receive(
    previous: &Option<Receiver<ReplayStripe>>,
    shape: &super::SingletonShape,
    first: usize,
) -> Result<ReplayStripe, OboroError> {
    match previous {
        Some(rx) => rx
            .recv()
            .map_err(|_| invalid("missing earlier layer history")),
        None => Ok(ReplayStripe::new(shape, super::EPSILON_BITS, first)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        public_bf16_model::{model_shape, EPSILON_BITS},
        VerifyError,
    };

    #[test]
    fn losing_an_earlier_history_rejects_the_whole_pipeline() {
        let shape = model_shape().unwrap();
        let run = |bad| {
            let mut graph = ReplaySequence::new(&shape, EPSILON_BITS).unwrap();
            groups((0..7).collect(), &mut graph, 3, |i, j, mode| {
                assert_eq!(i, j);
                let Mode::Pipeline(previous, next) = mode else {
                    panic!("expected pipeline")
                };
                for first in (0..shape.layers).step_by(ReplayStripe::LAYERS) {
                    let stripe = receive(&previous, &shape, first)?;
                    if i == bad && first == 4 {
                        return Err(invalid("bad group"));
                    }
                    if let Some(tx) = &next {
                        let _ = tx.send(stripe);
                    }
                }
                Ok(i)
            })
        };
        assert_eq!(run(7).unwrap(), (0..7).collect::<Vec<_>>());
        for i in [0, 1, 2, 3, 6] {
            assert!(matches!(
                run(i),
                Err(OboroError::Verify(VerifyError::InvalidPolicy {
                    reason: "bad group"
                }))
            ));
        }
    }
}
