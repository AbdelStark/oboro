//! Independent position checks over a bounded group of opened public K/V rows.
use super::{
    execute, finite_row, rotate, CausalSequence, KeyValue, Position, SingletonResult,
    SingletonSource, MAX_SEQUENCE_POSITIONS,
};
use oboro_ir::native_fp::NativeFpError;

/// Discard all provisional rows if any check fails or an enclosing call unwinds.
struct PendingGroup<'a> {
    graph: &'a mut CausalSequence,
    start: usize,
    committed: bool,
}

impl Drop for PendingGroup<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.graph.tokens.truncate(self.start);
            for layer in &mut self.graph.history {
                layer.truncate(self.start);
            }
        }
    }
}

impl CausalSequence {
    /// The candidate history can come from untrusted data. Each complete graph
    /// recomputes its K/V and must agree with the stored rows at that position.
    /// No later position can read a current or future row, and no prefix from
    /// this group survives unless every full graph and ordered callback passes.
    /// Each source belongs to one token and may run concurrently. `opened`
    /// returns its raw (pre-rotation) key and value for each layer. `check`
    /// receives completed source/result pairs in chronological order. Group
    /// size is at most 32 positions and worker count must be in 1..=8. A
    /// rejected group restores the sequence. Sources and external callbacks
    /// retain any side effects they have already performed.
    pub fn append_opened_group<S: SingletonSource + Send>(
        &mut self,
        tokens: &[u32],
        sources: &mut [S],
        opened: impl Fn(&S, usize) -> Result<(&[u16], &[u16]), S::Error>,
        workers: usize,
        mut check: impl FnMut(usize, &S, &SingletonResult) -> Result<(), S::Error>,
    ) -> Result<Vec<SingletonResult>, S::Error>
    where
        S::Error: Send,
    {
        let start = self.tokens.len();
        if !(1..=32).contains(&tokens.len())
            || sources.len() != tokens.len()
            || start + tokens.len() > MAX_SEQUENCE_POSITIONS
            || !(1..=8).contains(&workers)
        {
            return Err(NativeFpError::Shape.into());
        }
        let mut group = PendingGroup {
            graph: self,
            start,
            committed: false,
        };
        let width = group.graph.shape.kv_heads * group.graph.shape.head_width;
        for (p, source) in sources.iter().enumerate() {
            for (layer, history) in group.graph.history.iter_mut().enumerate() {
                let (key, value) = opened(source, layer)?;
                finite_row(key, width)?;
                finite_row(value, width)?;
                let key = if start + p == 0 {
                    key.to_vec()
                } else {
                    rotate(key, start + p)?
                };
                history.push(KeyValue {
                    key,
                    value: value.to_vec(),
                });
            }
        }
        group.graph.tokens.extend_from_slice(tokens);
        let chunk_size = tokens.len().div_ceil(workers);
        let graph: &CausalSequence = group.graph;
        let results = std::thread::scope(|scope| {
            let mut chunks = sources.chunks_mut(chunk_size).enumerate();
            let run = |index: usize, chunk: &mut [S]| {
                chunk
                    .iter_mut()
                    .enumerate()
                    .map(|(i, source)| {
                        graph.verify_provisional(start + index * chunk_size + i, source)
                    })
                    .collect::<Result<Vec<_>, S::Error>>()
            };
            let (index, first) = chunks.next().expect("nonempty bounded cohort");
            let handles: Vec<_> = chunks
                .map(|(i, chunk)| scope.spawn(move || run(i, chunk)))
                .collect();
            let mut results = run(index, first);
            // Join every submitted chunk before propagating an error.
            for handle in handles {
                let next = handle
                    .join()
                    .unwrap_or_else(|_| Err(NativeFpError::ClaimMismatch.into()));
                results = results.and_then(|mut complete| {
                    complete.extend(next?);
                    Ok(complete)
                });
            }
            results
        })?;
        for (p, (source, result)) in sources.iter().zip(&results).enumerate() {
            check(p, source, result)?;
        }
        group.committed = true;
        Ok(results)
    }

    fn verify_provisional<S: SingletonSource>(
        &self,
        p: usize,
        source: &mut S,
    ) -> Result<SingletonResult, S::Error> {
        let mut pending = Vec::with_capacity(self.shape.layers);
        let result = execute(
            &self.shape,
            self.tokens[p],
            self.epsilon_bits,
            source,
            &mut Position::Sequence {
                prior_tokens: &self.tokens[..p],
                history: &self.history,
                pending: &mut pending,
            },
        )?;
        if pending.len() != self.history.len()
            || pending
                .iter()
                .zip(&self.history)
                .any(|(actual, layer)| *actual != layer[p])
        {
            return Err(NativeFpError::ClaimMismatch.into());
        }
        Ok(result)
    }
}
