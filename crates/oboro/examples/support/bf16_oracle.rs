use oboro::ir::native_fp::bf16_dot;
use std::error::Error;
use std::io;

pub(super) fn check_outputs(
    weights: &[u16],
    input: &[u16],
    out: &[u16],
) -> Result<(), Box<dyn Error>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let per_worker = out.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = weights
            .chunks(per_worker * input.len())
            .zip(out.chunks(per_worker))
            .map(|(matrix, ys)| {
                scope.spawn(move || {
                    for (row, &y) in matrix.chunks_exact(input.len()).zip(ys) {
                        if bf16_dot(row, input)?.bits != y {
                            return Err(oboro::ir::native_fp::NativeFpError::ClaimMismatch);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for task in handles {
            task.join()
                .map_err(|_| io::Error::other("CPU projection check worker stopped"))??;
        }
        Ok(())
    })
}
