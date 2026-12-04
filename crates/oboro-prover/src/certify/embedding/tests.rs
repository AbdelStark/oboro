use super::*;
use oboro_core::secret::EntropyError;
use oboro_core::{sha512, Ext12M31};
use oboro_cuda::CudaError;
use std::io;

// Fixed independent salt material makes the reference tree's complete path
// comparable byte-for-byte, even if the registrar changes its batching.
pub(super) struct SaltTape<'a>(pub(super) &'a [u8]);

impl EntropySource for SaltTape<'_> {
    fn fill_bytes(&mut self, out: &mut [u8]) -> Result<(), EntropyError> {
        if self.0.len() < out.len() {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
        }
        let (next, rest) = self.0.split_at(out.len());
        out.copy_from_slice(next);
        self.0 = rest;
        Ok(())
    }
}

pub(super) fn feed_irregular(
    mut payload: &[u8],
    consume: &mut dyn FnMut(&[u8]) -> Result<(), ProverError>,
) -> Result<(), ProverError> {
    for size in [1, 13, 2047, 7, 3, 511].into_iter().cycle() {
        if payload.is_empty() {
            return consume(&[]);
        }
        let (part, rest) = payload.split_at(size.min(payload.len()));
        consume(part)?;
        payload = rest;
    }
    unreachable!()
}

#[test]
fn streamed_physical_tensor_matches_padded_tree_across_byte_and_block_boundaries() {
    // Includes partial BF16 words, partial rows, the end of one full GPU
    // batch and a final partial batch before registering the padded leaves.
    for (vocab, width, token) in [(515usize, 3usize, 514usize), (512, 3, 0), (1, 1, 0)] {
        let leaves = vocab.next_power_of_two();
        let words: Vec<_> = (0..vocab * width)
            .map(|i| {
                let magnitude = (i as u16 * 3) & 0x7f7f;
                if i % 2 == 0 {
                    magnitude | 0x8000
                } else {
                    magnitude
                }
            })
            .collect();
        let payload: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut cols: Vec<Vec<M31>> = words
            .chunks_exact(width)
            .map(|row| row.iter().map(|&word| M31::new(u32::from(word))).collect())
            .collect();
        cols.resize(leaves, vec![M31::ZERO; width]);
        let salts: Vec<_> = (0..leaves)
            .map(|i| sha512(&(i as u64).to_le_bytes()))
            .collect();
        let mut tape = SaltTape(salts.as_flattened());
        let registrations = register_rows(
            17,
            width,
            vocab,
            [token, 0],
            &CpuReferenceGpuBackend,
            &mut tape,
            |consume| feed_irregular(&payload, consume),
        )
        .unwrap();
        assert!(tape.0.is_empty());
        let tree = SaltedMerkleTree512::build(17, &cols, salts).unwrap();
        for (registration, token) in registrations.into_iter().zip([token, 0]) {
            assert_eq!(registration.raw_sha512, sha512(&payload));
            assert_eq!(
                registration.words,
                words[token * width..(token + 1) * width]
            );
            assert_eq!(registration.root, tree.root());
            assert_eq!(registration.path, tree.open(token).unwrap());
        }
    }
}

#[test]
fn rejects_partial_extra_nonfinite_rows_and_preserves_input_errors() {
    let run = |p: &[u8], token, salt_bytes: usize| {
        let tape = vec![0; salt_bytes];
        register_rows(
            1,
            2,
            3,
            [token],
            &CpuReferenceGpuBackend,
            &mut SaltTape(&tape),
            |consume| feed_irregular(p, consume),
        )
    };
    for bad in [&[0; 11][..], &[0; 13], &[0; 10]] {
        assert!(matches!(
            run(bad, 0, 256),
            Err(ProverError::InvalidGeometry { .. })
        ));
    }
    let mut invalid = [0; 12];
    invalid[10..].copy_from_slice(&0xff81u16.to_le_bytes());
    assert!(matches!(
        run(&invalid, 0, 256),
        Err(ProverError::InvalidGeometry {
            reason: "nonfinite public embedding word"
        })
    ));
    assert!(matches!(
        run(&[0; 12], 3, 256),
        Err(ProverError::InvalidGeometry { .. })
    ));
    assert!(matches!(
        run(&[0; 12], 0, 192),
        Err(ProverError::EntropyFailure(_))
    ));
    let interrupted = register_rows(
        1,
        2,
        3,
        [0],
        &CpuReferenceGpuBackend,
        &mut SaltTape(&[]),
        |consume| {
            consume(&[0])?;
            Err(ShardError::FileChanged.into())
        },
    );
    assert!(matches!(
        interrupted,
        Err(ProverError::Shard(ShardError::FileChanged))
    ));
}

#[derive(Clone, Copy)]
enum Fault {
    Leaf,
    Parent,
    Driver,
}

impl GpuKernelBackend for Fault {
    fn tensor_core_split_gemv_ext12(
        &self,
        _: &[Ext12M31],
        _: &[i8],
        _: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        unreachable!()
    }
    fn lazy_dot_m31(&self, _: &[M31], _: &[M31]) -> M31 {
        unreachable!()
    }
    fn sha512_salted_leaves(
        &self,
        source_id: u32,
        rows: u32,
        first: u64,
        columns: &[M31],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        if matches!(self, Self::Driver) {
            return Err(CudaError::DeviceNotAvailable);
        }
        CpuReferenceGpuBackend.sha512_salted_leaves(source_id, rows, first, columns, salts, out)?;
        if matches!(self, Self::Leaf) {
            out[0][0] ^= 1;
        }
        Ok(())
    }
    fn sha512_merkle_layer(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        CpuReferenceGpuBackend.sha512_merkle_layer(children, out)?;
        if matches!(self, Self::Parent) {
            out[0][0] ^= 1;
        }
        Ok(())
    }
}

#[test]
fn backend_corruption_outside_selected_row_and_runtime_errors_reject_registration() {
    let run = |fault| {
        register_rows(1, 2, 3, [2], &fault, &mut SaltTape(&[0; 256]), |consume| {
            consume(&[0; 12])
        })
    };
    assert!(matches!(
        run(Fault::Leaf),
        Err(ProverError::InvalidGeometry {
            reason: "embedding leaf hash differs from CPU"
        })
    ));
    assert!(matches!(
        run(Fault::Parent),
        Err(ProverError::InvalidGeometry {
            reason: "embedding parent hash differs from CPU"
        })
    ));
    assert!(matches!(
        run(Fault::Driver),
        Err(ProverError::Cuda(CudaError::DeviceNotAvailable))
    ));
}
