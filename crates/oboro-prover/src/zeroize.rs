use crate::{CertifiedModelArtifact, MoeStepWitness, PrivateStepWitness};
use core::ops::{Deref, DerefMut};
use oboro_core::M31;
use oboro_zeroize::zeroize_with;

/// Owns a private work buffer until it is erased or handed to another erasing owner.
/// Callers allocate each row to its final capacity before writing secrets.
pub(super) struct SecretVec<T> {
    values: Vec<T>,
    erase: fn(&mut [T]),
}

impl<T: Copy + Default> SecretVec<T> {
    pub(super) fn new(values: Vec<T>) -> Self {
        Self {
            values,
            erase: |values| zeroize_with(values, T::default()),
        }
    }
}

impl SecretVec<[u8; 64]> {
    pub(super) fn salts(values: Vec<[u8; 64]>) -> Self {
        Self {
            values,
            erase: |values| zeroize_with(values, [0; 64]),
        }
    }
}

impl<T: Copy + Default> SecretVec<Vec<T>> {
    pub(super) fn rows(values: Vec<Vec<T>>) -> Self {
        Self {
            values,
            erase: |rows| {
                for row in rows {
                    zeroize_with(row, T::default());
                }
            },
        }
    }
}

impl<T> SecretVec<T> {
    pub(super) fn into_vec(mut self) -> Vec<T> {
        core::mem::take(&mut self.values)
    }
}

impl<T> Deref for SecretVec<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<T> DerefMut for SecretVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}

impl<T> Drop for SecretVec<T> {
    fn drop(&mut self) {
        (self.erase)(&mut self.values);
    }
}

impl Drop for CertifiedModelArtifact {
    fn drop(&mut self) {
        zeroize_with(&mut self.weights_s8, 0);
        for row in self.coeff_rows.iter_mut().chain(&mut self.codeword_columns) {
            zeroize_with(row, M31::ZERO);
        }
    }
}

impl Drop for PrivateStepWitness {
    fn drop(&mut self) {
        zeroize_with(&mut self.activations_i16, 0);
        // Option drops the owned router witness after this method returns.
    }
}

impl Drop for MoeStepWitness {
    fn drop(&mut self) {
        zeroize_with(&mut self.clamped_logits, 0);
        zeroize_with(core::slice::from_mut(&mut self.winner_expert), 0);
        zeroize_with(core::slice::from_mut(&mut self.max_score), 0);
    }
}
