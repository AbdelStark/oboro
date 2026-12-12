//! In-place erasure of initialized secret storage with volatile writes.
//!
//! Protocol owners call [`ZeroizeOnDrop::zeroize_in_place`] in their destructors.
//! The trait also supports explicitly erasing a buffer before reusing or shortening
//! it. Erasure covers the initialized elements in the supplied storage. Copies
//! held elsewhere have their own lifetimes and require separate handling.
//!
//! For a batch of Merkle salts, the array and vector implementations clear every
//! byte while retaining the allocation.
//!
//! ```
//! use oboro_zeroize::ZeroizeOnDrop;
//!
//! let mut salts = vec![[0x5a_u8; 64], [0xa5; 64]];
//! salts.zeroize_in_place();
//! assert_eq!(salts, [[0; 64]; 2]);
//! ```
#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{compiler_fence, Ordering};

/// Overwrites each initialized element in its original storage with the supplied
/// public clearing value. Callers with copied data must erase each copy separately.
pub fn zeroize_with<T: Copy>(buf: &mut [T], zero: T) {
    for slot in buf {
        // SAFETY: the exclusive slice supplies aligned, writable slots. The
        // replacement is a valid T and Copy excludes destructors.
        unsafe { core::ptr::write_volatile(slot, zero) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Erases a byte slice with volatile stores.
pub fn zeroize_bytes(buf: &mut [u8]) {
    zeroize_with(buf, 0);
}

/// Erases a slice of 32-bit words with volatile stores.
pub fn zeroize_u32s(buf: &mut [u32]) {
    zeroize_with(buf, 0);
}

/// An in-place erase operation for owners to invoke from `Drop`.
pub trait ZeroizeOnDrop {
    fn zeroize_in_place(&mut self);

    /// Erase the initialized elements of a slice. Contiguous scalar types
    /// can use a single volatile loop and fence for the entire buffer.
    fn zeroize_slice(values: &mut [Self])
    where
        Self: Sized,
    {
        for value in values {
            value.zeroize_in_place();
        }
    }
}

macro_rules! erase_integer {
    ($($integer:ty),+) => {$(
        impl ZeroizeOnDrop for $integer {
            fn zeroize_in_place(&mut self) {
                zeroize_with(core::slice::from_mut(self), 0);
            }

            fn zeroize_slice(values: &mut [Self]) {
                zeroize_with(values, 0);
            }
        }
    )+};
}

erase_integer!(u8, i8, i16, i32, u32, i64, u64);

impl<T: ZeroizeOnDrop, const N: usize> ZeroizeOnDrop for [T; N] {
    fn zeroize_in_place(&mut self) {
        T::zeroize_slice(self);
    }

    fn zeroize_slice(values: &mut [Self]) {
        T::zeroize_slice(values.as_flattened_mut());
    }
}

/// Erases the current elements in their original allocation. A caller growing
/// a secret vector should reserve its final capacity before filling it and
/// erase elements before removing them.
impl<T: ZeroizeOnDrop> ZeroizeOnDrop for Vec<T> {
    fn zeroize_in_place(&mut self) {
        T::zeroize_slice(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overwrites_only_the_selected_elements() {
        let mut bytes = [0xA5; 6];
        zeroize_bytes(&mut bytes[1..5]);
        assert_eq!(bytes, [0xA5, 0, 0, 0, 0, 0xA5]);

        let mut words = [u32::MAX; 4];
        zeroize_u32s(&mut words);
        assert_eq!(words, [0; 4]);
        zeroize_bytes(&mut []);
        bytes.zeroize_in_place();
        assert_eq!(bytes, [0; 6]);
    }
}
