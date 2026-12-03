//! Oboro's unsafe trust boundary for erasing owned secret storage. Protocol crates
//! call these safe functions from their destructors before releasing allocations.
#![no_std]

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
}

impl<const N: usize> ZeroizeOnDrop for [u8; N] {
    fn zeroize_in_place(&mut self) {
        zeroize_bytes(self);
    }
}

impl<const N: usize> ZeroizeOnDrop for [u32; N] {
    fn zeroize_in_place(&mut self) {
        zeroize_u32s(self);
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
