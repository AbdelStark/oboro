//! Formatting and drop-time erasure of owned secret values.

use core::{any::type_name, fmt};

pub use oboro_zeroize::ZeroizeOnDrop;

/// Formats as `<redacted:TypeName>` and calls the inner value's
/// [`ZeroizeOnDrop::zeroize_in_place`] before that value is dropped.
/// The type tag comes from [`core::any::type_name`] and carries no instance data.
///
/// Use the explicit accessors for arithmetic and buffer filling. Callers that
/// copy or replace a secret take responsibility for erasing that copy.
///
/// ```
/// use oboro_core::redact::Redacted;
/// let mut salt = Redacted::new([0u8; 64]);
/// salt.expose_secret_mut()[0] = 9;
/// assert_eq!(salt.expose_secret()[0], 9);
/// assert_eq!(format!("{salt:?}"), "<redacted:[u8; 64]>");
/// ```
///
/// ```compile_fail
/// use oboro_core::redact::Redacted;
/// let secret = Redacted::new([0u8; 64]);
/// let copy = secret.clone();
/// ```
#[repr(transparent)]
pub struct Redacted<T: ZeroizeOnDrop>(T);

impl<T: ZeroizeOnDrop> Redacted<T> {
    /// Take ownership of a secret and its erasure obligation.
    pub const fn new(inner: T) -> Self {
        Self(inner)
    }

    /// Borrow the underlying value for a computation that requires the secret.
    pub fn expose_secret(&self) -> &T {
        &self.0
    }

    /// Borrow the underlying storage for direct filling or in-place updates.
    pub fn expose_secret_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: ZeroizeOnDrop> fmt::Display for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<redacted:{}>", type_name::<T>())
    }
}

impl<T: ZeroizeOnDrop> fmt::Debug for Redacted<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl<T: ZeroizeOnDrop> Drop for Redacted<T> {
    fn drop(&mut self) {
        self.0.zeroize_in_place();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    // The inner type has no formatting traits. Its destructor observes the
    // addressed storage after Redacted's hook runs and before deallocation.
    struct Canary<'a> {
        bytes: [u8; 8],
        erased_before_drop: &'a Cell<bool>,
    }

    impl ZeroizeOnDrop for Canary<'_> {
        fn zeroize_in_place(&mut self) {
            self.bytes.zeroize_in_place();
        }
    }

    impl Drop for Canary<'_> {
        fn drop(&mut self) {
            self.erased_before_drop.set(self.bytes == [0; 8]);
        }
    }

    #[test]
    fn formats_only_the_type_and_erases_before_the_payload_destructor() {
        let observed = Cell::new(false);
        {
            let mut secret = Redacted::new(Canary {
                bytes: *b"canary42",
                erased_before_drop: &observed,
            });
            let expected = format!("<redacted:{}>", type_name::<Canary<'_>>());
            assert_eq!(format!("{secret:?}"), expected);
            assert_eq!(format!("{secret:#?}"), expected);
            assert_eq!(format!("{secret}"), expected);
            assert_eq!(secret.expose_secret().bytes, *b"canary42");
            secret.expose_secret_mut().bytes = *b"canary99";
            assert_eq!(format!("{secret:#}"), expected);
            assert!(!observed.get());
        }
        assert!(observed.get());
    }

    #[test]
    fn owned_weight_activation_and_salt_buffers_erase_in_place() {
        fn check<T: ZeroizeOnDrop + Eq>(value: T, erased: T) {
            let mut secret = Redacted::new(value);
            assert!(secret.expose_secret() != &erased);
            assert_eq!(
                format!("{secret:?}"),
                format!("<redacted:{}>", type_name::<T>())
            );
            secret.expose_secret_mut().zeroize_in_place();
            assert!(secret.expose_secret() == &erased);
        }

        check(vec![-128i8, -1, 127], vec![0; 3]);
        check(vec![i16::MIN, 42, i16::MAX], vec![0; 3]);
        check(vec![[0xabu8; 64]; 5], vec![[0; 64]; 5]);
        check(
            vec![vec![crate::M31::ONE; 4]; 2],
            vec![vec![crate::M31::ZERO; 4]; 2],
        );
    }
}
