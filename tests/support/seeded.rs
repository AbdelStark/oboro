//! SHA-512 streams for reproducible public property tests. Every family/case
//! starts a separate stream, so rerunning an individual case needs no replay.

use oboro_core::Sha512;

pub struct Seeded {
    key: [u8; 64],
    counter: u64,
    block: [u8; 64],
    offset: usize,
}

impl Seeded {
    pub fn new(family: &str, case: usize) -> Self {
        let mut hash = Sha512::new();
        hash.update(b"OBORO/property-case/v1\0");
        hash.update(&(case as u64).to_le_bytes());
        hash.update(family.as_bytes());
        Self {
            key: hash.finalize(),
            counter: 0,
            block: [0; 64],
            offset: 64,
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.offset == self.block.len() {
            let mut hash = Sha512::new();
            hash.update(&self.key);
            hash.update(&self.counter.to_le_bytes());
            self.block = hash.finalize();
            self.counter = self.counter.checked_add(1).unwrap();
            self.offset = 0;
        }
        let bytes = self.block[self.offset..self.offset + 4].try_into().unwrap();
        self.offset += 4;
        u32::from_le_bytes(bytes)
    }

    /// Uniform in 0..upper. Both 32- and 64-bit hosts consume the same stream.
    pub fn index(&mut self, upper: usize) -> usize {
        assert!(upper > 0);
        let bound = upper as u64;
        let skip = bound.wrapping_neg() % bound; // 2^64 mod bound
        loop {
            let value = u64::from(self.next_u32()) | (u64::from(self.next_u32()) << 32);
            if value >= skip {
                return (value % bound) as usize;
            }
        }
    }
}

/// PRs use 256 cases, and OBORO_PROPERTY_CASES=4096 selects the nightly sweep.
/// Miri runs four representative streams in addition to the explicit boundaries.
pub fn cases() -> usize {
    if cfg!(miri) {
        return 4;
    }
    match std::env::var("OBORO_PROPERTY_CASES").as_deref() {
        Ok("256") | Err(std::env::VarError::NotPresent) => 256,
        Ok("4096") => 4096,
        _ => panic!("OBORO_PROPERTY_CASES must be 256 or 4096"),
    }
}
