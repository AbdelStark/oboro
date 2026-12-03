//! Physical and padded vocabulary geometry shared by the model IR and lookup reductions.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Vocabulary {
    /// Llama 3.1 8B text vocabulary.
    Llama3_8B,
    /// Llama 4 Maverick text vocabulary.
    Maverick,
}

impl Vocabulary {
    /// Number of token IDs present in the model.
    pub const fn size(self) -> usize {
        match self {
            Self::Llama3_8B => 128_256,
            Self::Maverick => 202_048,
        }
    }

    /// Boolean domain size, with a zero extension past the physical vocabulary.
    pub const fn padded(self) -> usize {
        self.size().next_power_of_two()
    }

    pub const fn bits(self) -> usize {
        self.padded().ilog2() as usize
    }

    /// Cells in the three one-hot selector rows for a single token.
    pub const fn shout_cells_per_token(self) -> usize {
        64 + 64 + self.padded() / (64 * 64)
    }

    /// Last token count at which the modeled Shout table is no larger than MSB LogUp*.
    pub const fn shout_max_tokens(self) -> usize {
        self.padded() * 12 / (self.shout_cells_per_token() - 5)
    }
}
