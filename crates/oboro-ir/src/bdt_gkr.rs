//! Public scalar range lookup arithmetic, partition accounting and Q51 factors.
//! Input rows and counts are clear. A confidential GKR proof needs a separately
//! specified reduction to authenticated masked source openings.
mod columns;
mod epoch;
mod layer;
mod selector;
mod tree;

pub use columns::*;
pub use epoch::*;
pub use layer::*;
pub use selector::*;
pub use tree::*;

pub const BDT_GKR_K_SKIP: u8 = 3;
pub const BDT_GKR_MAX_PART_SIZE: usize = 1 << 30;
