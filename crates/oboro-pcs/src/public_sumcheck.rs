//! Boolean multilinear table operations shared by the public-data reductions.

use crate::wire::build_eq_table;
use oboro_core::Ext12M31;

/// Evaluate eq(point,index) using two small tables for the low and high bits.
pub(crate) struct SplitEquality {
    low: Vec<Ext12M31>,
    high: Vec<Ext12M31>,
}

impl SplitEquality {
    pub(crate) fn new(point: &[Ext12M31]) -> Self {
        let (low, high) = point.split_at(point.len() / 2);
        Self {
            low: build_eq_table(low),
            high: build_eq_table(high),
        }
    }

    pub(crate) fn at(&self, index: usize) -> Ext12M31 {
        self.low[index % self.low.len()] * self.high[index / self.low.len()]
    }
}

pub(crate) fn product_round(left: &[Ext12M31], right: &[Ext12M31]) -> [Ext12M31; 3] {
    let mut values = [Ext12M31::ZERO; 3];
    for (a, b) in left.chunks_exact(2).zip(right.chunks_exact(2)) {
        // A public token histogram can have only a few occupied bins.
        if a[0] == Ext12M31::ZERO && a[1] == Ext12M31::ZERO {
            continue;
        }
        values[0] += a[0] * b[0];
        values[1] += a[1] * b[1];
        values[2] += (a[1] + a[1] - a[0]) * (b[1] + b[1] - b[0]);
    }
    values
}

pub(crate) fn fix_low_bit(table: &mut Vec<Ext12M31>, point: Ext12M31) {
    let half = table.len() / 2;
    for i in 0..half {
        let a = table[2 * i];
        let b = table[2 * i + 1];
        table[i] = if a == b { a } else { a + point * (b - a) };
    }
    table.truncate(half);
}
