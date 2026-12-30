//! Exact sets of byte values.

use std::ops::RangeInclusive;

/// A set of byte values, bit `v` for `v`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Bits(pub(crate) [u64; 4]);

impl FromIterator<u32> for Bits {
    fn from_iter<I: IntoIterator<Item = u32>>(vs: I) -> Bits {
        let mut b = Bits::default();
        vs.into_iter().for_each(|v| b.add(v));
        b
    }
}

impl Bits {
    pub const ALL: Bits = Bits([!0; 4]);
    /// The set of a 32-byte bitmap: bit `v & 7` of byte `v >> 3` for `v`.
    pub fn from_bitmap(b: &[u8; 32]) -> Bits {
        Bits(std::array::from_fn(|i| {
            u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
        }))
    }
    pub fn from_words(w: [u64; 4]) -> Bits {
        Bits(w)
    }
    /// Insert the low byte of `v`.
    pub fn add(&mut self, v: u32) {
        self.0[(v >> 6) as usize & 3] |= 1 << (v & 63);
    }
    pub fn or(self, o: Bits) -> Bits {
        Bits(std::array::from_fn(|i| self.0[i] | o.0[i]))
    }
    pub fn and(self, o: Bits) -> Bits {
        Bits(std::array::from_fn(|i| self.0[i] & o.0[i]))
    }
    pub fn subset(self, o: Bits) -> bool {
        self.and(o) == self
    }
    pub fn values(self) -> impl Iterator<Item = u32> {
        (0..4u32).flat_map(move |i| {
            let mut w = self.0[i as usize];
            std::iter::from_fn(move || {
                let t = (w != 0).then(|| w.trailing_zeros())?;
                w &= w - 1;
                Some(i << 6 | t)
            })
        })
    }
    /// Intersection of the interval with the byte domain.
    pub fn range(iv: RangeInclusive<u32>) -> Bits {
        if iv.is_empty() {
            return Self::default();
        }
        let (start, end) = iv.into_inner();
        Bits(std::array::from_fn(|i| {
            let (lo, hi) = (start.max(i as u32 * 64), end.min(i as u32 * 64 + 63));
            match lo <= hi {
                true => (u64::MAX >> (63 - (hi - lo))) << (lo - i as u32 * 64),
                false => 0,
            }
        }))
    }
    /// The values `v + k` (mod 256).
    pub fn shifted(self, k: u8) -> Bits {
        let mut words = self.0;
        words.rotate_right(usize::from(k / 64));
        let shift = k % 64;
        if shift == 0 {
            return Bits(words);
        }
        Bits(std::array::from_fn(|i| {
            (words[i] << shift) | (words[(i + 3) % 4] >> (64 - shift))
        }))
    }
    pub fn len(self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
    pub fn is_empty(self) -> bool {
        self == Self::default()
    }
    pub fn hull(self) -> Option<RangeInclusive<u32>> {
        let lo = self.values().next()?;
        let i = (0..4).rev().find(|&i| self.0[i] != 0)?;
        let hi = i as u32 * 64 + 63 - self.0[i].leading_zeros();
        Some(lo..=hi)
    }
    pub fn filter(self, f: impl Fn(u32) -> bool) -> Bits {
        self.values().filter(|&v| f(v)).collect()
    }
}
