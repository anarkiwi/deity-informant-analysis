//! Known bits for fixed-width integer values.

use deity_informant_ir::Opcode as Opc;
use std::ops::RangeInclusive;

/// Low bits of a `size`-byte value, up to the domain width.
pub const fn mask(size: u32) -> u32 {
    if size >= 4 {
        !0
    } else {
        (1u32 << (8 * size)) - 1
    }
}

/// Bits `u` unknown, the others equal to those of `v` (`v & u == 0`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Kb {
    pub v: u32,
    pub u: u32,
}

impl Kb {
    pub const fn exact(x: u32) -> Kb {
        Kb { v: x, u: 0 }
    }
    pub const fn any(size: u32) -> Kb {
        Kb {
            v: 0,
            u: mask(size),
        }
    }
    /// The bits shared by every value of `iv`: those above its highest differing bit.
    pub fn of(iv: RangeInclusive<u32>) -> Option<Kb> {
        if iv.is_empty() {
            return None;
        }
        let (lo, hi) = iv.into_inner();
        let d = lo ^ hi;
        let u = if d == 0 {
            0
        } else {
            u32::MAX >> d.leading_zeros()
        };
        Some(Kb { v: lo & !u, u })
    }
    /// Intersection, empty if a bit has conflicting known values.
    pub fn meet(self, o: Kb) -> Option<Kb> {
        if (self.v ^ o.v) & !(self.u | o.u) != 0 {
            return None;
        }
        let u = self.u & o.u;
        Some(Kb { v: self.v | o.v, u })
    }
    /// Least known-bit summary containing both operands.
    pub fn join(self, o: Kb) -> Kb {
        let u = self.u | o.u | (self.v ^ o.v);
        Kb { v: self.v & !u, u }
    }
    pub fn has(self, x: u32) -> bool {
        x & !self.u == self.v
    }
    /// The values of `iv` these bits allow.
    pub fn values(self, iv: RangeInclusive<u32>) -> impl Iterator<Item = u32> {
        iv.filter(move |&x| self.has(x))
    }
    fn masked(self, m: u32) -> Kb {
        Kb {
            v: self.v & m,
            u: self.u & m,
        }
    }
}

/// Known bits of `opc(a, b)` with an `out`-byte result.
pub fn op(opc: Opc, a: Kb, b: Kb, out: u32) -> Kb {
    let m = mask(out);
    let r = match opc {
        Opc::Copy | Opc::IntZext => a,
        Opc::IntAnd => {
            let v = a.v & b.v;
            Kb {
                v,
                u: (a.v | a.u) & (b.v | b.u) & !v,
            }
        }
        Opc::IntOr => {
            let v = a.v | b.v;
            Kb {
                v,
                u: (a.u | b.u) & !v,
            }
        }
        Opc::IntXor => {
            let u = a.u | b.u;
            Kb {
                v: (a.v ^ b.v) & !u,
                u,
            }
        }
        Opc::IntAdd => {
            let (sv, su) = (a.v.wrapping_add(b.v), a.u.wrapping_add(b.u));
            let mu = (sv.wrapping_add(su) ^ sv) | a.u | b.u;
            Kb { v: sv & !mu, u: mu }
        }
        Opc::IntSub => {
            let dv = a.v.wrapping_sub(b.v);
            let mu = (dv.wrapping_add(a.u) ^ dv.wrapping_sub(b.u)) | a.u | b.u;
            Kb { v: dv & !mu, u: mu }
        }
        Opc::IntLeft | Opc::IntRight if b.u == 0 && b.v < 32 => {
            if opc == Opc::IntLeft {
                Kb {
                    v: a.v << b.v,
                    u: a.u << b.v,
                }
            } else {
                Kb {
                    v: a.v >> b.v,
                    u: a.u >> b.v,
                }
            }
        }
        Opc::IntEqual | Opc::IntNotEqual | Opc::IntLess | Opc::IntLessEqual | Opc::IntCarry => {
            Kb::any(1)
        }
        _ => Kb::any(out),
    };
    r.masked(m)
}
