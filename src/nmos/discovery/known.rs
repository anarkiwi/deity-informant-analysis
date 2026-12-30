//! Known bits: per value, the bits that hold the same on every path (a tristate number). The
//! interval analysis keeps them for `A`, `X` and `Y`, so a value set such as `{0, 2}` (an index
//! doubled by `ASL`, or the hull of the constants 0 and 2) is not widened to `[0, 2]`.

use crate::nmos::discovery::analysis::{slot_iv, Env, Iv};

use di_pcode::{Op, Opc, Slot, Space, Vn, UNIQUE_SIZE};

use crate::known::op;
pub use crate::known::Kb;

impl From<Iv> for Kb {
    fn from(iv: Iv) -> Self {
        Self::of(iv.lo..=iv.hi).expect("ordered interval")
    }
}

impl Kb {
    /// A refined interval supersedes stale bits when their intersection is empty.
    pub(super) fn constrained(self, other: Self) -> Self {
        self.meet(other).unwrap_or(other)
    }
}

/// Known bits of the data registers `A`, `X`, `Y` after `ops` (operand bytes `b`, `None` for
/// cells) from registers `env` and the data registers' bits `kb`: `Some` for those written.
pub fn eval(ops: &[Op], b: [Option<u8>; 2], env: &Env, kb: &[Kb; 3]) -> [Option<Kb>; 3] {
    let mut reg: [Kb; 16] = std::array::from_fn(|r| {
        let k = Kb::from(env[r]);
        kb.get(r).map_or(k, |x| x.constrained(k))
    });
    let mut uniq = [Kb::any(4); UNIQUE_SIZE];
    let mut out = [None; 3];
    for o in ops {
        let get = |v: Vn, reg: &[Kb; 16], uniq: &[Kb; UNIQUE_SIZE]| match v.space() {
            Space::Const if v.slot() == Slot::Fixed => Kb::exact(v.off()),
            Space::Const => Kb::from(slot_iv(v.slot(), b, v.size())),
            Space::Reg => reg[v.off() as usize],
            Space::Unique => uniq[v.off() as usize],
            Space::Ram => Kb::any(v.size()),
        };
        let r = match o.opc {
            Opc::Load => Kb::any(o.out.size()),
            Opc::Store => continue,
            opc => op(
                opc,
                get(o.ins[0], &reg, &uniq),
                if o.ins[1].is_none() {
                    Kb::any(1)
                } else {
                    get(o.ins[1], &reg, &uniq)
                },
                o.out.size(),
            ),
        };
        match o.out.space() {
            Space::Reg if !o.out.is_none() => {
                let i = o.out.off() as usize;
                reg[i] = r;
                if i < 3 {
                    out[i] = Some(r);
                }
            }
            Space::Unique if !o.out.is_none() => uniq[o.out.off() as usize] = r,
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nmos::discovery::analysis::TOP_ENV;
    use di_pcode::{reg, Template};

    #[test]
    fn refined_interval_supersedes_inconsistent_register_bits() {
        let stale = Kb::exact(1);
        let refined = Kb::from(Iv { lo: 4, hi: 7 });
        assert_eq!(stale.constrained(refined), refined);
        assert_eq!(Kb::exact(6).constrained(refined), Kb::exact(6));
    }

    fn run(code: &[u8], env: Env, kb: [Kb; 3]) -> [Option<Kb>; 3] {
        let t = Template::of(code[0]);
        let b = [code.get(1).copied(), code.get(2).copied()];
        eval(t.ops(), b, &env, &kb)
    }

    #[test]
    fn asl_clears_bit_0_and_rol_of_zero_is_the_carry() {
        let mut env = TOP_ENV;
        let kb = [Kb::any(1); 3];
        let a = run(&[0x0a], env, kb)[reg::A].unwrap();
        assert_eq!((a.v, a.u), (0, 0xfe));
        env[reg::A] = Iv::exact(0);
        let a = run(&[0x2a], env, kb)[reg::A].unwrap();
        assert_eq!((a.v, a.u), (0, 1));
        env[reg::A] = Iv { lo: 0, hi: 1 };
        let a = run(&[0x0a], env, [a, kb[1], kb[2]])[reg::A].unwrap();
        assert_eq!((a.v, a.u), (0, 2));
        assert_eq!(a.values(0..=2).collect::<Vec<_>>(), [0, 2]);
    }

    #[test]
    fn joins_keep_shared_bits_and_arithmetic_carries_unknowns() {
        let j = Kb::exact(0).join(Kb::exact(2));
        assert_eq!(j.values(0..=255).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(Kb::from(Iv { lo: 0x10, hi: 0x13 }), Kb { v: 0x10, u: 3 });
        let s = op(Opc::IntAdd, Kb { v: 0, u: 2 }, Kb::exact(4), 1);
        assert_eq!(s.values(0..=255).collect::<Vec<_>>(), [4, 6]);
        let d = op(Opc::IntSub, Kb { v: 4, u: 2 }, Kb::exact(4), 1);
        assert_eq!(d.values(0..=255).collect::<Vec<_>>(), [0, 2]);
        let x = op(Opc::IntXor, Kb { v: 1, u: 2 }, Kb::exact(3), 1);
        assert_eq!(x.values(0..=255).collect::<Vec<_>>(), [0, 2]);
        let o = op(Opc::IntOr, Kb { v: 0, u: 3 }, Kb::exact(0x80), 1);
        assert_eq!(
            o.values(0..=255).collect::<Vec<_>>(),
            [0x80, 0x81, 0x82, 0x83]
        );
        let r = op(Opc::IntRight, Kb { v: 4, u: 2 }, Kb::exact(1), 1);
        assert_eq!(r.values(0..=255).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(Kb::exact(5).constrained(Kb { v: 0, u: 0xff }), Kb::exact(5));
    }
}
