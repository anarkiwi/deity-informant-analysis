use deity_informant_analysis::bitmap::Bits;
use deity_informant_analysis::known::{mask, op, Kb};
use deity_informant_ir::Opcode::*;

#[test]
fn sparse_sets_and_modular_offsets() {
    let mut bytes = [0; 32];
    bytes[0] = 5;
    bytes[7] = 128;
    bytes[8] = 1;
    bytes[31] = 128;
    let sparse = Bits::from_bitmap(&bytes);
    assert_eq!(sparse, Bits::from_words([5 | 1 << 63, 1, 0, 1 << 63]));
    assert!(sparse.values().eq([0, 2, 63, 64, 255]));
    assert_eq!(sparse.hull(), Some(0..=255));
    assert_eq!(sparse.len(), 5);
    for k in 0..=255u8 {
        let expected = sparse
            .values()
            .map(|v| (v + u32::from(k)) % 256)
            .collect::<Bits>();
        assert_eq!(sparse.shifted(k), expected);
    }
    let offset = sparse.shifted(1);
    assert!(offset.values().eq([0, 1, 3, 64, 65]));
    assert!(sparse.and(offset).values().eq([0, 64]));
    assert_eq!(sparse.or(offset).len(), 8);
    assert!(!sparse.subset(offset));
    assert!(sparse.subset(sparse.or(offset)));
    let evens = Bits::ALL.filter(|v| v % 2 == 0);
    assert_eq!(evens.len(), 128);
    assert_eq!(evens.or(evens.shifted(1)), Bits::ALL);
    assert!(evens.and(evens.shifted(1)).is_empty());
    let mut wrapped = Bits::default();
    wrapped.add(257);
    wrapped.add(1);
    assert!(wrapped.values().eq([1]));
}

#[test]
fn every_byte_interval_agrees_with_enumeration() {
    for start in 0..=255 {
        let mut set = Bits::default();
        let mut bits = Kb::exact(start);
        for end in start..=255 {
            set.add(end);
            bits = bits.join(Kb::exact(end));
            assert_eq!(Bits::range(start..=end), set);
            assert_eq!(set.hull(), Some(start..=end));
            assert_eq!(Kb::of(start..=end), Some(bits));
        }
    }
    let mut empty = 1..=1;
    empty.next();
    assert_eq!(Kb::of(empty.clone()), None);
    assert_eq!(Bits::range(empty).hull(), None);
    assert_eq!(Bits::range(255..=u32::MAX), Bits::range(255..=255));
    assert!(Bits::range(256..=300).is_empty());
    assert_eq!(Kb::of(0..=u32::MAX), Some(Kb::any(4)));
}

#[test]
fn nibble_transfers_cover_all_concrete_results() {
    let all: Vec<_> = (0..16)
        .flat_map(|v| {
            (0..16)
                .filter(move |u| v & u == 0)
                .map(move |u| Kb { v, u })
        })
        .collect();
    for &a in &all {
        for &b in &all {
            let shared = a.meet(b);
            for x in 0..16 {
                assert_eq!(shared.is_some_and(|k| k.has(x)), a.has(x) && b.has(x));
            }
            let [and, or, xor, add, sub] =
                [IntAnd, IntOr, IntXor, IntAdd, IntSub].map(|code| op(code, a, b, 1));
            for x in a.values(0..=15) {
                assert!(a.join(b).has(x));
                for y in b.values(0..=15) {
                    assert!(and.has(x & y));
                    assert!(or.has(x | y));
                    assert!(xor.has(x ^ y));
                    assert!(add.has(x + y));
                    assert!(sub.has(x.wrapping_sub(y) & 255));
                }
            }
        }
    }
}

#[test]
fn widths_shifts_and_carries() {
    let k = Kb::exact;
    assert_eq!(mask(0), 0);
    assert_eq!(mask(2), 65535);
    assert_eq!(op(Copy, k(257), k(0), 1), k(1));
    assert_eq!(op(IntZext, Kb::any(1), k(0), 2), Kb::any(1));
    let even = op(IntLeft, Kb::any(1), k(1), 1);
    assert_eq!(even, Kb { v: 0, u: 254 });
    let pair = k(0).join(k(2));
    assert_eq!(op(IntRight, pair, k(1), 1), k(0).join(k(1)));
    assert_eq!(op(IntAdd, pair, k(4), 1), k(4).join(k(6)));
    assert_eq!(op(IntSub, pair, k(2), 1), even);
    assert_eq!(op(IntXor, pair, k(2), 1), pair);
    assert_eq!(op(IntAnd, even, k(3), 1), pair);
    assert_eq!(op(IntOr, even, k(1), 1), Kb { v: 1, u: 254 });
    assert_eq!(op(IntAdd, k(u32::MAX), k(1), 4), k(0));
    assert_eq!(op(IntSub, k(0), k(1), 4), k(u32::MAX));
    assert_eq!(op(IntLeft, k(1), k(32), 4), Kb::any(4));
    assert_eq!(op(IntRight, k(1), pair, 2), Kb::any(2));
    assert_eq!(op(IntEqual, even, pair, 1), Kb::any(1));
    assert_eq!(op(IntMult, even, pair, 2), Kb::any(2));
}
