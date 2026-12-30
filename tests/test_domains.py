"""Architecture-neutral bitmaps, strided integer sets and lattice laws."""

import itertools

import numpy as np
import pytest

from deity_informant_analysis import masks, strided
from deity_informant_analysis.lattice import (
    BYTES,
    NOTHING,
    Bits,
    ByteSet,
    Flat,
    Interval,
    Map,
    MustSet,
    Product,
    Stack,
    Tags,
    Why,
)
from deity_informant_analysis.strided import Strided


def test_mask_coordinates():
    out = masks.mask([(0, 3), (8, 10)], at=[4, 5, 16], size=17)
    assert masks.runs(out) == [(0, 3), (4, 2), (8, 2), (16, 1)]
    assert masks.hull(out) == (0, 17)
    assert masks.hull(masks.mask(size=0)) == (0, 0)
    assert masks.runs(masks.mask(size=0)) == []
    assert masks.within(2, [(0, 3)]) and not masks.within(3, [(0, 3)])
    assert masks.mask([(3, 4)], closed=True, at=np.array([6]), out=out) is out
    assert masks.runs(out) == [(0, 7), (8, 2), (16, 1)]
    assert masks.runs(masks.mask([(1, 2)], closed=True, size=3)) == [(1, 2)]


def test_mask_dimension_errors():
    with pytest.raises(ValueError):
        masks.mask()
    with pytest.raises(ValueError):
        masks.mask(size=2, out=np.zeros(3, bool))
    with pytest.raises(ValueError):
        masks.mask([(4, 7)], size=6)
    with pytest.raises(ValueError):
        masks.mask(at=[-1], size=6)


def test_strided_members_and_holes():
    interval = Strided.of([12, 8, 4, 4])
    assert (interval.lo, interval.hi, interval.stride, interval.points, interval.count) == (
        4,
        12,
        4,
        3,
        3,
    )
    assert 6 not in interval and 8 in interval and 16 not in interval
    one = Strided.of([20])
    assert one.stride == 0 and one.points == 1 and 20 in one
    joined = interval.join(one)
    assert joined.values() == [4, 8, 12, 20] and 16 not in joined
    assert Strided.from_list(joined.to_list()) == joined
    with pytest.raises(ValueError):
        Strided.of([])


def test_membership_limit():
    last = strided.CAP - 1
    exact = Strided.of([0, 1, last])
    assert np.int64(last) in exact
    assert exact.count == 3 and last - 1 not in exact
    wide = exact.join(Strided.of([last + 1]))
    assert wide.bits is wide.count is wide.values() is None
    assert last - 1 in wide and wide.join(exact).bits is None
    assert Strided.from_list(wide.to_list()) == wide


def test_wide_keys_and_strides():
    k = 1 << 32
    state = strided.fold({}, [1, k + 1, 1, 1, 1], [k + 9, 5, k + 3, k + 6, k + 6])
    assert state[1].values() == [k + 3, k + 6, k + 9] and state[1].stride == 3
    assert state[k + 1].values() == [5]
    assert strided.fold(state, [1], [k]) is state
    assert state[1].values() == [k, k + 3, k + 6, k + 9]
    assert strided.fold(state, [], []) is state
    assert Strided.of([-(1 << 63), (1 << 63) - 1]).stride == (1 << 64) - 1
    with pytest.raises(ValueError):
        strided.fold({}, [1, 2], [0])
    with pytest.raises(ValueError):
        strided.fold({}, [1], [-1])


def test_closed_meet():
    assert strided.meet((2, 4), (4, 7)) == (4, 4)
    assert strided.meet((2, 4), (5, 7)) is None
    signed = Interval(-42, 42)
    assert signed.widen((-7, 8), (-8, 6)) == (-42, 8)


SAMPLES = {
    "bits": (Bits(), [0, -1, 1, 6, 12, 0b1011]),
    "bytes": (BYTES, [0, ByteSet.top, 0x81, 0x101, 1 << 255]),
    "interval": (Interval(), [None, (0, 255), (3, 9), (5, 20), (40, 40)]),
    "must": (MustSet(), [None, frozenset(), frozenset({1}), frozenset({1, 2}), frozenset({2, 3})]),
    "tags": (Tags(), [{}, {"a": 1}, {"b": 2}, {"a": 3, "c": 4}]),
    "flat": (Flat(), [NOTHING, None, 1, 2, (1, 2)]),
    "why": (Why(BYTES), [(0, frozenset()), (3, frozenset({"x"})), (12, frozenset({"y"}))]),
    "map": (
        Map(Why(BYTES)),
        [{}, {1: (3, frozenset({"x"}))}, {1: (5, frozenset()), 2: (1, frozenset())}],
    ),
    "closed": (Map(Bits(), "bottom"), [{}, {1: 3}, {1: 4, 2: 1}]),
    "stack": (Stack(Bits(), 3), [NOTHING, None, (), (1,), (2,), (1, 4)]),
    "product": (Product(Bits(), MustSet()), [(0, None), (1, frozenset({1})), (2, frozenset())]),
}


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_each_lattice_joins_as_a_semilattice(name):
    """Join is idempotent, commutative and associative up to the order, an upper bound
    of both sides, bottom its unit; meet is a lower bound; widen bounds the join."""
    lat, xs = SAMPLES[name]
    for x in xs:
        assert lat.join(lat.bottom, x) == x
        assert lat.join(x, lat.top) == lat.top
        assert lat.leq(lat.bottom, x) and lat.leq(x, lat.top)
    for a, b, c in itertools.product(xs, repeat=3):
        ab = lat.join(a, b)
        assert lat.leq(a, ab) and lat.leq(b, ab)
        assert lat.leq(ab, lat.join(b, a)) and lat.leq(lat.join(b, a), ab)
        assert lat.leq(lat.join(ab, c), lat.join(a, lat.join(b, c)))
        assert lat.leq(lat.join(a, lat.join(b, c)), lat.join(ab, c))
        assert lat.leq(lat.join(a, a), a)
        m = lat.meet(a, b)
        assert lat.leq(m, a) and lat.leq(m, b)
        w = lat.widen(a, b)
        assert lat.leq(ab, w)


def test_a_byteset_maps_its_bytes():
    """``image``, ``pairs``, ``roll``, ``below``, ``stride`` and ``high`` agree with the
    bytes they are of."""
    s = ByteSet.of(np.isin(np.arange(256), [1, 7, 13, 250]))
    assert ByteSet.values(s) == (1, 7, 13, 250) and ByteSet.high(s) == 250
    assert ByteSet.values(ByteSet.image(s, np.arange(256) * 2)) == (2, 14, 26, 244)
    assert ByteSet.values(ByteSet.roll(s, 10)) == (4, 11, 17, 23)
    assert ByteSet.values(ByteSet.roll(s, -2)) == (5, 11, 248, 255)
    got = ByteSet.pairs(ByteSet.one(3), ByteSet.one(5) | ByteSet.one(6), np.bitwise_or)
    assert ByteSet.values(got) == (7,)
    assert ByteSet.values(ByteSet.below(3)) == (0, 1, 2, 3) and ByteSet.high(0) == -1
    assert ByteSet.stride(ByteSet.of(np.arange(256) % 7 == 0)) == 7
    assert np.array_equal(ByteSet.mask(s), np.isin(np.arange(256), [1, 7, 13, 250]))
    assert Bits.members(0b10110) == [1, 2, 4]


def test_a_stack_pushes_and_pops_within_its_depth():
    """A push past the depth or onto an unknown stack is unknown; a pop of more than it
    holds is unknown."""
    st = Stack(Bits(), 2)
    assert st.push(st.push((), 1), 2) == (1, 2) and st.push((1, 2), 3) is None
    assert Stack.pop((1, 2), 2) == () and Stack.pop((1,), 2) is None
    assert st.join((1,), (2,)) == (3,) and st.join((1,), ()) is None


def test_bit_enumeration_and_wrapping():
    assert not Bits.members(0) and Bits.members(1 << 400) == [400]
    with pytest.raises(ValueError):
        Bits.members(Bits.top)
    assert Bits.members(np.int64(2)) == [1]
    assert ByteSet.one(np.uint8(255)) == 1 << 255
    assert ByteSet.below(-9) == 0 and ByteSet.below(999) == ByteSet.top
    assert ByteSet.roll(ByteSet.one(255), np.int8(1)) == ByteSet.one(0)
    assert ByteSet.stride(0) == ByteSet.stride(ByteSet.one(7)) == 1
    with pytest.raises(ValueError):
        ByteSet.of([True])
    assert repr(NOTHING) == "NOTHING"
    assert Stack(Flat(), 1).push(NOTHING, 1) is NOTHING
    assert Stack.pop(NOTHING) is NOTHING


@pytest.mark.parametrize("lat", (Map(Bits()), Map(Bits(), "bottom"), Tags()))
def test_map_extremes(lat):
    item = {"x": 7}
    assert lat.meet(lat.top, item) == item
    assert lat.meet(lat.bottom, item) == lat.bottom
    assert not lat.leq(lat.top, item)
    assert not lat.leq(item, lat.bottom)
