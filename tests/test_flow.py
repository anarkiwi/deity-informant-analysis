"""Dataflow convergence, traversal and call summaries."""

from types import MappingProxyType

import pytest
from deity_informant_ir import Address, Site
from deity_informant_analysis.lattice import ByteSet, Product
from deity_informant_analysis import Graph, Summaries, solve
from deity_informant_analysis.graph import UnionFind, control_dependence
from deity_informant_analysis.lattice import Bits, Interval

#: A loop: 0 -> 1 -> 2 -> 1, 2 -> 3; node 4 unreachable.
LOOP = Graph(range(5), {0: [1], 1: [2], 2: [1, 3], 3: []}, [0], {n: () for n in range(5)})


def _gen(n, s):
    return [(None, s | 1 << n)]


@pytest.mark.parametrize("order", ["rpo", "fifo", "lifo"])
def test_a_forward_solve_reaches_the_least_fixpoint_in_any_order(order):
    """Each node sees the nodes on some path to it, in every order the solver takes."""
    res = solve(LOOP, Bits(), _gen, {0: 0}, order=order)
    assert {n: res.IN[n] for n in range(4)} == {0: 0, 1: 0b111, 2: 0b111, 3: 0b111}
    assert res.IN.get(4, 0) == 0
    assert sum(res.stats.values()) >= 4


def test_the_rpo_order_steps_each_node_of_a_loop_at_most_twice():
    """In reverse postorder the loop's nodes settle on their second visit."""
    assert LOOP.rpo == [0, 1, 2, 3, 4] and LOOP.heads == {1}
    res = solve(LOOP, Bits(), _gen, {0: 0})
    assert max(res.stats.values()) <= 2


def test_a_solve_stops_once_a_watched_state_satisfies_its_condition():
    """``stop`` ends the solve as soon as a state joined at a watched node satisfies the
    condition, its states a part of the fixpoint's; never satisfied, the fixpoint is whole."""
    seen = []

    def until(n, s):
        seen.append((n, s))
        return s & 1 << 1 != 0

    part = solve(LOOP, Bits(), _gen, {0: 0}, stop=([2], until))
    full = solve(LOOP, Bits(), _gen, {0: 0})
    assert seen == [(2, 0b011)] and 3 not in part.IN
    assert all(part.IN[n] & ~full.IN[n] == 0 for n in part.IN)
    never = solve(LOOP, Bits(), _gen, {0: 0}, stop=([3], lambda n, s: False), orphans=1 << 9)
    assert never.IN == solve(LOOP, Bits(), _gen, {0: 0}, orphans=1 << 9).IN
    halted = solve(LOOP, Bits(), _gen, {0: 0}, stop=([0], lambda n, s: True), orphans=1 << 9)
    assert halted.IN == {0: 0}


def test_a_backward_solve_runs_over_the_reversed_edges():
    """Backward, each node sees the nodes it leads to (liveness-like)."""
    res = solve(LOOP, Bits(), _gen, {3: 0}, "backward")
    assert res.IN[3] == 0 and res.IN[2] == res.IN[0] == 0b1110 and res.IN[1] == 0b1110
    assert 4 not in res.IN


def test_a_refined_edge_no_state_takes_leaves_its_target_unreached():
    """An edge the refinement makes infeasible carries nothing: its only target stays
    unreached though a predecessor is reached, so no orphan state starts it, while a node
    no reached node leads to starts from the orphan state."""

    def edge(n, _, q, out, __):
        return None if (n, q) == (2, 3) else out

    res = solve(LOOP, Bits(), _gen, {0: 0}, refine=edge, orphans=1 << 9)
    assert 3 not in res.IN and res.IN[4] == 1 << 9
    assert res.edge(1, 2) == 0b111 and res.edge(2, 3) is None


#: main: 0 calls f (10) returning to 1, 1 calls f again returning to 2; f: 10 -> 11 (return).
CALLS = Graph(
    [0, 1, 2, 10, 11],
    {0: [], 1: [], 2: [], 10: [11], 11: []},
    [0],
    {n: ("x",) for n in (0, 1, 2, 10, 11)},
    {0: ([10], 1), 1: ([10], 2)},
    {11: {10}},
)


def test_calls_return_their_callee_summary_and_requeue_only_on_a_change():
    """A call starts its callee and returns the callee's exit joined with what the caller
    keeps; the callee runs again only when a call brings it something new."""

    def transfer(n, s):
        return [("return" if n == 11 else None, s | 1 << n)]

    calls = Summaries(enter=lambda s: s, leave=lambda s, e, f: s | e | 1 << 20, unknown=None)
    res = solve(CALLS, Bits(), transfer, {0: 0}, calls=calls)
    assert res.exit[10] & (1 << 10 | 1 << 11) == 1 << 10 | 1 << 11
    assert res.IN[2] & 1 << 20 and res.IN[2] & 1 << 11 and not res.IN[2] & 1 << 1
    assert res.stats[10] <= 2


def test_a_call_of_no_modelled_callee_returns_the_unknown_state():
    """A call whose callee is no node returns what ``unknown`` gives."""
    g = Graph([0, 1], {0: [], 1: []}, [0], {0: (), 1: ()}, {0: ([99], 1)})
    calls = Summaries(enter=lambda s: s, leave=None, unknown=lambda s: s | 1 << 5)
    assert solve(g, Bits(), _gen, {0: 0}, calls=calls).IN[1] == 1 << 5


def test_widening_at_a_loop_head_stops_a_counting_loop():
    """A counter stepped round a loop reaches its limit at once under widening; without
    widening the exact fixpoint takes a step per value."""
    lat = Interval(0, 255)

    def step(n, s):
        return [(None, s if n != 2 else (min(s[0] + 1, 255), min(s[1] + 1, 255)))]

    exact = solve(LOOP, lat, step, {0: (0, 0)})
    wide = solve(LOOP, lat, step, {0: (0, 0)}, widen=True)
    assert exact.IN[3] == wide.IN[3] == (1, 255) and exact.IN[1] == wide.IN[1] == (0, 255)
    assert sum(wide.stats.values()) < sum(exact.stats.values())


def test_a_graph_has_straight_runs_and_reverses():
    """``block`` walks a straight run both ways, a cycle once round; ``reversed`` swaps the
    edges; a call node leads to its successors, callees and return node."""
    g = Graph(range(6), {0: [1], 1: [2], 2: [3, 4], 3: [], 4: [5], 5: [4]}, [0])
    assert g.block(1) == [0, 1, 2] and g.block(5) == [4, 5]
    assert g.blocks == {0: [0, 1, 2], 3: [3], 4: [4, 5]}
    assert g.reversed().succ[2] == {1} and g.reversed().succ[4] == {2, 5}
    assert CALLS.out(0) == [10, 1] and CALLS.pred[1] == [0]


def test_union_find_keeps_offsets():
    """A union places one region at an offset of another, refusing a contradiction."""
    uf = UnionFind()
    assert uf.union(1, 2, 3) and uf.union(2, 4, 1) and not uf.union(1, 4, 0)
    assert uf.find(4) == (1, 4) and uf.groups([1, 2, 4]) == {1: {1: 0, 2: 3, 4: 4}}


def test_incremental_bits_revisit_only_the_affected_loop():
    base = solve(LOOP, Bits(), _gen, {0: 0})
    more = solve(LOOP, Bits(), _gen, {2: 256}, previous=base)
    assert more.IN == solve(LOOP, Bits(), _gen, {0: 0, 2: 256}).IN
    assert set(more.stats) == {1, 2, 3}
    assert not base.IN[3] & 256
    assert not solve(LOOP, Bits(), _gen, {2: 256}, previous=more).stats


def test_incremental_summary_propagates_a_growing_transfer():
    def transfer(n, s):
        return [("return" if n == 11 else None, s | extra.get(n, 0))]

    calls = Summaries(enter=lambda s: s, leave=lambda s, e, f: s | e, unknown=None)
    extra = {10: 1}
    base = solve(CALLS, Bits(), transfer, {0: 0}, calls=calls)
    extra[10] |= 8
    more = solve(CALLS, Bits(), transfer, {}, calls=calls, previous=base, changed=[10])
    cold = solve(CALLS, Bits(), transfer, {0: 0}, calls=calls)
    assert more.IN == cold.IN and more.exit == cold.exit
    assert 0 not in more.stats and base.exit[10] == 1


def test_separate_io_and_register_spaces_on_contextual_branches():
    sites = [
        Site(Address("code", pc), "bank", variant)
        for pc, variant in [(0, 0), (1, 0), (1, 1), (2, 0)]
    ]
    entry, taken, other, end = sites
    graph = Graph(sites, {entry: [taken, other], taken: [end], other: [end]}, [entry])
    reg, port = Address("register", 5), Address("io", 5)
    slots = {reg: 0, port: 1}
    state = Product(ByteSet(), ByteSet())

    def transfer(n, s):
        if n == taken:
            return [(None, (ByteSet.roll(s[slots[reg]], 1), s[slots[port]]))]
        if n == other:
            return [(None, (s[slots[reg]], ByteSet.one(17)))]
        return [(None, s)]

    def refine(n, _, q, out, __):
        if n != entry:
            return out
        condition = ByteSet.one(255)
        return out[0] & (condition if q == taken else ~condition), out[1]

    initial = (ByteSet.one(255) | ByteSet.one(8), ByteSet.one(32))
    result = solve(graph, state, transfer, {entry: initial}, refine=refine)
    assert ByteSet.values(result.IN[end][slots[reg]]) == (0, 8)
    assert ByteSet.values(result.IN[end][slots[port]]) == (17, 32)
    assert graph.reversed().block(entry) == [entry]
    assert control_dependence([(n, q) for n in sites for q in graph.out(n)]) == {
        taken: {entry},
        other: {entry},
    }
    assert not control_dependence([(entry, entry)])


def test_reject_unsupported_solve_settings():
    for options in ({"direction": "up"}, {"order": "random"}):
        with pytest.raises(ValueError):
            solve(LOOP, Bits(), _gen, {0: 0}, **options)
    with pytest.raises(ValueError, match="Summaries"):
        solve(CALLS, Bits(), _gen, {0: 0})
    base = solve(LOOP, Bits(), _gen, {0: 0})
    with pytest.raises(ValueError, match="incremental"):
        solve(LOOP, Bits(), _gen, {}, previous=base, widen=True)


def test_long_offset_chain_and_reversed_blocks():
    uf = UnionFind()
    for n in range(2000):
        assert uf.union(n, n + 1, -3)
    assert uf.find(0) == (2000, 6000)
    assert uf.find(1) == (2000, 5997)
    assert Graph(range(3), {0: [1], 1: [2]}, [0]).reversed().block(2) == [2, 1, 0]


def test_isolated_cycle_forms_one_block():
    assert Graph([1, 2], {1: [2], 2: [1]}, [1]).blocks == {1: [1, 2]}


def test_distinct_callers_preserve_local_facts_and_join_multiple_exits():
    g = Graph(
        range(7),
        MappingProxyType({0: [1, 2]}),
        [0],
        calls={1: ([3, 4], 5), 2: ([3], 6)},
        rets={3: [3], 4: [4]},
    )

    def transfer(n, s):
        if n in (3, 4):
            return [("return", s | (1 << n))]
        return [(None, s)]

    def refine(n, _, q, out, __):
        return out | (1 << q)

    calls = Summaries(enter=lambda s: s & 1, leave=lambda s, e, f: s | e, unknown=None)
    result = solve(g, Bits(), transfer, {0: 1}, refine=refine, calls=calls)
    assert result.exit == {3: 9, 4: 17}
    assert result.IN[5] == 1 | 2 | 8 | 16
    assert result.IN[6] == 1 | 4 | 8
