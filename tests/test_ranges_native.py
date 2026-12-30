"""What ``_native.ranges`` adds to the analysis :mod:`deity_informant_analysis.ranges` makes with
it:
solutions gone on from, verdicts found early, the stores' bytes and addresses, and the codes it
does not take."""

import pytest
import test_ranges

from deity_informant_analysis import _native, ranges
from deity_informant_analysis.flow.graph import Graph
from deity_informant_analysis.flow.memory import CodeOnly

NAMES = ("mask", "sum", "call", "unbounded")


def _held(name, bits=1):
    return test_ranges._held(name, bits)  # pylint: disable=protected-access


def _gone_on(code, rounds, changed):
    return code.program.solve(code, ranges.State, False, rounds, changed)


@pytest.mark.parametrize("name", NAMES)
def test_a_solution_gone_on_from_is_the_fresh_one(name):
    """The loads of a byte that grows are stepped again, and nothing where none does."""
    code, rounds = _held(name), _native.ranges.Rounds()
    (address,) = code.memory.data
    readers = [pc for pc, forms in code.forms.items() if any(op == address for _, _, op in forms)]
    assert readers
    for bits in (1, 3, 259):
        now = ranges.Code(code.graph, CodeOnly(code.memory.consts, (), {address: bits}))
        IN, exit_, _, rounds = _gone_on(now, rounds, readers)
        fresh = ranges.solved(now, False)
        assert (IN, exit_) == (fresh.IN, fresh.exit)
    IN, _, steps, _ = _gone_on(now, rounds, [])
    assert IN == fresh.IN and not steps


@pytest.mark.parametrize("name", NAMES)
def test_verdicts_are_the_fixpoint_s(name):
    """Each flag's value before each instruction is possible as the whole fixpoint has it."""
    code = _held(name, 1 << 5)
    states = ranges.analyse(code)
    asked = [(n, f, w) for n in (*code.graph.nodes, 0xFFFF) for f in range(4) for w in (0, 1)]
    want = [bool(states[n].flags[f] >> w & 1) if n in states else None for n, f, w in asked]
    assert code.program.possible(code, asked) == want and {True, None} <= set(want)
    alone = [code.program.possible(code, [a])[0] for a in asked]
    assert alone == want
    with pytest.raises(ValueError):
        code.program.possible(code, [(code.graph.nodes[0], 4, 0)])


def test_stores_give_their_bytes_and_addresses():
    src = f"""play: LDA $11
{"LSR\n" * 7}TAX
LDA $10
a: STA $12,X
b: STX $1234
c: INC $14
d: STA ($20),Y
e: PHA
PLA
RTS"""
    img, at = test_ranges.assemble(src)
    graph = ranges.of_lift(*test_ranges.lift_args(img, [at["play"]], [])).graph
    code = ranges.Code(graph, CodeOnly({}, preempted=(), spares={at["d"]}), False)
    _, stores = code.program.stores(code, _native.ranges.Rounds(), [])
    got = {pc: (value, where, exact) for pc, value, where, exact in stores}
    every = (1 << 256) - 1
    assert got[at["a"]] == (every, [0x12, 0x13], False)
    assert got[at["b"]] == (0b11, [0x1234], True)
    assert got[at["c"]] == (every, [0x14], True)
    assert got[at["d"]] == (every, None, False) and at["e"] not in got


def test_only_the_states_asked_are_given():
    """``only`` gives the whole solve's states of those nodes, no exits, in as many steps."""
    code = _held("call")
    whole = ranges.solved(code)
    assert whole.exit and len(whole.IN) > 2
    some = frozenset([*list(whole.IN)[1::2], 0xFFFF])
    got = ranges.solved(code, only=some)
    assert got.IN == {n: s for n, s in whole.IN.items() if n in some} != whole.IN
    assert not got.exit and got.steps == whole.steps


@pytest.mark.parametrize(
    "node, form",
    [
        (1 << 40, ("NOP", "impl", None)),
        (0x1000, ("NOP", "nonesuch", None)),
        (0x1000, ("LDA", "imm", 256)),
        (0x1000, None),
    ],
)
def test_a_code_that_is_no_program_is_refused(node, form):
    graph = Graph([node], {}, [node], {node: [form] if form else []})
    with pytest.raises((ValueError, OverflowError)):
        ranges.analyse(ranges.Code(graph, CodeOnly({})))
