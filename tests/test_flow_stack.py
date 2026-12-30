"""Where returns go by their routines' frames (``deity_informant_analysis.flow.stack``), on small
programs."""

import pytest
from asm import listing

from deity_informant_analysis.flow.graph import Graph
from deity_informant_analysis.flow.stack import stacked


def found(src, entries=("play",), lands=None, spares=()):
    """``(lands, rets, astray)`` of a program's graph by its labels."""
    mem, starts, at = listing(src + "\nend:")
    graph = Graph.of_code(mem, starts, [at[e] for e in entries])
    graph.lands = {at[pc]: [at[q] for q in to] for pc, to in (lands or {}).items()}
    got = graph.returns([at[s] for s in spares])
    name = {pc: n for n, pc in at.items()}
    return (
        {name[pc]: [(name[q], d) for q, d in to] for pc, to in got.lands.items()},
        {name[pc]: {name[f] for f in fs} for pc, fs in got.rets.items()},
        {name[f] for f in got.astray},
    )


SKIP = """play: JSR f
back: STA $1300
out: RTS
f: PHA
JSR g
on: PLA
here: RTS
g: {g}
gone: RTS"""


def test_a_balanced_return_goes_past_every_call():
    src = "play: JSR f\none: PHA\nJSR f\ntwo: PLA\nout: RTS\nf: PHA\nPLA\nleave: RTS"
    lands, rets, astray = found(src)
    assert lands["leave"] == [("one", 0), ("two", 1)] and not lands["out"]
    assert rets == {"leave": {"f"}} and not astray


def test_pulling_a_return_address_returns_past_the_caller_s_call():
    lands, _, astray = found(SKIP.format(g="PLA\nPLA\nPLA"))
    assert lands["gone"] == [("back", 0)]
    assert {"f", "g"} <= astray


@pytest.mark.parametrize("g", ["PLA", "TXS", "PLA\nPHA", "STA $0100,Y", "STA ($FB),Y", "STA $01FD"])
def test_a_return_address_not_known_may_go_anywhere(g):
    lands, _, astray = found(SKIP.format(g=g))
    assert not lands and {"f", "g"} <= astray


def test_known_landings_of_a_pushed_address_stay_in_the_frame():
    src = "play: JSR f\nback: RTS\nf: LDA #$10\nPHA\nPHA\ngo: RTS\none: LDX #1\nleave: RTS"
    lands, rets, astray = found(src, lands={"go": ["one"]})
    assert lands["go"] == [("one", 0)] and lands["leave"] == [("back", 0)]
    assert rets["leave"] == {"f"} and "f" in astray
    assert not found(src)[0]


def test_known_landings_of_a_return_no_frame_gives_are_of_no_frame():
    src = "play: JSR f\nback: RTS\nf: TXS\ngo: RTS\none: RTS"
    lands, _, _ = found(src, lands={"go": ["back"]})
    assert "go" not in lands and "back" not in lands


def test_a_store_that_spares_the_stack_leaves_the_frame_known():
    src = "play: JSR f\nback: RTS\nf: STA ($FB),Y\nleave: RTS"
    assert not found(src)[0]
    with_name = src.replace("f: STA", "f: NOP\nstore: STA")
    assert found(with_name, spares=["store"])[0]["leave"] == [("back", 0)]


def test_a_handler_s_return_leaves_and_a_routine_s_rti_does_not_go_past_its_call():
    lands, _, astray = found("play: RTS\nirq: PHA\nPLA\nleave: RTI", entries=("play", "irq"))
    assert not lands["leave"] and not astray
    assert "f" in found("play: JSR f\nback: RTS\nf: RTI")[2]


@pytest.mark.parametrize(
    "mode, opd, want",
    [
        ("zpx", 0xFF, False),
        ("abs", 0x00FF, False),
        ("abs", 0x0100, True),
        ("abs", 0x01FF, True),
        ("abs", 0x0200, False),
        ("absx", 0x0000, False),
        ("absx", 0x0001, True),
        ("absy", 0x01FF, True),
        ("absy", 0x0200, False),
        ("absx", 0xFF80, False),
        ("indy", 0x20, True),
        ("abs", None, True),
    ],
)
def test_a_store_that_may_write_the_stack_page(mode, opd, want):
    assert stacked(mode, opd) == want
