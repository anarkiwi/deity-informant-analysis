"""Proofs that share a :class:`deity_informant_analysis.kept.Kept` answer as those given none, each
graph
and solution they ask for again made once."""

import pytest
import test_frontier
import test_ranges
from test_frontier import F

from deity_informant_6502 import isa
from deity_informant_analysis import kept as K
from deity_informant_analysis import ranges


@pytest.fixture(name="made")
def _made(monkeypatch):
    """The names of what is worked out, in order."""
    out = []

    def counted(owner, name):
        real = getattr(owner, name)

        def call(*args, **kw):
            out.append(name)
            return real(*args, **kw)

        monkeypatch.setattr(owner, name, call)

    counted(K, "callee_writes")
    counted(K, "_Solution")
    counted(K, "_solved")
    return out


def _calls():
    """``[(function, kwargs)]``: proofs of the masked program and of it with more held, fewer
    executed instructions and other sides asked."""
    (img,), lab, executed, edges, stored = test_frontier._facts(  # pylint: disable=protected-access
        test_frontier.MASKED
    )
    base = {"entries": [lab["play"]], "stored": stored, "fixed": (), "edges": edges, "image": img}
    never = {(lab["br"], lab["never"])}
    held = F.stored_bits(executed=executed, **base)
    out = []
    for ran in (executed, set(sorted(executed)[:-1])):
        for start in (None, held, {0xFC: 1 << 0x80}):
            out.append((F.stored_bits, {**base, "executed": ran, "start": start}))
        for bits in (held, None, {**held, 0xFC: held[0xFC] | 1 << 0x40}):
            for only in (never, None):
                more = {"executed": ran, "held": bits, "only": only}
                out.append((F.unreachable, {**base, **more}))
    return out


def test_proofs_sharing_a_kept_answer_as_those_given_none():
    calls, shared = _calls(), K.Kept()
    alone = [f(**kw) for f, kw in calls]
    assert any(alone[k] for k, (f, _) in enumerate(calls) if f is F.unreachable)
    assert [f(kept=shared, **kw) for f, kw in calls] == alone
    assert [f(kept=shared, **kw) for f, kw in reversed(calls)] == alone[::-1]


def test_a_kept_answer_depends_on_whether_a_store_may_write_the_stack():
    img, lab = test_ranges.assemble("""play: LDA #1
        PHA
        STA ($FB),Y
        PLA
        CMP #1
br:     BNE never
        RTS
never:  RTS""")
    at, starts = lab["play"], set()
    while at < lab["never"]:
        starts.add(at)
        at += isa.length(img[at])
    edges = set(zip(sorted(starts), sorted(starts)[1:]))
    kw = {"image": img, "executed": starts, "edges": edges, "entries": [lab["play"]]}
    shared, side = K.Kept(), (lab["br"], lab["never"])
    for stored, proven in (({0x80}, True), ({0x80, 0x1FD}, False), ({0x80}, True)):
        assert (side in F.unreachable(stored=stored, kept=shared, **kw)) == proven


def test_a_proof_asked_again_solves_nothing(made):
    shared, calls = K.Kept(), _calls()
    for f, kw in calls:
        f(kept=shared, **kw)
    assert {"callee_writes", "_Solution", "_solved"} == set(made)
    once = len(made)
    for f, kw in calls:
        f(kept=shared, **kw)
    assert len(made) == once
    for f, kw in calls:
        f(**kw)
    assert len(made) > 2 * once


def test_a_side_asked_beside_known_ones_is_solved_alone(monkeypatch):
    """Only the verdicts not known yet are worked out."""
    (img,), lab, executed, edges, stored = test_frontier._facts(  # pylint: disable=protected-access
        test_frontier.MASKED
    )
    asked, real = [], K._solved  # pylint: disable=protected-access
    monkeypatch.setattr(
        K, "_solved", lambda code, left: asked.append(sorted(left)) or real(code, left)
    )
    args, shared = (img, executed, edges, [lab["play"]]), K.Kept()
    first = F.unreachable(*args, stored=stored, only={(lab["br"], lab["never"])}, kept=shared)
    whole = F.unreachable(*args, stored=stored, kept=shared)
    assert set(first) <= set(whole) and whole == F.unreachable(*args, stored=stored)
    known = {a for left in asked[:1] for a in left}
    assert all(known.isdisjoint(left) for left in asked[1:-1])


def test_a_solution_is_gone_on_from_twice_without_changing_it():
    """Two bounds grown from one solution each give what they give alone."""
    code = test_ranges._held("mask", 1)  # pylint: disable=protected-access
    (address,) = code.memory.data
    readers = [pc for pc, fs in code.forms.items() if any(op == address for _, _, op in fs)]
    grown = [
        ranges.Code(code.graph, ranges.oracles.CodeOnly(code.memory.consts, (), {address: bits}))
        for bits in (1, 3, 259)
    ]
    first = K.Kept().first(code.graph).solve(grown[0])
    before = list(first.stores)
    got = [first.solve(g, tuple(readers)).stores for g in grown[1:]]
    assert first.stores == before
    for stores, code in zip(got, grown[1:]):
        assert sorted(stores) == sorted(K.Kept().first(code.graph).solve(code).stores)
