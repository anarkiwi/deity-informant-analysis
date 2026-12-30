"""Index ranges from the code (docs/extents.md, *Index ranges*).

A forward value-set analysis of ``A``, ``X``, ``Y`` and the flags (:mod:`.flow`), each opcode
transferred by its compiled value tables (:func:`.flow.semantics.image`) and refined on branch
edges by the flag's preimages, its loads read through a memory oracle (:mod:`.flow.memory`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import NamedTuple

from . import _native
from . import lattice as L
from .flow import memory as oracles
from .flow import semantics as S
from .flow.graph import Graph
from .flow.memory import INDEXED
from .flow.semantics import of
from .solve import callers

__all__ = ["Code", "Range", "analyse", "index_ranges", "of_lift", "solved"]

BYTES = L.ByteSet
FULL = BYTES.top
NAMES = ("A", "X", "Y")
IX = {"A": 0, "X": 1, "Y": 2}
DEPTH = 16
#: The flag each branch tests, by its P-Code register.
FLAGS = {8: "C", 9: "Z", 14: "N", 13: "V"}
BRANCH = S.BRANCH_FLAGS
#: A flag's value set: bit ``w`` where it may be ``w``.
BOTH = 3


@dataclass(frozen=True)
class Range:
    """The bytes an index may hold at an instruction (``values``, ascending) and why."""

    values: tuple
    why: tuple

    @property
    def bounded(self):
        """Whether the code limits the index short of every byte."""
        return len(self.values) < 256

    @property
    def stride(self):
        """The gcd of the gaps between the values (1 for one value)."""
        return L.gaps(self.values)

    def json(self):
        """JSON-ready record: the values' hull, count and stride, and why."""
        lo, hi = (self.values[0], self.values[-1]) if self.values else (None, None)
        return {
            "lo": lo,
            "hi": hi,
            "count": len(self.values),
            "stride": self.stride,
            "why": list(self.why),
        }


def _at(f, i, w):
    """The bit offset in a preimage set of flag ``f``'s value ``w`` for register ``i``."""
    return ((f * 3 + i) * 2 + w) * 256


#: Per branch flag, value and register the mask of its preimage in a preimage set.
PRE = tuple(tuple(tuple(FULL << _at(f, i, w) for i in range(3)) for w in (0, 1)) for f in range(4))


def pre(rel, f, i, w):
    """Register ``i``'s preimage of flag ``f``'s value ``w`` in preimage set ``rel``."""
    return (rel >> _at(f, i, w)) & FULL


@lru_cache(maxsize=1 << 14)
def possible(rel):
    """Per branch flag of preimage set ``rel`` its value set."""
    return tuple(
        int(bool(rel & PRE[f][0][0])) | int(bool(rel & PRE[f][1][0])) << 1 for f in range(4)
    )


class State(NamedTuple):
    """Before an instruction: each register's bytes and why; per branch flag (``C``, ``Z``,
    ``N``, ``V``) and register its preimages (``rel``: the bytes it holds where the flag is 0,
    and 1, :func:`pre`); the decimal flag's values; each flag's compare; the stack; per
    constant address stored on every path its bytes and why; per register its table load; the
    :class:`.lattice.Links` of the registers (``"A"``, ``"X"``, ``"Y"``), stack items (``("s",
    k)``, ``k`` from the bottom) and stored bytes (``("m", address)``)."""

    regs: tuple
    why: tuple
    rel: int
    d: int = 1
    fsrc: tuple = (None,) * 4
    stack: tuple | None = ()
    mem: dict = {}  # pylint: disable=dangerous-default-value
    src: tuple = (None, None, None)
    links: tuple = ({}, {})

    @property
    def flags(self):
        """Per branch flag its value set."""
        return possible(self.rel)


class Code:
    """A program as the analysis reads it: its :class:`.flow.graph.Graph` ``graph`` and memory
    oracle ``memory`` (:mod:`.flow.memory`); ``decimal`` whether it may be entered in decimal
    mode (None: unknown), :attr:`decimal` whether it may ever be in it."""

    def __init__(self, graph, memory, decimal=None):
        self.graph, self.memory = graph, memory
        self.entry_d = 1 if decimal is False else BOTH
        self.decimal = self.entry_d == BOTH or any(
            ("D", 1) in of(mn, mode).const for fs in graph.forms.values() for mn, mode, _ in fs
        )

    @property
    def forms(self):
        """Per instruction its forms ``(mnemonic, mode, operand)``."""
        return self.graph.forms

    @property
    def unknown_d(self):
        """The decimal flag's values where nothing is known of it."""
        return BOTH if self.decimal else 1

    @cached_property
    def returns(self):
        """Where the returns go as their routines' frames tell (:class:`.flow.stack.Returns`)."""
        return self.graph.returns(self.memory.spares)

    @property
    def program(self):
        """The native reading of the graph and its returns (``_native.ranges.Program``), made once
        per graph: what :attr:`.flow.graph.Graph.programs` holds under the spares."""
        programs, spares = self.graph.programs, self.memory.spares
        if spares not in programs:
            rows = self.graph, _native_role, callers(self.graph), self.returns
            programs[spares] = _native.ranges.Program(*rows)
        return programs[spares]


class Solved(NamedTuple):
    """What holds before each instruction (``IN``, ``{pc: State}``), at each callee's returns
    (``exit``), and how often each instruction was stepped (``steps``)."""

    IN: dict
    exit: dict
    steps: Counter


@lru_cache(maxsize=None)
def _native_op(op):
    """What the native analysis reads of opcode ``op``'s value semantics: ``(op, kin, image,
    inputs, outs, copies, m, rels)``, ``kin`` the first opcode of its semantics."""
    v, kin = S.values(op), S._kin(op)  # pylint: disable=protected-access
    img, _, rels = S._native_image(kin)  # pylint: disable=protected-access
    outs = tuple((n, a) for n, a in v.outs.items())
    copies = tuple((o, x[1]) for o, x in v.slots.items() if x[0] == "in")
    return op, kin, img, v.inputs, outs, copies, v.m, rels


@lru_cache(maxsize=None)
def _native_role(mn, mode):
    """What the native analysis reads of the role of ``mn`` in ``mode``: ``(mn, mode, ctrl,
    branch, value, arg, rmw, stores, wild, stack, op)``, ``branch`` ``(flag, value taking it)``
    and ``op`` :func:`_native_op`'s; ValueError where there is no such opcode."""
    r = of(mn, mode)
    op = None if mn == "?" else S.opcode(mn, mode)
    if op is None and mn != "?":
        raise ValueError(f"no opcode {mn} {mode}")
    flag = FLAGS.get(r.ctrl[1]) if r.ctrl[0] == "br" else None
    branch = None if flag is None else (BRANCH.index(flag), r.ctrl[2])
    arg = (r.arg,) if r.value == "compare" else tuple(r.arg) if r.value == "move" else ()
    got = (r.mn, r.mode, r.ctrl[0], branch, r.value, arg, r.rmw, r.stores, r.wild, r.stack)
    return (*got, None if op is None else _native_op(op))


def solved(code, orphans=True, only=None):
    """The fixpoint (:class:`Solved`) of the analysis over ``code``; ``orphans`` whether an
    instruction no modelled edge reaches starts knowing nothing; ``only`` the nodes whose states it
    gives, without exits (None: all, with them)."""
    IN, exit_, steps, _ = code.program.solve(code, State, orphans, only=only)
    return Solved(IN, exit_, Counter(dict(steps)))


def analyse(code, orphans=True, only=None):
    """``{pc: State}``: what holds before each instruction of :class:`Code` ``code`` on every
    path from its entries; an instruction no modelled edge reaches knows nothing (absent where
    not ``orphans``), one whose edges no value takes is absent. ``only`` the instructions given
    (None: all)."""
    return solved(code, orphans, only).IN


def index_ranges(code, IN=None):
    """``{pc: Range}``: per indexed instruction of ``code`` the bytes its index may hold."""
    IN, out = analyse(code) if IN is None else IN, {}
    for pc, forms in code.forms.items():
        got, why = 0, set()
        for mn, mode, _ in forms:
            if mode in INDEXED and pc in IN and of(mn, mode).ctrl[0] not in ("jmp", "jsr"):
                i = INDEXED[mode]
                got |= IN[pc].regs[i]
                why |= IN[pc].why[i]
        if any(mode in INDEXED for _, mode, _ in forms):
            out[pc] = Range(BYTES.values(got), tuple(sorted(why)))
    return out


def of_lift(
    image_,
    starts,
    constant,
    jumps,
    sets,
    funcs,
    entries,
    volatile=(),
    *,
    preempted=None,
    decimal=None,
):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """:class:`Code` of a lift (:meth:`.flow.graph.Graph.of_lift`), the code's constant bytes
    and the ``volatile`` ranges its memory oracle; ``preempted`` as :class:`.flow.memory.CodeOnly`'s
    and ``decimal`` as :class:`Code`'s."""
    graph, consts = Graph.of_lift(image_, starts, constant, jumps, sets, funcs, entries)
    return Code(graph, oracles.CodeOnly(consts, volatile, preempted=preempted), decimal)
