"""Static self-modifying-code analysis: which instructions can write each code byte, and
the values it can hold, by a flow-sensitive value-set fixpoint over
:mod:`deity_informant_analysis.vsa`.

One joined state per instruction address and innermost pending return address; control flow
follows static targets, JSR/BRK return addresses, constant-written code bytes,
constant-installed interrupt vectors and the dynamic transfers runs took (docs/smc.md).
"""

from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from typing import NamedTuple

import networkx as nx
import numpy as np
from deity_informant_6502.isa import MEM_MODES, MODE_LEN, OPCODES

from .. import _native
from ..flow.graph import image_bytes, successors
from . import (
    TOP8,
    TOP16,
    bits,
    from_values,
    is_single,
)

__all__ = ["RETURN", "VECTORS", "Writer", "Cell", "SmcMap", "Patch", "analyze", "patches"]

#: The return address an entry's frame holds: the target of an exit's edge.
RETURN = 0x0000

_REGS = {"a": 0, "x": 1, "y": 2, "c": 8, "z": 9, "i": 10, "d": 11, "v": 13, "n": 14}
_CTRL = frozenset((0x20, 0x4C, 0x6C))
_MODE = tuple(OPCODES[op][1] for op in range(256))
_LEN = tuple(MODE_LEN[m] for m in _MODE)
#: The 6502's own IRQ/BRK and NMI vectors; RAM vectors an OS jumps through are the caller's.
VECTORS = (0xFFFE, 0xFFFA)


class Writer(NamedTuple):
    """A store site: every address it may write and every value it may store there."""

    targets: frozenset
    values: frozenset


class Cell(NamedTuple):
    """A written code byte: ``writers`` ``{pc: exact}`` (``exact``: the cell is the store's
    only target), ``values`` it may hold (exact unless ``data_dependent``: a writer stores a
    computed value), ``variants`` it may hold when executed, ``image`` byte, ``classes``."""

    writers: dict
    values: frozenset
    classes: frozenset
    insns: frozenset
    data_dependent: bool
    variants: frozenset
    image: int


class SmcMap(NamedTuple):
    """``starts`` ``{pc: opcodes}``, ``edges``, feasible ``branches``, ``writers``, and the
    unfollowed ``unresolved_stores`` ``[pc]``, ``unresolved_transfers`` ``{pc: targets}``,
    ``unresolved_opcodes`` ``{pc: opcodes}``; ``cells`` ``{addr: Cell}``, ``regs`` per pc;
    ``vectors``, interrupt ``handlers`` ``{entry: vectors}``, the handler ``chain``
    ``{(source entry, vector, handler)}`` and torn-vector ``hazards``
    ``[(first writer, vector, partner writer or None)]``."""

    starts: dict
    edges: set
    branches: dict
    writers: dict
    unresolved_stores: list
    unresolved_transfers: dict
    unresolved_opcodes: dict
    cells: dict
    regs: dict
    vectors: tuple
    handlers: dict
    chain: set
    hazards: list


class Patch(NamedTuple):
    """The byte ``offset`` of the instruction at ``pc``, a ``kind`` of :class:`Cell` ``classes``,
    that each of ``stores`` names alone: the ``values`` they put there, but for those that may
    store anything, and whether that is all of them (``complete``)."""

    pc: int
    offset: int
    kind: str
    stores: tuple
    values: frozenset
    complete: bool


class _Tables(NamedTuple):
    """A fixpoint's tables, value sets as bitmasks: ``values`` and ``executed`` functions of an
    address, ``data`` per address whether a computed value may be stored there."""

    starts: dict
    opcodes: dict
    branches: dict
    edges: Collection
    stores: dict
    unresolved: Collection
    transfers: dict
    values: Callable
    executed: Callable
    data: Sequence
    registers: dict
    handlers: dict
    chain: Collection
    exposed: Collection
    pairs: dict


def _class(op, k):
    if k == 0:
        return "var"
    if op in _CTRL or _MODE[op] == "rel":
        return "ctrl"
    return "imm" if _MODE[op] == "imm" else "addr" if _MODE[op] in MEM_MODES else "var"


def _sets(d):
    return {k: frozenset(bits(m).tolist()) for k, m in d.items()}


def _registers(opts):
    """The 16 register value sets of an entry's ``opts``, unlisted ones any;
    :class:`ValueError` for a register without values or a flag other than 0 or 1."""
    regs = [1] * 16
    regs[3] = TOP8
    for name, i in _REGS.items():
        v, top = opts.get(name), TOP8 if i < 3 else 3
        regs[i] = top if v is None else from_values(set(v))
        if not regs[i] or regs[i] & ~top:
            what = "0 or 1, no other value" if regs[i] else "given no values"
            raise ValueError(f"an entry's {name} is {what}")
    return regs


class _Native:
    """The fixpoint's tables and worklist, ``_native.NativeSmc``."""

    def __init__(self, image, sp, vectors, unmapped, stored, code, widen, shared):
        masks = {0: 0}
        index = {pc: masks.setdefault(m, len(masks)) for pc, m in unmapped.items()}
        self.an = _native.NativeSmc(
            image.tobytes(),
            sp,
            list(vectors),
            index,
            [m.to_bytes(0x2000, "little") for m in masks],
            (
                None
                if stored is None
                else {p: m.to_bytes(0x2000, "little") for p, m in stored.items()}
            ),
            code.tobytes(),
            widen,
            shared.to_bytes(0x2000, "little"),
        )
        self.observe, self.interrupt = self.an.observe, self.an.interrupt
        self.started, self.run = self.an.started, self.an.run
        self.image_handlers = self.an.image_handlers

    def seed(self, addr):
        self.an.enter_unknown(addr, _packed({}))

    def entry(self, addr, opts):
        self.an.enter(addr, _packed(opts), bool(opts.get("irq", False)))

    def tables(self):
        got = self.an.tables()
        for name in ("values", "executed"):
            raw = got[name]
            got[name] = lambda a, raw=raw: int.from_bytes(raw[32 * a : 32 * a + 32], "little")
        return _Tables(**got)


def _packed(opts):
    return [m.to_bytes(32, "little") for m in _registers(opts)]


def _result(an, image, vectors):
    """The :class:`SmcMap` of the :class:`_Tables` ``an`` over ``image``."""
    starts = _sets(an.starts)
    cover = defaultdict(set)
    for pc, ops in starts.items():
        for op in ops:
            for k in range(_LEN[op]):
                cover[(pc + k) & 0xFFFF].add((pc, op, k))
    for a in ((v + k) & 0xFFFF for v in vectors for k in (0, 1)):
        cover[a].add((-1, -1, -1))
    unresolved = set(an.unresolved)
    stores = {pc: tv for pc, tv in an.stores.items() if tv[0] != TOP16}
    wanted = from_values(np.fromiter(cover, np.int64, len(cover)), 2)
    hits = defaultdict(dict)
    for pc, (t, _) in stores.items():
        exact = is_single(t) and pc not in unresolved
        for a in bits(t & wanted).tolist():
            hits[a][pc] = exact
    cells = {
        a: Cell(
            w,
            frozenset(bits(an.values(a)).tolist()),
            frozenset("ctrl" if k < 0 else _class(op, k) for _, op, k in cover[a]),
            frozenset((pc, op) for pc, op, k in cover[a] if k >= 0),
            bool(an.data[a]),
            frozenset(bits(an.executed(a)).tolist()),
            int(image[a]),
        )
        for a, w in hits.items()
    }
    names = dict(_REGS, sp=3)
    return SmcMap(
        starts,
        set(an.edges),
        dict(an.branches),
        {
            pc: Writer(frozenset(bits(t).tolist()), frozenset(bits(v).tolist()))
            for pc, (t, v) in stores.items()
        },
        sorted(an.unresolved),
        _sets(an.transfers),
        _sets(an.opcodes),
        cells,
        {
            pc: {n: frozenset(bits(r[i]).tolist()) for n, i in names.items()}
            for pc, r in an.registers.items()
        },
        tuple(vectors),
        {h: frozenset(v) for h, v in an.handlers.items()},
        set(an.chain),
        sorted(
            (f, v, p) for f, v in an.exposed for p in sorted(an.pairs.get((f, v), ())) or [None]
        ),
    )


def _ranges_mask(ranges):
    m = 0
    for lo, hi in ranges:
        m |= (1 << hi) - (1 << lo)
    return m


#: The instructions between two progress updates.
_BATCH = 256


def analyze(
    mem,
    entries,
    *,
    edges=(),
    interrupts=(),
    executed=None,
    unmapped=None,
    stores=None,
    code=None,
    widen=False,
    sp=0xFD,
    vectors=VECTORS,
    preempted=None,
    progress=False,
):
    """:class:`SmcMap` of the program in 64K ``mem`` entered at ``entries``.

    ``entries``: addresses or ``{addr: {"a": values, ..., "irq": bool}}`` (unlisted registers may
    hold anything, a listed one at least one value), run with SP ``sp`` under a ``call`` (or
    interrupt) frame whose return exits to :data:`RETURN`. The runs' oracle inputs: ``edges``
    ``(source, target)`` resolve unresolved transfers (each followed with the state at its
    source), ``interrupts`` ``(vector, handler)``
    are entered in interrupt context, and the ``executed`` addresses (bool [65536]) and the edge
    and interrupt targets still unreached are then entered in an unknown context. Handlers that
    constant pairs install at ``vectors``, and image vector values that are code, are entered in
    interrupt context. ``unmapped`` ``{pc: ((lo, hi), ...)}`` are the half-open address ranges that
    are not memory to the instruction at ``pc`` (device registers, a bank switched out): it stores
    nothing there and may load any byte. ``stores`` ``{pc: addresses}``, when given, are the
    addresses runs stored to: a store whose operand or pointer a computed value may patch then
    writes only there, and is in ``unresolved_stores`` when it may write elsewhere. ``code`` (bool
    [65536]), when given, are the program's instructions: each is entered as the ``executed`` ones
    are, and any other address is a routine ``mem`` lacks (a ROM's), which returns at once with its
    registers and flags unknown and memory as it was. ``widen`` takes a byte a computed value may
    be stored to as holding any value, which bounds the work on a large program. ``preempted``
    are the addresses an interrupt handler may write while other code runs (None: any off the stack
    page; ``()``: none), where a load finds any value the program stores and not only its path's; a
    handler returns with the registers and the stack it interrupted.
    """
    image = np.asarray(image_bytes(mem), np.uint8)
    inside = np.ones(0x10000, bool) if code is None else np.asarray(code, bool)
    given = {tuple(r) for r in (unmapped or {}).values()}
    masks = {ranges: _ranges_mask(ranges) for ranges in given}
    hidden = {pc: masks[tuple(r)] for pc, r in (unmapped or {}).items()}
    items = dict(entries) if isinstance(entries, dict) else dict.fromkeys(entries)
    seeds = set() if executed is None else set(np.flatnonzero(executed).tolist())
    seeds |= {t for _, t in set(edges) | set(interrupts) if t != RETURN}
    if code is not None:
        seeds = set(np.flatnonzero(inside).tolist())
    stored = None if stores is None else {pc: from_values(set(a), 2) for pc, a in stores.items()}
    shared = TOP16 ^ TOP8 << 0x100 if preempted is None else from_values(set(preempted), 2)
    an = _Native(image, sp, vectors, hidden, stored, inside, widen, shared)
    _fixpoint(an, image, items, edges, interrupts, seeds, progress)
    return _result(an.tables(), image, vectors)


def _roots(image, addrs):
    """The least set of ``addrs`` whose static flow over ``addrs`` reaches them all: the lowest
    address of each strongly connected part that no other part flows into."""
    graph = nx.DiGraph()
    graph.add_nodes_from(addrs)
    for a in addrs:
        succ, _, callee = successors(image, a)
        targets = [t for _, t in succ] + ([] if callee is None else [callee])
        graph.add_edges_from((a, t) for t in targets if t in graph)
    parts = nx.condensation(graph)
    return sorted(min(parts.nodes[c]["members"]) for c, d in parts.in_degree() if not d)


def _fixpoint(an, image, entries, edges, interrupts, seeds, progress):
    """Enter and run the program on the tables ``an``."""
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel

    for addr, opts in entries.items():
        an.entry(addr, opts or {})
    for src, dst in edges:
        an.observe(src, dst)
    for v, h in sorted(interrupts):
        an.interrupt(h, v)

    def run(pbar):
        while True:
            taken, waiting = an.run(_BATCH)
            pbar.total = pbar.n + taken + waiting
            pbar.update(taken)
            if not waiting and not an.image_handlers():
                return

    with tqdm(desc="smc", unit="insn", disable=not progress) as pbar:
        run(pbar)
        while missing := [a for a in sorted(seeds) if not an.started(a)]:
            for a in _roots(image, missing):
                an.seed(a)
            run(pbar)


def patches(smc, mem, starts):
    """The :class:`Patch` es of the instructions of ``mem`` at ``starts``, by address, that
    ``smc`` (:func:`analyze`) found."""
    out = []
    for pc in sorted(starts):
        op = int(mem[pc])
        for k in range(_LEN[op]):
            cell = smc.cells.get(pc + k)
            stores = sorted(q for q, exact in cell.writers.items() if exact) if cell else ()
            if stores:
                known = [v for q in stores if len(v := smc.writers[q].values) < 0x100]
                values, complete = frozenset().union(*known), len(known) == len(stores)
                out.append(Patch(pc, k, _class(op, k), tuple(stores), values, complete))
    return out
