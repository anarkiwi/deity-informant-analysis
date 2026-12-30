"""The program graphs the dataflow solver runs over (docs/flow.md, *Graphs*).

A :class:`Graph` holds nodes, each node's forms, its successors, the entries, the calls (a
call node's callees and return node), the returns and each callee's ``maydef`` registers.
"""

from __future__ import annotations

import collections
import itertools

import numpy as np
from deity_informant_6502 import isa

from .. import _native
from ..graph import Graph as BaseGraph
from ..graph import UnionFind, control_dependence
from ..lattice import Bits
from ..solve import solve
from ..vsa import EXEC, FALLTHRU, TAKEN
from .semantics import of, role
from .stack import returns

RETURNS = ("rts", "rti")

__all__ = [
    "ANY",
    "COPY",
    "LEN",
    "STOPS",
    "Graph",
    "UnionFind",
    "branch_target",
    "callee_writes",
    "control_dependence",
    "control_operands",
    "copies",
    "flow_writes",
    "image_bytes",
    "inductions",
    "instruction_bytes",
    "is_jump",
    "operand",
    "register_bits",
    "return_edges",
    "store_bytes",
    "stored_first",
    "successors",
]

#: The bit of :func:`flow_writes` past the registers': code the graph does not hold is reached.
ANY = 8
#: Each opcode's length.
LEN = np.array([isa.length(op) for op in range(256)], np.int64)
_JAM = frozenset(op for op, (mn, _) in isa.OPCODES.items() if mn == "JAM")
_EXIT = frozenset((0x00, 0x40, 0x60, 0x6C)) | _JAM
_JMP, _JSR, _RTS = 0x4C, 0x20, 0x60
#: Opcodes after which control never reaches the next instruction: the exits and ``JMP``.
STOPS = _EXIT | {_JMP}
_SPANS = {"abs": 1, "zp": 1, "absx": 0x100, "absy": 0x100, "zpx": 0x100, "zpy": 0x100}
_CONTROL = np.array([isa.is_branch(op) or op in (_JMP, _JSR, 0x6C) for op in range(256)])


def branch_target(pc, opd):
    """The taken target of a branch at ``pc`` of offset ``opd``, None where it is unknown."""
    return None if opd is None else (pc + 2 + (opd - 256 if opd > 127 else opd)) & 0xFFFF


def operand(mem, pc, n, fixed):
    """The operand of an ``n``-byte instruction at ``pc``, None where a byte is not ``fixed``."""
    if n == 1 or not all(fixed((pc + k) & 0xFFFF) for k in range(1, n)):
        return None
    return sum(mem[(pc + k) & 0xFFFF] << 8 * (k - 1) for k in range(1, n))


class Graph(BaseGraph):
    """Nodes in order with their ``forms`` and ``succ``; ``entries``; ``calls`` ``{node:
    (callees, return node)}``; ``rets`` ``{node: callees}``; ``maydef`` ``{callee: regs}``;
    ``lands`` ``{return: nodes}`` where a return is known to go."""

    def __init__(
        self, nodes, succ, entries, forms=None, calls=None, rets=None, maydef=None
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        super().__init__(nodes, succ, entries, forms, calls, rets, maydef)
        self.lands = {}
        self.exits = frozenset()
        self.copy_places = {}
        #: What analyses keep of the graph, by what each is of; not pickled or copied.
        self.programs, self._returns = {}, {}

    def __getstate__(self):
        return {**self.__dict__, "programs": {}, "_returns": {}}

    def returns(self, spares=()):
        """:func:`.stack.returns` of the graph and the stores ``spares``, found once."""
        spares = frozenset(spares)
        if spares not in self._returns:
            self._returns[spares] = returns(self, spares)
        return self._returns[spares]

    @classmethod
    def of_lift(
        cls, image, starts, constant, jumps, sets, funcs, entries
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        """``(graph, consts)`` of a lift: its instruction ``starts`` decoded from ``image``, a
        byte not ``constant`` taking the opcodes ``sets`` gives it (unknown where none), the
        computed transfers ``jumps``; each ``JSR`` a call returning past it, ``funcs``'
        ``maydef``; ``consts`` the instructions' ``constant`` bytes."""
        mem, constant, jumps = bytes(image), frozenset(constant), dict(jumps or {})
        forms, succ, calls, consts = {}, {}, {}, {}
        for pc in sorted(starts):
            ops = [mem[pc]] if pc in constant else sorted((sets or {}).get(pc, ()))
            got, nxt = [], []
            for op in ops or [mem[pc]]:
                r = role(op)
                opd = operand(mem, pc, r.len, constant.__contains__)
                form = (r.mn, r.mode, opd) if ops else ("?", "impl", None)
                got.append(form)
                consts.update((a, mem[a]) for a in range(pc, pc + r.len) if a in constant)
                if r.ctrl[0] == "jsr" and ops:
                    targets = [opd] if opd is not None and pc not in jumps else jumps.get(pc, [])
                    calls[pc] = (sorted(set(targets)), (pc + 3) & 0xFFFF)
                    continue
                nxt += (
                    _flow(pc, r, opd, jumps) if ops else [(pc + r.len) & 0xFFFF, *jumps.get(pc, ())]
                )
            forms[pc], succ[pc] = sorted(set(got)), sorted(set(nxt))
        may = collections.defaultdict(set)
        for fn in funcs:
            regs = fn.get("maydef")
            may[fn["pc"]] |= {0, 1, 2} if regs is None else {r for r in regs if r < 3}
        g = cls(sorted(forms), succ, sorted(set(entries)), forms, calls, {}, dict(may))
        g.rets = _returns(g, jumps)
        return g, consts

    @classmethod
    def of_code(cls, mem, starts, entries=(), *, patched=(), jumps=None):
        """The graph of the instructions at ``starts`` of ``mem`` (:meth:`of_lift`), its
        ``patched`` bytes and the operands of the transfers ``jumps`` names unknown; a transfer
        of no known target leads to None, which has no forms."""
        starts = frozenset(starts)
        jumps = {pc: ts for pc, ts in (jumps or {}).items() if pc in starts}
        held = {pc + k for pc in jumps for k in range(1, role(mem[pc]).len)}
        constant = set(range(0x10000)).difference(patched, held)
        g, _ = cls.of_lift(mem, starts, constant, jumps, {}, [], entries)
        for pc, [(mn, mode, opd), *_] in g.forms.items():
            kind = of(mn, mode).ctrl[0]
            if jumps.get(pc) or kind == "next":
                continue
            if pc in jumps or kind == "jmpind" or opd is None and kind in ("br", "jmp", "jsr"):
                if pc in g.calls:
                    g.calls[pc] = [None], g.calls[pc][1]
                else:
                    g.succ[pc] = [*g.succ[pc], None]
        return g

    @classmethod
    def of_facts(cls, P):
        """The certified runs' graph of program ``P`` (docs/flow.md, *Programs*): each
        executed instruction in each form its fetches held, over the executed edges, its
        ``exits`` the instructions ending a call (``RTS``, ``RTI``, ``BRK``) with no edge."""
        forms = {}
        for pc, fs in P.insn.items():
            got = []
            for v in fs:
                n = isa.MODE_LEN[v["mode"]]
                got.append((v["mn"], v["mode"], operand(P.mem, pc, n, lambda a: a not in P.stored)))
            forms[pc] = sorted(set(got))
        succ = {pc: sorted(qs) for pc, qs in P.succ.items()}
        g = cls(list(P.insn), succ, list(P.entries), forms)
        g.exits = frozenset(
            pc
            for pc, v in P.insn.items()
            if not P.succ.get(pc) and of(v[0]["mn"], v[0]["mode"]).ctrl[0] in (*RETURNS, "brk")
        )
        return g

    def called(self):
        """This graph of executed edges with its calls modelled: each ``JSR`` of one executed
        target a call of it returning past it, each ``RTS`` its bodies reach a return, where
        every edge the runs take from each such return reaches a return node of a caller of a
        callee reaching it (else that callee's calls stay edges); each callee's ``maydef`` the
        registers its body and its callees' may write."""
        forms, succ = self.forms, self.succ

        def ctrl(pc):
            kinds = {of(mn, mode).ctrl[0] for mn, mode, _ in forms.get(pc, ())}
            return kinds.pop() if len(kinds) == 1 else None

        rts = {pc for pc in self.nodes if ctrl(pc) == "rts"}
        calls = {
            pc: ([opd], (pc + 3) & 0xFFFF)
            for pc in self.nodes
            if ctrl(pc) == "jsr"
            and len(forms[pc]) == 1
            and (opd := forms[pc][0][2]) is not None
            and list(succ.get(pc, ())) == [opd]
        }
        while True:
            g = Graph(
                self.nodes,
                {pc: [] if pc in rts or pc in calls else qs for pc, qs in succ.items()},
                self.entries,
                forms,
                calls,
            )
            g.rets = _returns(g, {})
            if any(pc not in rts for pc in g.rets):
                bad = {f for pc in g.rets if pc not in rts for f in g.rets[pc]}
            else:
                bad = {
                    f
                    for pc, fs in g.rets.items()
                    if not set(succ.get(pc, ()))
                    <= {calls[q][1] for q in calls if calls[q][0][0] in fs}
                    for f in fs
                }
            if not bad:
                break
            calls = {q: c for q, c in calls.items() if c[0][0] not in bad}
        for pc in rts - set(g.rets):
            g.succ[pc] = list(succ.get(pc, ()))
        g.maydef = callee_writes(g)
        g.exits = self.exits
        return g

    @classmethod
    def of_ir(cls, fn):
        """The block graph of lifted function ``fn`` (``fn["blocks"]``, :mod:`.cgen.emit`):
        a block falls through to the next unless it ends in a branch, a return, an indirect
        branch (to its table's blocks), a call that never returns or a trap."""
        blocks = fn["blocks"]
        succ = {}
        for b, blk in enumerate(blocks):
            nxt, ends = [], False
            for op in blk["ops"]:
                name = op[0]
                if name in ("BRANCH", "CBRANCH"):
                    nxt.append(op[3])
                    if name == "BRANCH":
                        ends = True
                        break
                elif name == "BRANCHIND":
                    nxt += [blk_ for _, blk_ in fn["tables"][op[3]]]
                    ends = True
                    break
                elif name == "RETURN" or (
                    name == "CALLOTHER" and op[3] not in ("codechk", "objchk")
                ):
                    ends = True
                    break
            if not ends:
                nxt.append(b + 1)
            succ[b] = [q for q in nxt if q < len(blocks)]
        return cls(range(len(blocks)), succ, [0] if blocks else [])


def _flow(pc, r, opd, jumps):
    """The successors of an instruction of role ``r`` at ``pc`` but calls and returns."""
    more = list(jumps.get(pc, ()))
    kind = r.ctrl[0]
    if kind == "br":
        return [(pc + 2) & 0xFFFF, *([] if opd is None else [branch_target(pc, opd)]), *more]
    if kind == "jmp":
        return [opd] if opd is not None else more
    if kind in ("jmpind", "jsr", "rts", "rti", "brk", "jam"):
        return more
    return [(pc + r.len) & 0xFFFF]


def _returns(g, jumps):
    """Per return instruction (no computed transfer) the callees whose bodies reach it."""
    rets = collections.defaultdict(set)
    for f in {f for callees, _ in g.calls.values() for f in callees}:
        seen, todo = {f}, [f]
        while todo:
            pc = todo.pop()
            if pc not in g.forms:
                continue
            if pc not in jumps and any(
                of(mn, mode).ctrl[0] in RETURNS for mn, mode, _ in g.forms[pc]
            ):
                rets[pc].add(f)
            nxt = [g.calls[pc][1]] if pc in g.calls else g.succ.get(pc, ())
            for q in nxt:
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
    return dict(rets)


def flow_writes(g, own):
    """``{node: bits}``: the registers (A 1, X 2, Y 4) the nodes each node of ``g`` leads to,
    calls entered and returned from, may write, itself included; an instruction of unknown
    opcode any, a node with no forms any and the bit :data:`ANY`, but one ``own`` gives bits."""
    out = {n: g.out(n) for n in g.nodes}
    gen = dict(own)
    for n in {*out, *itertools.chain(*out.values())} - own.keys():
        fs = g.forms.get(n)
        regs = {
            r for mn, mode, _ in fs or () for r in ("AXY" if mn == "?" else of(mn, mode).writes)
        }
        gen[n] = register_bits(regs) if fs else ANY | register_bits("AXY")
    whole = Graph(gen, out, ())
    return solve(whole, Bits, lambda _, s: [(None, s)], gen, "backward").IN


def register_bits(names):
    """The bits (A 1, X 2, Y 4) of the registers among ``names``."""
    return sum(1 << i for i, r in enumerate("AXY") if r in names)


def callee_writes(g):
    """``{callee: registers}`` of ``g``'s calls: the indexes (A 0, X 1, Y 2) of the registers
    an instruction its body reaches, or a callee it calls, may write (:func:`flow_writes`)."""
    may = flow_writes(g, {})
    return {f: set(Bits.members(may[f] & ~ANY)) for callees, _ in g.calls.values() for f in callees}


def successors(m, a, op=None):
    """``([(kind, target)], jump_target, callee)`` static flow of the instruction at ``a`` of
    the 64K image ``m``, kinds those of :func:`.vsa.step`: a branch goes to its ``FALLTHRU``
    and ``TAKEN`` targets, ``JMP abs`` to its target, ``JSR`` and the others to the next
    instruction (``JSR`` naming its callee); an exit has none. ``op`` decodes the
    instruction as that opcode in place of ``m[a]`` (a self-modified opcode's form), its
    operand still ``m``'s bytes."""
    op = int(m[a]) if op is None else int(op)
    nxt = (a + int(LEN[op])) & 0xFFFF
    lo = int(m[(a + 1) & 0xFFFF])
    word = lo | int(m[(a + 2) & 0xFFFF]) << 8
    if isa.is_branch(op):
        t = (nxt + isa.s8(lo)) & 0xFFFF
        return [(FALLTHRU, nxt), (TAKEN, t)], t, None
    if op == _JMP:
        return [(EXEC, word)], word, None
    if op in _EXIT:
        return [], None, None
    return [(EXEC, nxt)], None, word if op == _JSR else None


def is_jump(kind, jump):
    """Whether successor ``kind`` of an instruction with ``jump`` target (:func:`successors`)
    transfers control (a taken branch or ``JMP``) rather than falling through."""
    return kind == TAKEN or (kind == EXEC and jump is not None)


def image_bytes(mem):
    """``mem`` (an array, sequence or buffer of 65536 bytes) as an array."""
    if isinstance(mem, (np.ndarray, list, tuple)):
        return np.asarray(mem)
    return np.frombuffer(mem, np.uint8)


def _cover(m, pcs, first):
    """bool [65536]: bytes ``first`` onward of the instructions at ``pcs``, wrapping."""
    n = LEN[m[pcs]]
    out = np.zeros(0x10000, bool)
    for i in range(first, 3):
        out[(pcs + i)[n > i] & 0xFFFF] = True
    return out


def instruction_bytes(mem, starts, fetches=None):
    """bool [65536]: every byte of the instructions starting where the bool mask ``starts``
    is set, wrapping at ``$FFFF``; ``mem`` an array, sequence or buffer of 65536 bytes. An
    instruction is sized by each opcode ``fetches`` (``{address: values}``, the bytes runs
    fetched) holds at its start, else by the opcode ``mem`` holds."""
    m = image_bytes(mem)
    pcs = np.flatnonzero(starts)
    fetched = [p for p in pcs.tolist() if (fetches or {}).get(p)]
    if not fetched:
        return _cover(m, pcs, 0)
    out = _cover(m, np.setdiff1d(pcs, fetched), 0)
    for p in fetched:
        for op in set(fetches[p]):
            out[(p + np.arange(LEN[op])) & 0xFFFF] = True
    return out


def store_bytes(mem, starts, fetches=None):
    """bool [65536]: the bytes the stores and read-modify-writes among the instructions
    starting where ``starts`` is set may write, by their operands in ``mem``: an absolute or
    zero-page operand's byte, through an index the 256 bytes from its base (zero page
    wrapping in the zero page). Each opcode ``fetches`` holds at a start counts too, else the
    one ``mem`` holds. Indirect, stack and unstable (``SHA``, ``SHX``, ``SHY``, ``TAS``) stores
    are not counted: their operand does not give their addresses."""
    m = image_bytes(mem)
    out = np.zeros(0x10000, bool)
    for p in np.flatnonzero(starts).tolist():
        for op in set((fetches or {}).get(p) or (int(m[p]),)):
            r = role(op)
            if not r.stores or r.stack is not None or r.wild or r.mode not in _SPANS:
                continue
            lo = int(m[(p + 1) & 0xFFFF])
            base = lo if r.mode.startswith("zp") else lo | int(m[(p + 2) & 0xFFFF]) << 8
            wrap = 0xFF if r.mode.startswith("zp") else 0xFFFF
            out[(base + np.arange(_SPANS[r.mode])) & wrap] = True
    return out


#: The fewest instructions of a straight run whose copies :func:`copies` pairs.
COPY = 4
_REGS = ("A", "X", "Y")
_TESTED = ("N", "Z", "C")
_INDEX_REG = {"absx": "X", "zpx": "X", "absy": "Y", "zpy": "Y"}


#: Operand modes whose operand is a data address, which copies' have affine in the copy index,
#: at one offset from each copy's instruction or in each copy's own code.
_ADDRESSED = frozenset(("abs", "absx", "absy", "zp", "zpx", "zpy", "ind", "indx", "indy"))


def _places(graph, mem, size):
    """``{pc: tuple}``: the copies of each instruction of a class of copies (:func:`copies`),
    None for a copy lacking it, by the native walk."""
    decode = [(r.mn, r.mode) for r in map(role, range(0x100))]
    names = sorted({f[:2] for fs in graph.forms.values() for f in fs}.union(decode))
    ids = {name: i for i, name in enumerate(names)}
    forms = {pc: [(ids[f[:2]], f[2]) for f in fs] for pc, fs in graph.forms.items()}
    kinds = [
        (r.len, r.ctrl[0], r.stack is not None, mode in _ADDRESSED, mode[:2] == "zp", mode == "imm")
        for (_, mode), r in ((f, of(*f)) for f in names)
    ]
    code = (
        graph.nodes,
        graph.entries,
        {pc: list(graph.out(pc)) for pc in graph.nodes},
        {pc: list(near) for pc, near in graph.pred.items()},
        graph.blocks,
    )
    found = _native.places(kinds, [ids[f] for f in decode], bytes(mem), forms, code, size)
    return {pc: tuple(t) for pc, t in found.items()}


def copies(graph, mem, keys, size=COPY):
    """``{key: [key]}``: the sites ``keys`` (``(pc, store)``) whose instructions are copies of
    one place of one routine, each with every copy of it, and of one store kind (docs/flow.md).
    Copies are walked in lockstep (:func:`_places`) from starts of one opcode over the code's
    successors, an instruction only some copies have kept for those, alike up to address
    operands affine in the copy index or in each copy's own code, for at least ``size``
    instructions, holding state of their own (an address operand they differ in, a patched one
    or a computed jump): per head the copies saving the most where three or more; two copies
    alone do not show their operands are one family, so a pair is only its heads' straight runs,
    of the same opcodes and at least ``size`` long. A site takes its place in the class saving
    the most. The places are kept on the graph (``copy_places``) per ``size``."""
    if size not in graph.copy_places:
        graph.copy_places[size] = _places(graph, mem, size)
    place = graph.copy_places[size]
    sig = collections.defaultdict(list)
    for k in keys:
        if k[0] in place:
            sig[(place[k[0]], k[1])].append(k)
    return {k: ks for ks in sig.values() if len(ks) > 1 for k in ks}


def inductions(P):  # pylint: disable=too-many-locals
    """``{(pc, store): (lo, hi)}``: the indexed accesses of program ``P`` (docs/flow.md,
    *Programs*, with reaching definitions) whose index is a loop induction the code bounds:
    stepped by constants around a cycle from immediates, its exit tested on it; with the
    facts' index range (``P.f.bases``)."""
    deps = {}
    for pc, forms in P.insn.items():
        v = forms[0]
        for o, ins in v["defs"].items():
            if o in _REGS:
                deps[P.ids[(pc, o)]] = (v, [s for x in ins if x in _REGS for s in P.reach(pc, x)])
    step = {
        d
        for d, (v, _) in deps.items()
        if role(v["op"]).value in ("step", "move", "arith") and v["mode"] in ("impl", "imm", "acc")
    }

    def ring(d):
        seen, todo, cyc = {d}, [d], False
        while todo:
            for s in deps.get(todo.pop(), (None, []))[1]:
                cyc |= s == d
                if s in step and s not in seen:
                    seen.add(s)
                    todo.append(s)
        return seen, cyc

    def imm(d):
        pc = P.defs[d][0]
        return pc is not None and not isinstance(pc, tuple) and P.insn[pc][0]["mode"] == "imm"

    rings = {d: ring(d) for d in step}
    ind = {d for d, (_, cyc) in rings.items() if cyc}

    def started(d):
        return all(s in step or imm(s) for x in rings[d][0] for s in deps.get(x, (None, []))[1])

    tests = []
    for pc, forms in P.insn.items():
        if forms[0]["mode"] != "rel":
            continue
        for fl in _TESTED:
            for s in P.reach(pc, fl):
                q = P.defs[s][0]
                if q is None or isinstance(q, tuple):
                    continue
                w = P.insn[q][0]
                if role(w["op"]).compares and w["mode"] != "imm":
                    continue
                own = {P.ids.get((q, r)) for r in _REGS}
                tests.append(
                    own | {x for r in _REGS if r in w["defs"].get(fl, ()) for x in P.reach(q, r)}
                )
    bounded = {d for d in ind if started(d) and any(t & rings[d][0] for t in tests)}
    out = {}
    for (pc, store, _), pairs in P.f.bases.items():
        if pc not in P.insn or P.insn[pc][0]["mode"] not in _INDEX_REG:
            continue
        ds = frozenset(P.reach(pc, _INDEX_REG[P.insn[pc][0]["mode"]]))
        if any(d in bounded for d in ds) and all(d in bounded or imm(d) for d in ds):
            ix = [x for _, x in pairs]
            lo, hi = out.get((pc, store), (min(ix), max(ix)))
            out[(pc, store)] = (min(lo, *ix), max(hi, *ix))
    return out


def control_operands(mem, starts):
    """bool [65536]: the operand bytes of the branch, ``JMP`` and ``JSR`` instructions
    starting where ``starts`` is set, wrapping at ``$FFFF`` (``mem`` as
    :func:`instruction_bytes`)."""
    m = image_bytes(mem)
    pcs = np.flatnonzero(starts)
    return _cover(m, pcs[_CONTROL[m[pcs]]], 1)


def return_edges(mem, succ, calls):
    """``{rts: {return sites}}``: each ``RTS`` reached from a callee entry of ``calls``
    (``{entry: {return sites}}``) along ``succ`` (``{pc: [successor pcs]}``) without
    entering a nested ``JSR`` (which continues at its own return site) returns to the
    entry's sites."""
    rets = collections.defaultdict(set)
    for entry, sites in calls.items():
        stack, own = [entry], set()
        while stack:
            p = stack.pop()
            if p in own or p not in succ:
                continue
            own.add(p)
            op = int(mem[p])
            if op == _RTS:
                rets[p] |= sites
            elif op == _JSR:
                stack.append((p + 3) & 0xFFFF)
            else:
                stack.extend(succ[p])
    return dict(rets)


def stored_first(pc, edges, accesses, cand, patched=()):
    """``(dead, live)`` ascending of the bytes of bool ``cand``: those no path of ``edges``
    (``(pc, next)``) from entry ``pc`` brings to a load of them but through an instruction
    that stores that byte and no other without loading it, and the rest; ``accesses``
    ``{(pc, store): addresses}`` each instruction's loads and stores. A call's path is a path
    of those edges, so no call loads a ``dead`` byte before storing it; a ``live`` one is not
    shown to be. An instruction whose opcode is among the addresses ``patched`` (bool
    [65536]) is not taken to store: it may not be the same instruction each time it runs."""
    succ, sole, loads = {}, {}, {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
    for (q, store), at in accesses.items():
        if store and len(at) == 1 and not (len(patched) and patched[q]):
            sole.setdefault(next(iter(at)), set()).add(q)
        if not store:
            for a in at:
                loads.setdefault(a, set()).add(q)
    dead = []
    for b in np.flatnonzero(cand).tolist():
        at = loads.get(b, set())
        shut = sole.get(b, set()) - at
        seen, todo = {pc}, [pc]
        while todo and not seen & at:
            q = todo.pop()
            if q not in shut:
                new = [n for n in succ.get(q, ()) if n not in seen]
                seen.update(new)
                todo += new
        if not seen & at:
            dead.append(b)
    return dead, sorted(set(np.flatnonzero(cand).tolist()) - set(dead))
