"""The value-set engines in Python, the reference the native ones are compared with: the
self-modification fixpoint of :mod:`deity_informant_analysis.vsa.smc` (:class:`Analysis`, in place
of
``smc._Native``) and the forward run of :mod:`deity_informant_analysis.vsa.resolve` (:func:`fresh`,
in place
of ``Tables._fresh``). They follow the native engines' node and state order, so equal inputs give
equal tables."""

import heapq
from collections import defaultdict

import numpy as np

from deity_informant_6502.isa import MEM_MODES, OPCODES
from deity_informant_analysis.vsa import (
    EXEC,
    FALLTHRU,
    TAKEN,
    TOP8,
    TOP16,
    bits,
    from_bool,
    from_values,
    is_single,
    resolve,
    rot,
    step,
    template,
    word,
    writes,
)
from deity_informant_analysis.vsa.resolve import _ABS, _INDEX, _LOADS, View, unknown
from deity_informant_analysis.vsa.smc import _LEN, _MODE, RETURN, _registers, _Tables

_RTS = 0x60
_MN = tuple(OPCODES[op][0] for op in range(256))
_PUSH = {"PHA": 1, "PHP": 1, "PLA": -1, "PLP": -1}


class _State:
    """Register value sets, bytes written since entry ``ov``, the return addresses ``rets``
    ``{offset above SP: 16-bit set}`` pushed by JSR/BRK/entry and not yet popped, the vector
    bytes ``pend`` ``{(vector, byte): first writers}`` written without their partner, the
    entries ``ctx`` that reach the state and the flag origins ``fo`` ``{flag: (r, m0, m1)}``:
    the values of register ``r`` with which the flag may be 0 and 1."""

    __slots__ = ("regs", "ov", "rets", "pend", "ctx", "fo")

    def __init__(self, regs, ov, rets, pend, ctx, fo=None):
        self.regs, self.ov, self.rets, self.pend, self.ctx = regs, ov, rets, pend, ctx
        self.fo = fo or {}

    def __eq__(self, other):
        return (self.regs, self.ov, self.rets, self.pend, self.ctx, self.fo) == (
            other.regs,
            other.ov,
            other.rets,
            other.pend,
            other.ctx,
            other.fo,
        )

    __hash__ = None


def _join(s, t):
    """Pointwise union; a byte, return address or flag origin absent (or on another register)
    on either side is dropped, pending vector bytes and entries are kept from both."""
    pend = dict(s.pend)
    for k, v in t.pend.items():
        pend[k] = pend.get(k, frozenset()) | v
    fo = {}
    for f, (r, m0, m1) in s.fo.items():
        o = t.fo.get(f)
        if o is not None and o[0] == r:
            fo[f] = (r, m0 | o[1], m1 | o[2])
    return _State(
        tuple(x | y for x, y in zip(s.regs, t.regs)),
        {a: v | t.ov[a] for a, v in s.ov.items() if a in t.ov},
        {o: v | t.rets[o] for o, v in s.rets.items() if o in t.rets},
        pend,
        s.ctx | t.ctx,
        fo,
    )


def _refine(regs, fo, flag, value):
    """``(regs, fo)`` restricted to ``flag == value``: the origin register keeps the values
    giving ``value``, and the other flags of that register the values it still allows;
    ``None`` when no value remains."""
    o = fo.get(flag)
    if o is None:
        return regs, fo
    r, keep = o[0], o[1 + value]
    regs = list(regs)
    regs[r] &= keep
    if not regs[r]:
        return None
    out = dict(fo)
    for f, (q, m0, m1) in fo.items():
        if q == r:
            out[f] = (q, m0 & keep, m1 & keep)
            regs[f] &= bool(m0 & keep) | bool(m1 & keep) << 1
    return tuple(regs), out


def _carry(fo, wrote, new):
    """Flag origins after an instruction writing registers ``wrote`` with ``new`` origins."""
    out = {f: o for f, o in fo.items() if f not in wrote and o[0] not in wrote}
    out.update(new)
    return out


def _shift(rets, k, new=None):
    out = {o + k: v for o, v in rets.items() if 0 < o + k < 0xFF}
    if new:
        out.update(new)
    return out


class _Mem:
    """One instruction's view of memory: the state's overlay, else the global value set."""

    __slots__ = ("an", "pc", "node", "ov", "own", "stack", "pend", "ctx", "i0", "hidden", "limit")

    def __init__(self, an, node, st):
        self.an, self.node, self.pc, self.ov = an, node, node[0], st.ov
        self.own, self.stack = False, False
        self.pend, self.ctx, self.i0 = st.pend, st.ctx, bool(st.regs[10] & 1)
        self.hidden = an.unmapped.get(self.pc, 0)
        self.limit = None

    def byte(self, a):
        if self.hidden >> a & 1:
            return TOP8
        v = self.ov.get(a)
        if v is None:
            self.an.readers[a].add(self.node)
            return self.an.vs(a)
        return v

    def word(self, lo, hi):
        return word(self.byte(lo), self.byte(hi))

    def load(self, addrs):
        if is_single(addrs):
            return self.byte(addrs.bit_length() - 1)
        if addrs & self.hidden:
            return TOP8
        out = 0
        for a, v in self.ov.items():
            if addrs >> a & 1:
                out |= v
                addrs &= ~(1 << a)
        return out | self.an.gather(addrs, self.node) if addrs else out

    def store(self, addrs, vals):
        an = self.an
        if self.limit is not None:
            if addrs & ~self.limit:
                an.unresolved.add(self.pc)
            addrs &= self.limit
        if addrs != TOP16:
            addrs &= ~self.hidden
            if not addrs:
                return
        rec = an.stores.setdefault(self.pc, [0, 0, set()])
        rec[0] |= addrs
        rec[1] |= vals
        if addrs == TOP16:
            an.unresolved.add(self.pc)
            return
        if an.widen and not is_single(vals):
            vals = TOP8
        self.stack |= bool(addrs >> 0x100 & TOP8)
        if not self.own:
            self.ov, self.own = dict(self.ov), True
        if (addrs, vals) not in rec[2]:
            rec[2].add((addrs, vals))
            an.scatter(bits(addrs), vals)
        if is_single(addrs) and not addrs & an.shared:
            self.ov[addrs.bit_length() - 1] = vals
        else:
            for a in [a for a in self.ov if addrs >> a & 1]:
                self.ov[a] |= vals
        if addrs & an.vmask:
            for a in bits(addrs & an.vmask).tolist():
                an.vector_store(self, a)


class Analysis:
    """The fixpoint's tables and worklist, the reference of ``_native.NativeSmc``."""

    def __init__(self, image, sp, vectors, unmapped, stored, code, widen, shared):
        self.image = image
        self.shared = shared
        self.widen = widen
        self.code = code
        self.stored = stored
        self.unmapped = unmapped
        self.sp = sp
        self.vectors = tuple(vectors)
        self.vbase = {(v + k) & 0xFFFF: v for v in self.vectors for k in (0, 1)}
        self.vmask = from_values(set(self.vbase), 2) if self.vbase else 0
        self.handlers = defaultdict(set)
        self.taken = set()
        self.chain = set()
        self.pairs = defaultdict(set)
        self.exposed = set()
        self.written = {}
        self.readers = defaultdict(set)
        self.wide = {}
        self.vsm = np.zeros((0x10000, 0x100), bool)
        self.vsm[np.arange(0x10000), self.image] = True
        self.trust = self.vsm.copy()
        self.page = self.vsm.reshape((0x100, 0x100, 0x100)).any(1)
        self.data = np.zeros(0x10000, bool)
        self.states = {}
        self.work = []
        self.queued = set()
        self.starts = defaultdict(int)
        self.edges = set()
        self.branches = defaultdict(int)
        self.stores = {}
        self.unresolved = set()
        self.transfers = defaultdict(int)
        self.opcodes = defaultdict(int)
        self.executed = defaultdict(int)
        self.observed = defaultdict(int)

    def vs(self, a):
        return (1 << int(self.image[a])) | self.written.get(a, 0)

    def gather(self, addrs, node):
        """Union of the global value sets at the addresses in 16-bit set ``addrs``, read by
        ``node``: whole pages from the page summaries, the rest address by address."""
        raw = np.frombuffer(addrs.to_bytes(0x2000, "little"), np.uint8).reshape(0x100, 0x20)
        used, full = raw.any(1), (raw == 0xFF).all(1)
        self.wide[node] = self.wide.get(node, 0) | addrs
        out = self.page[full].any(0)
        part = np.flatnonzero(used & ~full)
        if part.size:
            offs = np.unpackbits(raw[part], axis=1, bitorder="little")
            out |= self.vsm[((part << 8)[:, None] + np.arange(0x100))[offs.astype(bool)]].any(0)
        return from_bool(out)

    def scatter(self, arr, vals):
        """Add ``vals`` to the global value sets at addresses ``arr``."""
        vb = bits(vals)
        grow = ~self.vsm[arr][:, vb].all(1)
        if is_single(vals):
            grow |= ~self.trust[arr, vb[0]]
            self.trust[arr, vb[0]] = True
        else:
            grow |= ~self.data[arr]
            self.data[arr] = True
        grown = arr[grow]
        if not grown.size:
            return
        self.vsm[grown[:, None], vb] = True
        self.page[(grown >> 8)[:, None], vb] = True
        for a in grown.tolist():
            self.written[a] = self.written.get(a, 0) | vals
            for k in self.readers[a]:
                self._enqueue(k)
        grown = from_values(grown, 2)
        for k, addrs in self.wide.items():
            if addrs & grown:
                self._enqueue(k)

    def _enqueue(self, node):
        if node not in self.queued:
            self.queued.add(node)
            heapq.heappush(self.work, node)

    def add(self, pc, st):
        """Join ``st`` into the state of ``pc`` for its innermost pending return address."""
        node = (pc, st.rets[min(st.rets)] if st.rets else -1)
        old = self.states.get(node)
        if old is not None:
            st = _join(old, st)
            if st == old:
                return
        self.states[node] = st
        self._enqueue(node)

    def seed(self, addr):
        """Enter ``addr`` in an unknown context: any registers, stack pointer and stack."""
        self.add(addr, _State(tuple(_registers({})), {}, {}, {}, frozenset()))

    def entry(self, addr, opts, vector=None):
        """Enter ``addr`` with registers ``opts`` under a ``call`` frame, or an interrupt
        frame whose pushes are a store site of ``vector`` (when given) of any byte."""
        regs = _registers(opts)
        sp, irq = self.sp, bool(opts.get("irq", False))
        regs[3] = 1 << sp
        ret = RETURN if irq else (RETURN - 1) & 0xFFFF
        frame = [1 << (ret >> 8), 1 << (ret & 0xFF)] + [TOP8] * irq
        ov = {}
        for k, v in enumerate(frame):
            a = 0x100 | ((sp + len(frame) - k) & 0xFF)
            ov[a] = v
            self.scatter(np.array([a]), v)
        if irq:
            regs[10] = 2
        if vector is not None:
            addrs = from_values([0x100 | ((sp + k) & 0xFF) for k in (1, 2, 3)], 2)
            rec = self.stores.setdefault(vector, [0, 0, set()])
            rec[0] |= addrs
            rec[1] |= TOP8
            self.scatter(bits(addrs), TOP8)
        self.add(addr, _State(tuple(regs), ov, {1 + irq: 1 << ret}, {}, frozenset((addr,))))

    def install(self, mem, v, sites):
        """Install the vector at ``v`` as ``mem`` sees it: constant pairs become interrupt
        entries and chain edges from ``mem``'s entries, data-dependent ones unresolved
        transfers of the writers ``sites``."""
        lo, hi = v, (v + 1) & 0xFFFF
        targets = mem.word(lo, hi)
        if self.data[lo] or self.data[hi]:
            for pc in sites:
                self.transfers[pc] |= targets
            return
        for h in bits(targets).tolist():
            self.chain.update((e, v, h) for e in mem.ctx)
            self.handler(h, v)

    def handler(self, h, v):
        self.interrupt(h, v)
        self.handlers[h].add(v)

    def interrupt(self, h, v):
        """Enter ``h`` in interrupt context through vector ``v``."""
        if self.code[h] and (h, v) not in self.taken:
            self.taken.add((h, v))
            self.entry(h, {"irq": True}, v)

    def vector_store(self, mem, a):
        """A store to vector byte ``a``: completes a pending pair, updates a pair whose partner
        was written on the path, or leaves the byte pending its partner."""
        v = self.vbase[a]
        k = a - v & 0xFFFF
        mem.pend = dict(mem.pend)
        firsts = mem.pend.pop((v, 1 - k), None)
        if firsts is not None:
            for f in firsts:
                self.pairs[(f, v)].add(mem.pc)
        elif (v + 1 - k) & 0xFFFF not in mem.ov:
            mem.pend[(v, k)] = mem.pend.get((v, k), frozenset()) | {mem.pc}
            if not mem.i0:
                return
            self.exposed.add((mem.pc, v))
        self.install(mem, v, (mem.pc,))

    def release(self, mem, exposed):
        """Install the pending vectors of ``mem`` where an interrupt may be taken (``exposed``)
        or at an exit."""
        for (v, _), firsts in mem.pend.items():
            if exposed:
                self.exposed.update((f, v) for f in firsts)
            self.install(mem, v, firsts)

    def const(self, mem, a):
        """Values of byte ``a`` from the image or constant stores; none once a computed
        value may be stored there."""
        self.readers[a].add(mem.node)
        return 0 if self.data[a] else mem.byte(a) & from_bool(self.trust[a])

    def _word(self, mem, lo, hi):
        return word(self.const(mem, lo), self.const(mem, hi))

    def computed(self, op, mem):
        """Whether an address byte of ``op`` (its operand, or the pointer that names) may hold
        a computed value."""
        cells = [(mem.pc + k) & 0xFFFF for k in range(1, _LEN[op])]
        if _MODE[op] in ("indx", "indy"):
            zp = bits(mem.byte(cells[0]))
            if _MODE[op] == "indx":
                zp = np.add.outer(zp, bits(self.states[mem.node].regs[1])).ravel()
            cells += np.unique(np.add.outer(zp, (0, 1)) & 0xFF).tolist()
        for a in cells:
            self.readers[a].add(mem.node)
        return any(self.data[a] for a in cells)

    def _follow(self, kind, pc, st, mem):
        """Targets of a ``kind`` transfer built from constants only, and the new ``rets``."""
        rets, a1, a2 = st.rets, (pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF
        if kind == "br":
            offs = (bits(self.const(mem, a1)) ^ 0x80) - 0x80
            return from_values((pc + 2 + offs) & 0xFFFF, 2), rets
        if kind == "jmp":
            return self._word(mem, a1, a2), rets
        if kind == "jsr":
            return self._word(mem, a1, a2), _shift(rets, 2, {1: 1 << a2})
        if kind == "jmpind":
            out = 0
            for p in bits(self._word(mem, a1, a2)).tolist():
                out |= self._word(mem, p, (p & 0xFF00) | ((p + 1) & 0xFF))
            return out, rets
        if kind == "brk":
            return self._word(mem, 0xFFFE, 0xFFFF), _shift(rets, 3, {2: 1 << a2})
        if kind == "rts":
            return rot(rets.get(1, 0), 1, 2), _shift(rets, -2)
        if kind == "rti":
            return rets.get(2, 0), _shift(rets, -3)
        return 0, rets

    def process(self, node):
        pc, st = node[0], self.states[node]
        mem = _Mem(self, node, st)
        if st.pend and mem.i0:
            self.release(mem, True)
        if not self.code[pc]:
            regs = _registers({})
            regs[3] = st.regs[3]
            out = _State(tuple(regs), st.ov, st.rets, mem.pend, st.ctx, frozenset())
            self.execute(node, out, _RTS)
            return
        ops = mem.byte(pc)
        self.starts[pc] |= ops
        ok = self.const(mem, pc)
        if ops & ~ok:
            self.opcodes[pc] |= ops & ~ok
        for op in bits(ok).tolist():
            self.execute(node, st, op)

    def execute(self, node, st, op):
        """Run ``op`` at ``node`` from ``st`` and add its successors' states."""
        pc = node[0]
        mem = _Mem(self, node, st)
        kind = template(op).ctrl[0]
        if self.stored is not None and kind == "next" and _MODE[op] in MEM_MODES:
            if self.computed(op, mem):
                mem.limit = self.stored.get(pc, 0)
        self.executed[pc] |= 1 << op
        for k in range(1, _LEN[op]):
            self.executed[(pc + k) & 0xFFFF] |= mem.byte((pc + k) & 0xFFFF)
        origins = {}
        succ = step(op, pc, list(st.regs), mem, origins)
        fo = _carry(st.fo, writes(op), origins)
        if kind == "next":
            d = _PUSH.get(_MN[op], 0)
            follow = None
            rets = _shift(st.rets, d) if d or not mem.stack else {}
            if 3 in writes(op) and not d:
                rets = {}
        else:
            follow, rets = self._follow(kind, pc, st, mem)
        vjmp = kind == "jmpind" and any(
            p in self.vectors
            for p in bits(self._word(mem, (pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF)).tolist()
        )
        for flag, targets, regs in succ:
            if flag != EXEC:
                ctrl = template(op).ctrl
                cut = _refine(regs, fo, ctrl[1], ctrl[2] ^ (flag != TAKEN))
                if cut is None:
                    continue
                regs, sfo = cut
                self.branches[pc] |= flag
            else:
                sfo = fo
            if follow is not None and (kind != "br" or flag == TAKEN):
                if targets & ~follow:
                    self.transfers[pc] |= targets & ~follow
                targets &= follow | self.observed.get(pc, 0)
            if kind in ("rts", "rti") and targets >> RETURN & 1:
                self.edges.add((pc, RETURN))
                targets &= ~(1 << RETURN)
                self.release(mem, False)
            out = _State(tuple(regs), mem.ov, rets, mem.pend, mem.ctx, sfo)
            for t in bits(targets).tolist():
                self.edges.add((pc, t))
                self.add(
                    t,
                    (
                        _State(out.regs, out.ov, rets, out.pend, frozenset((t,)), sfo)
                        if vjmp
                        else out
                    ),
                )

    def observe(self, src, dst):
        self.observed[src] |= 1 << dst

    def started(self, a):
        return a in self.starts

    def run(self, n):
        """``(taken, waiting)`` after at most ``n`` instructions."""
        for k in range(n):
            if not self.work:
                return k, 0
            node = heapq.heappop(self.work)
            self.queued.discard(node)
            self.process(node)
        return n, len(self.work)

    def image_handlers(self):
        """Make each vector's image value an interrupt entry once it is analysed code."""
        new = False
        for v in self.vectors:
            h = int(self.image[v]) | int(self.image[(v + 1) & 0xFFFF]) << 8
            if h in self.starts and v not in self.handlers.get(h, ()):
                self.handler(h, v)
                new = True
        return new

    def tables(self):
        """The tables :func:`_result` reads."""
        regs = {}
        for (pc, _), st in self.states.items():
            old = regs.get(pc)
            regs[pc] = st.regs if old is None else tuple(x | y for x, y in zip(old, st.regs))
        return _Tables(
            self.starts,
            self.opcodes,
            self.branches,
            self.edges,
            {pc: (t, v) for pc, (t, v, _) in self.stores.items()},
            self.unresolved,
            self.transfers,
            self.vs,
            lambda a: self.executed[a],
            self.data,
            regs,
            self.handlers,
            self.chain,
            self.exposed,
            self.pairs,
        )


def _base(op, pc, view):
    """``(index register, base, wrap)`` of the indexed load ``op``, or None."""
    idx = _INDEX.get(_MODE[op]) if op in _LOADS else None
    if idx is None:
        return None
    a1, a2 = (pc + 1) & 0xFFFF, (pc + 2) & 0xFFFF
    base = view.word(a1, a2) if _MODE[op] in _ABS else view.byte(a1)
    if _MODE[op] == "indy" and is_single(base):
        z = base.bit_length() - 1
        base = view.word(z, (z + 1) & 0xFF)
    return (idx[0], base.bit_length() - 1, idx[1]) if is_single(base) else None


def _pin(regs, fo, r, v):
    """``regs`` and flag origins ``fo`` with register ``r`` fixed to ``v``."""
    regs = list(regs)
    regs[r] = keep = 1 << v
    out = {}
    for f, (q, m0, m1) in fo.items():
        if q == r:
            m0, m1 = m0 & keep, m1 & keep
            regs[f] &= bool(m0) | bool(m1) << 1
        out[f] = (q, m0, m1)
    return regs, out


def _splits(tables, op, pc, state, first):
    """``state`` split per value of the index of the indexed load at ``pc`` (whose least
    byte on the unsplit path is ``first``) unless its least byte is written data, the byte
    each split reads appended to its cells."""
    regs, ov, fo, key, cells = state
    idx = _base(op, pc, View(tables.const, tables.m, ov))
    if idx is None or -1 in ov:
        return [state]
    r, base, wrap = idx
    vals = bits(regs[r]).tolist()
    addrs = ((base + np.array(vals)) & wrap).tolist()
    lo = addrs[0]
    if len(vals) > 1 and tables.written[lo] > tables.owned[lo] and lo not in ov:
        return [state]
    own = (pc, base, first)
    out = []
    for v, a in zip(vals, addrs):
        k = a not in ov
        regs2, fo2 = _pin(regs, fo, r, v) if len(vals) > 1 else (regs, fo)
        key2 = key + (v,) if len(vals) > 1 else key
        out.append((regs2, ov, fo2, key2, cells + ((a, own),) * k))
    return out


def fresh(tables, path, split=None, trace=None):
    """:meth:`resolve.Tables._fresh`, a trace appended to ``trace`` when given."""
    states, out, split = [(unknown(), {}, {}, (), ())], [], split or {}
    for i, (pc, flag) in enumerate(path):
        op = int(tables.m[pc])
        t = template(op)
        nxt = []
        for regs, ov, fo, key, cells in (
            s
            for st in states
            for s in (_splits(tables, op, pc, st, split[i]) if i in split else [st])
        ):
            view, origins = View(tables.const, tables.m, ov), {}
            succ = step(op, pc, list(regs), view, origins)
            if trace is not None:
                idx = _base(op, pc, View(tables.const, tables.m, ov))
                first = None
                if idx is not None and regs[idx[0]]:
                    first = (idx[1] + (regs[idx[0]] & -regs[idx[0]]).bit_length() - 1) & idx[2]
                trace.append((view.reads, view.writes, first))
            fo = _carry(fo, writes(op), origins)
            if i == len(path) - 1:
                tg = 0
                for f, targets, _ in succ:
                    tg |= 0 if f == FALLTHRU else targets
                out.append((key, tg, cells))
                continue
            for f, targets, regs2 in succ:
                cut = (regs2, fo)
                if f != EXEC:
                    cut = _refine(tuple(regs2), fo, t.ctrl[1], t.ctrl[2] ^ (f != TAKEN))
                if f == flag and targets >> path[i + 1][0] & 1 and cut is not None:
                    nxt.append((list(cut[0]), view.ov, cut[1], key, cells))
        states = nxt
        if len(states) > resolve.SPLITS:
            return []
    return out
