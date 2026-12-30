"""Where a program's returns go, by the depth of the stack in each routine's frame (docs/flow.md,
*Returns*)."""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from .semantics import of

__all__ = ["Returns", "returns", "stacked"]

_POPS = {"rts": 0, "rti": 1}
_REACH = {"abs": 1, "absx": 0x100, "absy": 0x100}


#: The modes of a store whose address its operand does not tell.
INDIRECT = ("indx", "indy", "ind")


class Returns(NamedTuple):
    """``lands`` ``{return: ((node, depth), ...)}``: every node a return goes to and the bytes
    its routine then has stacked (None: unknown), of the returns for which both are found;
    ``rets`` ``{return: routines}``: those whose frame it may return from, by the call they were
    entered by where the stack is as that left it; ``astray`` the routines that reach, calls
    followed, a return which may not go past the call its routine was entered by."""

    lands: dict
    rets: dict
    astray: frozenset


def stacked(mode, opd):
    """Whether a store in ``mode`` of operand ``opd`` (None: unknown) may write the stack page,
    whatever its index holds."""
    if mode in ("zp", "zpx", "zpy"):
        return False
    if opd is None or mode not in _REACH:
        return True
    return 0x100 <= opd < 0x200 or (0x100 - opd & 0xFFFF) < _REACH[mode]


def _steps(forms, spared):
    """The bytes each of ``forms`` adds to the stack, None where that is unknown."""
    out = set()
    for mn, mode, opd in forms:
        r = of(mn, mode)
        hits = r.stores and not spared and (r.wild or stacked(mode, opd))
        lost = mn == "?" or r.value == "sp" or hits
        out.add(None if lost else {"push": 1, "pull": -1}.get(r.stack, 0))
    return out


class _Frames:
    """The depth of the stack at each node in the frame of each routine reaching it."""

    def __init__(self, graph, spares):
        self.g, self.spares = graph, spares
        self.depth, self.todo = {}, []
        self.callers = defaultdict(set)
        self.kinds = {}
        for n, fs in graph.forms.items():
            kind = {of(mn, mode).ctrl[0] for mn, mode, _ in fs if mn != "?"} & _POPS.keys()
            if kind and not graph.succ.get(n):
                self.kinds[n] = kind

    def put(self, f, n, d):
        """Node ``n`` is reached at depth ``d`` in the frame of ``f`` (None: no known frame)."""
        d = None if f is None else d
        if n not in self.g.forms or self.depth.get((f, n), self) in (d, None):
            return
        self.depth[f, n] = None if (f, n) in self.depth else d
        self.todo.append((f, n))

    def solve(self):
        """Follow every path; False where a return may go anywhere."""
        for e in self.g.entries:
            self.put(e, e, 0)
        while True:
            while self.todo:
                self.step(*self.todo.pop())
            for f, n in [k for k in self.depth if k[1] in self.kinds]:
                to = self.landings(f, n)
                if to is None and n not in self.g.lands:
                    return False
                for h, q, d in [(None, q, None) for q in self.g.lands[n]] if to is None else to:
                    self.put(h, q, d)
            if not self.todo:
                return True

    def step(self, f, n):
        """Propagate the depth at ``n`` in the frame of ``f`` to the nodes it leads to."""
        g, d = self.g, self.depth[f, n]
        if n in g.calls:
            callees, back = g.calls[n]
            for c in callees:
                self.callers[c].add((f, n))
                self.put(c, c, 0)
            self.put(f, back, d)
            return
        if n in self.kinds:
            return
        for by in _steps(g.forms[n], n in self.spares):
            jumped = any(of(mn, mode).ctrl[0] in _POPS for mn, mode, _ in g.forms[n] if mn != "?")
            lost = d is None or by is None or jumped or by > 0 > d
            to = None if lost else d + by
            for q in g.succ.get(n, ()):
                self.put(f, q, to)

    def strays(self, f, n):
        """Whether the return ``n`` may not go past the call ``f`` was entered by."""
        return self.depth[f, n] != 0 or "rti" in self.kinds[n] and f in self.callers

    def landings(self, f, n):
        """``{(routine, node, depth)}`` the return ``n`` goes to from the frame of ``f``, None
        where that is unknown."""
        out, seen, todo = set(), set(), []
        d = self.depth[f, n]
        for kind in self.kinds[n]:
            if kind == "rts" or d != 0 or f in self.callers:
                todo.append((f, None if d is None else d - _POPS[kind]))
        while todo:
            f, d = todo.pop()
            if (f, d) in seen:
                continue
            seen.add((f, d))
            cut = d is not None and d % 2 and d < 0 and f in self.g.entries
            if d is None or cut or d > 0 and n not in self.g.lands:
                return None
            if d > 0:
                out.update((f, q, d - 2) for q in self.g.lands[n])
                continue
            for h, c in self.callers.get(f, ()):
                at = self.depth[h, c]
                if d == 0:
                    out.add((h, self.g.calls[c][1], at))
                else:
                    todo.append((h, None if at is None else at + 2 + d))
        return out


def returns(graph, spares=()):
    """:class:`Returns` of ``graph``, ``spares`` its stores that leave the stack page alone. A
    return of unknown target or depth goes to the nodes ``graph.lands`` gives it, from which no
    frame is known; one it does not give may go anywhere, which leaves none of the graph's known."""
    at = _Frames(graph, frozenset(spares))
    whole = at.solve()
    frames = defaultdict(list)
    for f, n in at.depth:
        if n in at.kinds:
            frames[n].append(f)
    astray = {f for n, fs in frames.items() for f in fs if at.strays(f, n)}
    if None in astray:
        astray = {f for f, _ in at.depth}
    todo = list(astray)
    while todo:
        more = {h for h, _ in at.callers.get(todo.pop(), ())} - astray
        astray |= more
        todo += more
    lands, rets = {}, dict(graph.rets)
    for n, fs in frames.items() if whole else ():
        if called := at.callers.keys() & set(fs):
            rets[n] = rets.get(n, set()) | called
        got = [at.landings(f, n) for f in fs]
        if None not in got:
            merged = {}
            for _, q, d in set().union(*got):
                merged[q] = d if merged.get(q, d) == d else None
            lands[n] = tuple(sorted(merged.items()))
    return Returns(lands, rets, frozenset(astray - {None}))
