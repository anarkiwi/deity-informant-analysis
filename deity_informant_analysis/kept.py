"""What :mod:`.frontier`'s proofs of one program share: each graph, range solution and verdict
made once per its exact inputs (docs/frontier.md, *Kept solutions*)."""

from . import _native
from .flow.graph import Graph, callee_writes

__all__ = ["Kept"]


def _frozen(d):
    """``{key: values}`` ``d`` as a key: equal dicts of equal sets one key."""
    return frozenset((k, frozenset(v)) for k, v in d.items())


def _asked(code):
    """What a solution of :class:`.ranges.Code` ``code`` over a :class:`.flow.memory.CodeOnly`
    depends on besides its graph."""
    m = code.memory
    bounds = frozenset(m.data.items()), frozenset(m.values.items())
    return m.volatile, *bounds, m.spares, m.preempted, code.entry_d


class _Solution:
    """A code's solution gone on to from another, its ``stores``, and those gone on to from it
    by their code's memory and the nodes changed."""

    def __init__(self, rounds, stores=()):
        self.rounds, self.stores, self.after = rounds, stores, {}

    def solve(self, code, changed=()):
        """The :class:`_Solution` of ``code``, the loads at ``changed`` reading more; its
        ``stores`` ``[(pc, value, addresses, exact)]`` those a value reaches: the bytes each may
        store and the addresses it may write (None: any), ``exact`` where its operand alone names
        them."""
        key = _asked(code), tuple(changed)
        if key not in self.after:
            self.after[key] = _Solution(*code.program.stores(code, self.rounds, list(changed)))
        return self.after[key]


def _solved(code, asked):
    """Per ``(branch, flag, value)`` of ``asked`` whether the flag may hold it there in ``code``."""
    return code.program.possible(code, asked)


class Kept:
    """The graphs, solutions and verdicts of the calls given one (``kept``) of
    :func:`.frontier.unreachable` and :func:`.frontier.stored_bits`, which answer the same with
    any or none; dropped with it."""

    def __init__(self):
        self._graphs, self._first, self._verdicts = {}, {}, {}

    def graph(self, image, starts, constant, jumps, sets, entries, lands):
        """:meth:`.flow.graph.Graph.of_lift`'s graph with its callees' writes and the ``lands``
        of its returns."""
        key = image, frozenset(starts), frozenset(constant), _frozen(jumps), _frozen(sets)
        key = *key, tuple(entries), _frozen(lands)
        if key not in self._graphs:
            graph, _ = Graph.of_lift(image, starts, constant, jumps, sets, [], entries)
            graph.maydef, graph.lands = callee_writes(graph), lands
            self._graphs[key] = graph
        return self._graphs[key]

    def _of(self, table, graph, make):
        """``table``'s entry of ``graph``, held with it so that its id is not reused."""
        got = table.get(id(graph))
        if got is None:
            got = table[id(graph)] = graph, make()
        return got[1]

    def first(self, graph):
        """The :class:`_Solution` of nothing yet that every solution of ``graph`` starts from."""
        return self._of(self._first, graph, lambda: _Solution(_native.ranges.Rounds()))

    def possible(self, code, asked):
        """``{(branch, flag, value): bool}`` over ``asked``: whether flag ``flag`` (its place in
        :attr:`.ranges.State.flags`) may hold ``value`` before ``branch`` in ``code``, None where
        nothing reaches it; those not known by one analysis."""
        known = self._of(self._verdicts, code.graph, dict).setdefault(_asked(code), {})
        left = [a for a in asked if a not in known]
        if left:
            known.update(zip(left, _solved(code, left)))
        return {a: known[a] for a in asked}
