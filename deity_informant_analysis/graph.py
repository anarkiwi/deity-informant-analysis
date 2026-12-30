"""Traversal, basic blocks and control dependence on arbitrary hashable nodes."""

import collections
from functools import cached_property
import networkx as nx


class Graph:  # pylint: disable=too-many-instance-attributes
    """Nodes in order with their ``forms`` and ``succ``; ``entries``; ``calls`` ``{node:
    (callees, return node)}``; ``rets`` ``{node: callees}``; ``maydef`` ``{callee: regs}``."""

    def __init__(
        self, nodes, succ, entries, forms=None, calls=None, rets=None, maydef=None
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.nodes = list(nodes)
        self.succ = succ
        self.entries = list(entries)
        self.forms = forms if forms is not None else {}
        self.calls = calls or {}
        self.rets = rets or {}
        self.maydef = maydef or {}

    def reversed(self):
        """The graph of the reversed edges (calls as edges, each node's a set), every node an
        entry."""
        pred = collections.defaultdict(set)
        for n in self.nodes:
            for q in self.out(n):
                pred[q].add(n)
        return Graph(self.nodes, pred, self.nodes, self.forms)

    def out(self, n):
        """Every node ``n`` leads to: its successors, then a call's callees and return node."""
        if n in self.calls:
            callees, ret = self.calls[n]
            return [*self.succ.get(n, ()), *callees, ret]
        return self.succ.get(n, ())

    @cached_property
    def pred(self):
        """``{node: [node]}``: the nodes leading to each (:meth:`out`)."""
        pred = collections.defaultdict(list)
        for n in self.nodes:
            for q in self.out(n):
                pred[q].append(n)
        return pred

    @cached_property
    def rpo(self):
        """The nodes in reverse postorder of a depth-first walk from each entry (every entry a
        root), those it misses after them in node order."""
        order, seen = [], set(self.entries)
        for h in self.entries:
            stack = [(h, iter(self.out(h)))]
            while stack:
                n, it = stack[-1]
                q = next(it, None)
                if q is None:
                    order.append(n)
                    stack.pop()
                elif q not in seen:
                    seen.add(q)
                    stack.append((q, iter(self.out(q))))
        return order[::-1] + [n for n in self.nodes if n not in seen]

    @cached_property
    def index(self):
        """``{node: position in rpo}``."""
        return {n: i for i, n in enumerate(self.rpo)}

    @cached_property
    def heads(self):
        """The loop heads: targets of an edge from no earlier node in :attr:`rpo`."""
        ix = self.index
        return frozenset(q for n in self.nodes for q in self.out(n) if q in ix and ix[q] <= ix[n])

    def block(self, n):
        """The straight run through node ``n``: back while each node is its one predecessor's
        one successor, then on likewise, a cycle once round."""
        pred = self.pred

        def straight(a, b):
            return list(self.out(a)) == [b] and pred.get(b) == [a]

        head = n
        while len(pred.get(head, ())) == 1 and straight(pred[head][0], head):
            head = pred[head][0]
            if head == n:
                break
        run, q = [head], head
        while len(targets := self.out(q)) == 1:
            (target,) = targets
            if target == head or pred[target] != [q]:
                break
            q = target
            run.append(q)
        return run

    @cached_property
    def blocks(self):
        """``{head: [node]}``: the straight runs (:meth:`block`) covering the nodes."""
        out, seen = {}, set()
        for n in self.nodes:
            if n not in seen:
                run = self.block(n)
                seen.update(run)
                out.setdefault(run[0], run)
        return out


class UnionFind:
    """Union-find with offsets: ``find(v)`` is ``(root, d)`` with ``v`` at offset ``d`` of the
    root's region; ``union(a, b, d)`` places ``b`` at offset ``d`` of ``a``."""

    def __init__(self):
        self.parent = {}

    def find(self, v):
        """``(root, offset)`` of ``v``."""
        root, distance = v, 0
        while root in self.parent:
            root, offset = self.parent[root]
            distance += offset
        remaining = distance
        while v != root:
            parent, offset = self.parent[v]
            self.parent[v] = (root, remaining)
            remaining -= offset
            v = parent
        return root, distance

    def union(self, a, b, d=0):
        """Merge; False when ``b`` is already in ``a``'s region at another offset."""
        (ra, da), (rb, db) = self.find(a), self.find(b)
        if ra == rb:
            return db - da == d
        if da + d - db >= 0:
            self.parent[rb] = (ra, da + d - db)
        else:
            self.parent[ra] = (rb, db - da - d)
        return True

    def groups(self, items):
        """``{root: {item: offset}}`` over ``items``."""
        out = collections.defaultdict(dict)
        for v in items:
            r, d = self.find(v)
            out[r][v] = d
        return dict(out)


def control_dependence(edges, exit_=object()):
    """``{node: {branch}}``: the nodes with two or more successors in the graph of ``edges``
    (``(src, dst)`` pairs) each node is directly control dependent on, by the postdominator
    tree with the virtual exit ``exit_`` after every node without successors."""
    g = nx.DiGraph()
    g.add_edges_from(edges)
    rg = nx.DiGraph()
    rg.add_nodes_from(g)
    rg.add_node(exit_)
    rg.add_edges_from((v, u) for u, v in g.edges)
    rg.add_edges_from((exit_, n) for n in g if g.out_degree(n) == 0)
    ipdom = nx.immediate_dominators(rg, exit_)
    cd = collections.defaultdict(set)
    for b in g:
        if g.out_degree(b) < 2:
            continue
        for s in g.successors(b):
            p = s
            while p not in (ipdom.get(b), exit_, None):
                cd[p].add(b)
                p = ipdom.get(p)
    return dict(cd)
