# Deity Informant Analysis

Generic dataflow, graph traversal and integer domains for Linux, Python 3.12+ and Rust.

```sh
pip install deity-informant-analysis
```

```python
from deity_informant_analysis import Graph, solve
from deity_informant_analysis.lattice import Bits

graph = Graph([0, 1, 2], {0: [1], 1: [1, 2]}, [0])
result = solve(graph, Bits(), lambda node, seen: [(None, seen | (1 << node))], {0: 0})
assert result.IN[2] == 0b11
```

Rust modules include `worklist`, `bitmap` and `known`. See the [analysis contract](docs/flow.md) for semantics, validation and build instructions.
