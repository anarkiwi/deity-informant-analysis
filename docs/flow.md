# Analysis contract

## Flow

Use a fixed graph of hashable node IDs. An IR `Site` distinguishes instruction variants and mapping labels. Use a tuple of site and context if different call paths require distinct states. Keep successors and callee collections re-iterable and ordered for reproducible traversal. Entries determine traversal roots. Initial states determine reachability. Edges leaving the node set receive no state.

A transfer returns pairs of tag and outgoing state. The optional refinement gets the source, tag, destination, outgoing state and incoming state. It can return `None` to suppress propagation. Use a product or other wrapper for a domain where `None` itself is meaningful as a state. State values must support equality and remain unchanged by callbacks. The solver joins incoming states and queues a node on change. Supply a finite-height domain or a terminating widening. Widening is applied at reverse-postorder loop heads. FIFO and reverse postorder deduplicate pending nodes. LIFO retains every push.

A call maps its node to (callees, continuation). Calls use the summary callbacks instead of the ordinary transfer. A callee receives `enter(state)`. A transfer tagged `"return"` contributes to each exit named by the graph's return mapping. Each changed exit requeues the matching continuations using `leave(caller_state, exit_state, callee)`. Missing or external targets use `unknown(caller_state)`. Backward analysis reverses structural edges including call and continuation edges.

A stopped solve is partial. Only reuse a completed result on the same graph, direction and lattice when facts grow monotonically. Pass additional seeds and identify nodes whose transfers grew with `changed`. Start a fresh solve after graph edits, shrinking facts, changes to assumptions or stopping early. Incremental solves exclude widening and orphan seeds.

## Domains

Python address masks require a size or an output buffer. Spans are half-open by default. Split wrapped spans at the boundary. Strided intervals retain exact members through 256 lattice points. A missing bitmap means conservative membership. Batched folding groups pairs of nonnegative signed 64-bit keys and values without packing them into one integer.

Python byte sets are integer bitmaps. Open maps use `NOTHING` for bottom and an empty mapping for top. Closed maps and tag maps use an empty mapping for bottom and `None` for top. These cases distinguish unreachable, empty and unknown facts. Stack operations preserve bottom.

Rust `bitmap::Bits` holds every subset of the bytes without a precision cap. Shifting rotates the bitmap modulo 256. `known::Kb` tracks known and unknown bits for unsigned values up to four bytes. The value and unknown masks must be disjoint. Contradictory meets and empty intervals yield `None`. The transfer function takes an IR opcode and an output size in bytes. Unsupported operations yield unknown bits.

## Build and compare

Pin the Rust package to the Git tag `v0.1.0`. The optional Python feature builds the shared worklist binding through maturin. For local development in a virtual environment use the following commands.

```sh
cargo test --locked
python -m pip install -e '.[dev]'
pytest -n auto --dist=worksteal
```

Run the same snapshot tool with separate interpreters containing the reference package (cloudchaymber 0.24.0) and candidate package, each with tqdm. The tool enumerates every labelled directed graph on three nodes including loops and disconnected nodes. It records traversal, loop heads, final states and step counts in first-visit order for both directions and all worklist orders.

```sh
"$REFERENCE/bin/python" tools/flow_snapshot.py reference.json --module cloudchaymber.flow
"$CANDIDATE/bin/python" tools/flow_snapshot.py candidate.json
cmp reference.json candidate.json
```

## NMOS queries

Install `deity-informant-analysis[nmos]` for the CPU graph builder in
`flow.graph`, register and operand roles in `flow.semantics`, byte-set
execution in `vsa`, frontier and unreachable-edge queries in `frontier`,
shared proofs in `kept` and full-byte index bounds in `ranges`. `pyproject.toml`
lists these modules under `[tool.boundaries.extras]`. CI imports every other
module from a wheel installed without extras. Index analysis preserves sparse
membership independently of the discovery solver. A1's generic solver and
domains can be used without installing a CPU package. Rust applications
enable `nmos` to include the specialized adapter.

## Whole-program discovery

The Rust entry point is `nmos::discovery::analysis::discover`. The NMOS
module owns the fixpoint linking reachable variants, writes to instruction
bytes, transfer targets, induction and value-set propagation. The host supplies
entry states, volatile ranges, banks and scoped observations. Keep the graph
and mutated access summaries together when passing them to planning. Invalidate
memoized results on changes in inputs or mappings. Field-only refinements
reuse identical VSA inputs within a single session. Layout, lifting and
execution policy remain with the host.

The generic known-bit meet reports incompatible facts as an empty
intersection. During NMOS transfer, a replaced register interval can
invalidate previously tracked bits. Keep the refined interval when those
bits conflict, and intersect when they remain compatible.
