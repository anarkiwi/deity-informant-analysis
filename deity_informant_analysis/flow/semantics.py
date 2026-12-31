"""Bind the NMOS provider's opcode roles and dependencies to program locations.

Slots: ``("L", k)`` the k-th loaded data byte, ``("S", k)`` the k-th stored one, ``("O", off)``
an operand byte; :func:`instance` binds them at an instruction (docs/flow.md, *Semantics*).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from deity_informant_6502 import isa, provider

__all__ = [
    "DERIVED",
    "REGISTERS",
    "Role",
    "UNKNOWN",
    "deps",
    "expressions",
    "instance",
    "of",
    "role",
    "roles",
]

#: P-Code register offset to its name, flags without the ``F``.
REGISTERS = isa.REGISTER_NAMES
DATA = ("A", "X", "Y")
#: Mnemonics whose value outputs are new values, not a copy of an input's: value semantics.
DERIVED = frozenset(
    {"AND", "ORA", "EOR", "ASL", "LSR", "ROL", "ROR", "BIT"}
    | {"ANC", "ALR", "ARR", "SBX", "SLO", "SRE", "RLA", "RRA"}
)


class Role(NamedTuple):
    """An opcode's roles (docs/flow.md, *Semantics*): what it reads, writes, loads, stores,
    its stack use, control kind and value class."""

    mn: str
    mode: str
    len: int
    reads: frozenset
    writes: frozenset
    loads: int
    stores: int
    rmw: bool
    stack: str | None
    ctrl: tuple
    value: str
    arg: object
    compares: bool
    stored: str | None
    mstep: int = 0
    wild: bool = False
    const: tuple = ()


def _name(off):
    return REGISTERS.get(off, f"r{off}")


@lru_cache(maxsize=256)
def _facts(op):
    """Cache the provider's dependency graph and the full control descriptor."""
    raw = provider.semantics(op)
    meta = Role(**{**raw["role"], "ctrl": isa.template(op).ctrl})
    return meta, raw["deps"], tuple(raw["addrs"]), raw["trees"]


@lru_cache(maxsize=256)
def _addressed(op):
    """Propagate address dependencies through earlier loads in transfer order."""
    _, outs, addrs, _ = _facts(op)
    loads = {}

    def expand(inputs):
        return inputs.union(*(loads[x] for x in inputs if x in loads))

    accesses = []
    for store, slot, inputs in addrs:
        sources = expand(inputs)
        if not store:
            loads[slot] = sources
        accesses.append((store, slot, sources))
    return {out: expand(inputs) for out, inputs in outs.items()}, tuple(accesses)


@lru_cache(maxsize=None)
def expressions(op):
    """``{output: tree}`` of ``op``: each register, flag and stored byte (``("S", k)``) it sets
    as the P-Code operations ``(mnemonic, *trees)`` over its registers ``("r", name)``, data
    bytes ``("L", k)``, operand bytes ``("O", offsets)`` and constants ``("c", value)``. A
    result the decimal flag selects is one node ``(mnemonic of op, *inputs)``, its carry and
    overflow ``("carry", node)`` and ``("overflow", node)``."""
    _, outs, _, trees = _facts(op)
    if not any(o in ("A", "C") and "D" in ins for o, ins in outs.items()):
        return trees
    leaf = {x: ("O", (x[1],)) if x[0] == "O" else x for x in outs["A"] if isinstance(x, tuple)}
    got = (isa.OPCODES[op][0], ("r", "A"), *leaf.values(), ("r", "C"))
    zero = ("c", 0)
    return {
        **trees,
        "A": got,
        "Z": ("INT_EQUAL", got, zero),
        "N": ("INT_NOTEQUAL", ("INT_AND", got, ("c", 0x80)), zero),
        "C": ("carry", got),
        "V": ("overflow", got),
    }


def deps(op):
    """``(outs, addrs)`` of ``op``: ``{output: inputs}`` in the order its P-Code sets them (a
    branch's condition as ``"PC"``), and ``[(store, slot, address inputs)]`` per data byte."""
    _, outs, addrs, _ = _facts(op)
    return outs, list(addrs)


def instance(op, loads, stores, operands, *, addressed=False):
    """``({output: {inputs}}, [(store, location, {inputs}, [loaded inputs])])`` of ``op`` with
    its load and store slots at ``loads`` and ``stores`` (a slot past them is none) and its
    operand bytes ``{offset: location}``; the address's loaded inputs in slot order. A loaded
    value depends on the bytes it reads, and with ``addressed`` on its address's inputs too
    (the explicit flow without)."""
    outs, addrs = _addressed(op) if addressed else _facts(op)[1:3]

    def bind(x):
        if isinstance(x, tuple):
            kind, k = x
            if kind == "L":
                return loads[k] if k < len(loads) else None
            if kind == "S":
                return stores[k] if k < len(stores) else None
            return operands.get(k)
        return x

    def binds(xs):
        return {y for y in map(bind, xs) if y is not None}

    defs = {}
    for o, ins in outs.items():
        b = bind(o)
        if b is not None:
            defs[b] = binds(ins)
    acc = []
    for store, slot, ins in addrs:
        at = bind(slot)
        if at is not None:
            ptr = sorted(x[1] for x in ins if isinstance(x, tuple) and x[0] == "L")
            acc.append((store, at, binds(ins), [loads[k] for k in ptr if k < len(loads)]))
    return defs, acc


def role(op):
    """Provider role with the complete control descriptor of the instruction template."""
    return _facts(op)[0]


@lru_cache(maxsize=None)
def of(mn, mode):
    """The :class:`Role` of the opcodes of mnemonic ``mn`` in ``mode`` (``?``: unknown)."""
    op = opcode(mn, mode)
    return UNKNOWN if op is None else role(op)


def roles():
    """Every opcode's :class:`Role`."""
    return [role(op) for op in range(256)]


#: The role of an instruction whose opcode is unknown: it may write every register.
UNKNOWN = Role(
    "?", "impl", 1, frozenset(), frozenset(), 0, 0, False, None, ("next",), "?", None, False, None
)


#: The value inputs of :func:`values`: registers, ``M`` the data byte, flags.
BYTE_INPUTS = ("A", "X", "Y", "SP", "M")
FLAG_INPUTS = ("C", "Z", "I", "D", "V", "N")
INPUTS = BYTE_INPUTS + FLAG_INPUTS
#: The value outputs: registers, flags and ``S`` the stored byte.
OUTPUTS = ("A", "X", "Y", "SP", "C", "Z", "I", "D", "V", "N", "S")
SIZE = {**dict.fromkeys(BYTE_INPUTS + ("S",), 256), **dict.fromkeys(FLAG_INPUTS, 2)}
#: The most entries an output's table holds.
TABLE = 1 << 18
INDIRECT = ("indx", "indy", "ind")
_NP = {
    "INT_ADD": np.add,
    "INT_SUB": np.subtract,
    "INT_AND": np.bitwise_and,
    "INT_OR": np.bitwise_or,
    "INT_XOR": np.bitwise_xor,
    "INT_LEFT": np.left_shift,
    "INT_RIGHT": np.right_shift,
    "INT_EQUAL": np.equal,
    "INT_NOTEQUAL": np.not_equal,
    "INT_LESS": np.less,
    "INT_LESSEQUAL": np.less_equal,
}


class Values(NamedTuple):
    """An opcode's value semantics compiled from its P-Code (docs/flow.md, *Values*): ``outs``
    ``{output: inputs}`` (None: unmodelled, any value), ``m`` where ``M`` comes from (``imm``
    the operand byte, ``load`` the data load, ``stack`` the pulled byte, None none), ``steps``
    the compiled ops and ``inputs`` the inputs some output reads, in :data:`INPUTS` order."""

    inputs: tuple
    outs: dict
    m: str | None
    steps: tuple
    slots: dict


def _vkey(vn):
    return (vn[0], vn[1])


@lru_cache(maxsize=None)
def values(op):  # pylint: disable=too-many-locals,too-many-branches
    """The :class:`Values` of opcode ``op``, compiled from its P-Code (:func:`isa.template`)."""
    t = isa.template(op)
    dummy = isa.bus_only(t.ops)
    mode = isa.OPCODES[op][1]
    env, dep, steps, loads, stores = {}, {}, [], [], []
    nslot = 0

    def slot():
        nonlocal nslot
        nslot += 1
        return nslot - 1

    def read(vn, at):
        """``(operand, inputs)`` of varnode ``vn`` read at ``at``."""
        if vn[0] == "c":
            if at in t.prov:
                srcs, fn = t.prov[at]
                name = "M" if mode == "imm" and srcs == (1,) and fn == "id" else "O"
                return ("in", name), frozenset((name,))
            return ("k", vn[1] & ((1 << (8 * vn[2])) - 1)), frozenset()
        k = _vkey(vn)
        if k in env:
            return env[k], dep[k]
        if vn[0] == "r":
            name = _name(vn[1])
            return ("in", name), frozenset((name,))
        return ("k", 0), frozenset()

    for i, (mn, dst, ins) in enumerate(t.ops):
        if i in dummy:
            continue
        if mn == "STORE":
            stores.append(read(ins[1], (i, 1)))
            continue
        if mn == "LOAD":
            _, adeps = read(ins[0], (i, 0))
            name = f"L{len(loads)}"
            loads.append((name, adeps))
            got, d = ("in", name), frozenset((name,))
        elif mn in ("COPY", "INT_ZEXT"):
            got, d = read(ins[0], (i, 0))
        else:
            a, da = read(ins[0], (i, 0))
            b, db = read(ins[1], (i, 1))
            s = slot()
            steps.append((s, mn, a, b, ins[0][2], dst[2]))
            got, d = ("v", s), da | db
        env[_vkey(dst)], dep[_vkey(dst)] = got, d
    outs = {}
    for k, v in env.items():
        if k[0] == "r" and _name(k[1]) in OUTPUTS:
            outs[_name(k[1])] = (v, dep[k])
    if len(stores) == 1:
        outs["S"] = stores[0]
    m = "imm" if mode == "imm" else None
    rename = {}
    if loads:
        if mode in INDIRECT:
            data = [n for n, ad in loads if any(x[0] == "L" for x in ad)]
        else:
            data = [n for n, _ in loads]
        if len(data) == 1:
            rename[data[0]] = "M"
            m = "stack" if "SP" in dict(loads)[data[0]] else "load"
    compiled, slots = {}, {}
    for o, (v, d) in outs.items():
        d = frozenset(rename.get(x, x) for x in d)
        if not d <= set(INPUTS):
            compiled[o] = None
            continue
        compiled[o] = tuple(x for x in INPUTS if x in d)
        slots[o] = v if v[0] != "in" else ("in", rename.get(v[1], v[1]))
    used = {x for d in compiled.values() if d for x in d}
    steps, slots = _live(
        [(s, mn, _renamed(a, rename), _renamed(b, rename), i, o) for s, mn, a, b, i, o in steps],
        slots,
    )
    if not any(x == "M" for d in compiled.values() if d for x in d):
        m = None
    return Values(tuple(x for x in INPUTS if x in used), compiled, m, steps, slots)


def _live(steps, slots):
    """``steps`` and ``slots`` with only the steps some slot needs, numbered in order, so two
    opcodes of one value semantics compile alike."""
    need = {v[1] for v in slots.values() if v[0] == "v"}
    for s, _, a, b, _, _ in reversed(steps):
        if s in need:
            need.update(x[1] for x in (a, b) if x[0] == "v")
    num = {s: k for k, s in enumerate(s for s, *_ in steps if s in need)}

    def renum(x):
        return ("v", num[x[1]]) if x[0] == "v" else x

    kept = tuple((num[s], mn, renum(a), renum(b), i, o) for s, mn, a, b, i, o in steps if s in need)
    return kept, {o: renum(v) for o, v in slots.items()}


def _renamed(x, rename):
    return ("in", rename.get(x[1], x[1])) if x[0] == "in" else x


def evaluate(op, env, outs=None):
    """``{output: array}`` of opcode ``op``'s modelled outputs (or of ``outs``) over the input
    arrays ``env`` ``{input: array}`` (broadcast together), by its compiled P-Code (:func:`values`).
    """
    v = values(op)
    want = [o for o, d in v.outs.items() if d is not None and (outs is None or o in outs)]
    return _run(v.steps, {o: v.slots[o] for o in want}, env)


def _run(steps, slots, env):
    """Per output of ``slots`` its value from running ``steps`` over the input arrays ``env``."""
    vals = {}

    def get(x):
        if x[0] == "k":
            return np.int32(x[1])
        if x[0] == "in":
            return np.asarray(env.get(x[1], 0), dtype=np.int32)
        return vals[x[1]]

    for s, mn, a, b, insize, outsize in steps:
        x, y = get(a), get(b)
        if mn == "INT_CARRY":
            got = (x + y) >= (1 << (8 * insize))
        else:
            got = _NP[mn](x, y)
        vals[s] = np.asarray(got, dtype=np.int32) & ((1 << (8 * outsize)) - 1)
    return {o: get(x) for o, x in slots.items()}


@lru_cache(maxsize=None)
def _tables(op):
    """Per output of ``op`` whose inputs span at most :data:`TABLE` combinations its table."""
    v = values(op)
    small = tuple(
        (o, axes, v.slots[o])
        for o, axes in v.outs.items()
        if axes is not None and math.prod(SIZE[a] for a in axes) <= TABLE
    )
    return _compiled(v.steps, small)


@lru_cache(maxsize=None)
def _compiled(steps, small):
    """The tables of the outputs ``small`` ``((output, axes, slot))`` of ``steps``, shared by
    the opcodes of one value semantics."""
    axes = tuple(a for a in INPUTS if any(a in d for _, d, _ in small))
    grid = dict(zip(axes, np.indices([SIZE[a] for a in axes], sparse=True)))
    got = _run(steps, {o: x for o, _, x in small}, grid)
    out = {}
    for o, d, _ in small:
        g = np.broadcast_to(got[o], [SIZE[a] for a in axes])
        index = tuple(slice(None) if a in d else 0 for a in axes)
        out[o] = np.ascontiguousarray(g[index], dtype=np.uint8)
    return out


def table(op, out):
    """Output ``out`` of opcode ``op`` over every member of its inputs: an array with one axis
    per input (``values(op).outs[out]``, each :data:`SIZE` long); None where unmodelled or
    larger than :data:`TABLE`."""
    return _tables(op).get(out)


#: The most input combinations :func:`image` enumerates; past it every output is any value.
LIMIT = 1 << 20
#: The flags a branch tests, and the registers they may be related to.
BRANCH_FLAGS = ("C", "Z", "N", "V")
DATA_REGS = DATA


def members(name, s):
    """The members of value set ``s`` of input ``name``: a byte set's bytes, a flag's values
    (bit ``w`` of ``s`` for value ``w``)."""
    if SIZE[name] == 2:
        return np.array([w for w in (0, 1) if s >> w & 1], dtype=np.intp)
    b = np.frombuffer(s.to_bytes(32, "little"), dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(b, bitorder="little"))


def top(name):
    """Every value of output or input ``name``."""
    return 3 if SIZE[name] == 2 else (1 << 256) - 1


@lru_cache(maxsize=None)
def _kin(op):
    """The first opcode of ``op``'s value semantics (its inputs, outputs and compiled steps)."""
    key, mn = _semantics(op), isa.OPCODES[op][0]
    return next(k for k in range(256) if isa.OPCODES[k][0] == mn and _semantics(k) == key)


@lru_cache(maxsize=None)
def _semantics(op):
    """The value semantics of ``op`` as a key: its inputs, outputs and compiled steps."""
    v = values(op)
    return v.inputs, tuple(v.outs.items()), v.steps, tuple(v.slots.items())


def _rels(v):
    """Per branch flag ``F`` an output of :class:`Values` ``v`` reads inputs for and data
    register ``R`` related to it, ``(F, R)``: ``R`` an output reading an input ``F`` reads, or
    an input ``F`` reads that is no output."""
    out = []
    for f in BRANCH_FLAGS:
        if v.outs.get(f) is None:
            continue
        for r in DATA_REGS:
            if r in v.outs:
                if v.outs[r] is not None and set(v.outs[r]) & set(v.outs[f]):
                    out.append((f, r))
            elif r in v.outs[f]:
                out.append((f, r))
    return tuple(out)


@lru_cache(maxsize=None)
def _native_image(op):
    """``(image, outputs, relations)``: the native image of opcode ``op``'s :class:`Values`,
    its outputs' names and its relations ``(flag, register)`` (:func:`_rels`)."""
    from .. import _native  # pylint: disable=import-outside-toplevel

    v = values(op)
    ix = {a: k for k, a in enumerate(v.inputs)}

    def arg(x):
        if x[0] == "in":
            return ("in", ix[x[1]]) if x[1] in ix else ("k", 0)
        return x

    names = tuple(v.outs)
    steps = [(s, mn, arg(a), arg(b), i, o) for s, mn, a, b, i, o in v.steps]
    outs = [
        (
            None if v.outs[o] is None else [ix[a] for a in v.outs[o]],
            arg(v.slots[o]) if o in v.slots else ("k", 0),
            SIZE.get(o) == 2,
        )
        for o in names
    ]
    rels = _rels(v)
    spec = [
        (names.index(f), r in v.outs, names.index(r) if r in v.outs else ix[r]) for f, r in rels
    ]
    return _native.Image([SIZE[a] for a in v.inputs], steps, outs, spec), names, rels


def image(op, sets):
    """``(outs, rel)`` of opcode ``op`` from the value sets ``sets`` of its inputs
    (``values(op).inputs``; a byte's a 256-bit set, a flag's two bits): ``outs`` per output its
    values, ``rel`` per written branch flag ``F`` and register ``R`` it depends on with ``R``,
    ``(P0, P1)`` the values ``R`` holds after it where ``F`` is 0 and 1 (the flag's preimage).
    No values for some input give none of any output; more combinations than :data:`LIMIT`
    every value of each and no ``rel``."""
    return _image(_kin(op), sets)


@lru_cache(maxsize=1 << 16)
def _image(op, sets):
    """:func:`image` of the first opcode ``op`` of its value semantics."""
    img, names, rels = _native_image(op)
    outs, rel = img.image(sets)
    return dict(zip(names, outs)), dict(zip(rels, rel))


def outputs(op, out, many):
    """Output ``out`` of opcode ``op`` from each tuple of input value sets of list ``many``, as
    :func:`image` gives it."""
    img, names, _ = _native_image(_kin(op))
    return img.outputs(names.index(out), many)


@lru_cache(maxsize=None)
def opcode(mn, mode):
    """The first opcode of mnemonic ``mn`` in ``mode``, None for none."""
    for op in range(256):
        if isa.OPCODES[op] == (mn, mode):
            return op
    return None
