"""The native self-modification fixpoint against its Python reference (``reference.Analysis``),
table by table, and the package on its native engines alone."""

import numpy as np
import pytest
import reference
from asm import assemble

from deity_informant_analysis import vsa
from deity_informant_analysis.flow.graph import LEN, successors
from deity_informant_analysis.vsa import resolve, smc

BLOCK = 24
AT = (0x0800, 0x0900, 0x0010)


def _program(rng):
    """``(memory, starts)`` of random bytes whose operands mostly name the random code."""
    mem = np.zeros(0x10000, np.uint8)
    for a in AT:
        mem[a : a + BLOCK] = rng.integers(0, 256, BLOCK)
        near = rng.integers(0, BLOCK, BLOCK // 4)
        mem[a + near] = rng.choice([0x08, 0x09, 0x00], near.size)
        stores = rng.integers(0, BLOCK, BLOCK // 4)
        mem[a + stores] = rng.choice([0x8D, 0x9D, 0x91, 0xEE, 0x85, 0x20, 0x60, 0x4C], stores.size)
    mem[0xFFFE:0x10000] = 0x00, 0x09
    return mem


def _options(rng):
    """The engines' options: hidden ranges, stores seen, code, widening and what
    a handler may write, each or none."""
    pcs = [a + k for a in AT for k in range(BLOCK)]
    hidden = {}
    if rng.random() < 0.5:
        hidden = {pc: smc._ranges_mask([(0x0900, 0x0908)]) for pc in rng.choice(pcs, 20).tolist()}
    stored = None
    if rng.random() < 0.5:
        stored = {pc: 1 << int(rng.choice(pcs)) for pc in rng.choice(pcs, 20).tolist()}
    code = np.ones(0x10000, bool)
    if rng.random() < 0.5:
        code[:] = np.isin(np.arange(0x10000), pcs)
    shared = [0, smc.TOP16, smc._ranges_mask([(0x0900, 0x0980)])][int(rng.integers(3))]
    return hidden, stored, code, bool(rng.random() < 0.5), shared


def _tables(engine, mem, options, steps):
    """The engine's tables after ``steps`` instructions, value sets by address."""
    an = engine(mem, 0xFD, smc.VECTORS, *options)
    an.entry(AT[0], {"a": {0x60, 0xEA}, "x": {0, 1}})
    an.entry(AT[1], {"irq": True})
    an.seed(AT[2])
    an.observe(AT[0] + 3, AT[1] + 3)
    an.interrupt(AT[1] + 5, 0xFFFA)
    taken = an.run(steps)
    handlers = an.image_handlers()
    taken = (taken, an.run(steps), handlers)
    got = an.tables()._asdict()
    values, executed = got.pop("values"), got.pop("executed")
    plain = {k: dict(v) if isinstance(v, dict) else v for k, v in got.items()}
    plain |= {k: set(map(tuple, plain[k])) for k in ("edges", "chain", "exposed")}
    plain["data"] = [bool(b) for b in plain["data"]]
    plain["unresolved"] = set(plain["unresolved"])
    plain["registers"] = {pc: tuple(r) for pc, r in plain["registers"].items()}
    cells = [int(a) for a in np.flatnonzero(plain["data"])] + list(range(0xA00))
    return taken, plain, [(values(a), executed(a)) for a in cells]


@pytest.mark.parametrize("block", range(8))
def test_random_programs_agree(block):
    for seed in range(block * 12, block * 12 + 12):
        rng = np.random.default_rng(seed)
        mem, options = _program(rng), _options(rng)
        got = _tables(smc._Native, mem, options, 150)
        assert got == _tables(reference.Analysis, mem, options, 150), seed


def test_an_instruction_each_with_its_own_unmapped_range():
    """More distinct ranges than a byte counts."""
    pcs = range(0x0800, 0x0800 + 300)
    mem = np.full(0x10000, 0xEA, np.uint8)
    mem[pcs[-1]] = 0x60
    ranges = {pc: ((0xD000 + k, 0xD001 + k),) for k, pc in enumerate(pcs)}
    mem[pcs[-4] : pcs[-1]] = 0xAD, 0xD000 + 296 & 0xFF, 0xD0 + (296 >> 8)
    found = smc.analyze(mem, {pcs[0]: {"a": {1}}}, unmapped=ranges)
    assert found.regs[pcs[-1]]["a"] == set(range(256))
    del ranges[pcs[-4]]
    assert smc.analyze(mem, {pcs[0]: {"a": {1}}}, unmapped=ranges).regs[pcs[-1]]["a"] == {0xEA}


@pytest.mark.parametrize("name", "axyczidvn")
def test_an_entry_of_no_machine_state_is_refused(name):
    mem = np.full(0x10000, 0x60, np.uint8)
    with pytest.raises(ValueError, match=f"entry's {name} is given no values"):
        smc.analyze(mem, {0x0800: {name: ()}})
    if name in "czidvn":
        with pytest.raises(ValueError, match=f"entry's {name} is 0 or 1"):
            smc.analyze(mem, {0x0800: {name: {0, 2}}})


@pytest.mark.parametrize("sets, what", [({0: 0}, "without values"), ({8: 4}, "neither 0 nor 1")])
def test_a_step_of_no_machine_state_names_its_instruction(sets, what):
    """Past the entry's own check, the native engine says which instruction met what."""
    mem = np.zeros(0x10000, np.uint8)
    mem[0x0800] = 0xAA if 0 in sets else 0x00
    options = ({}, None, np.ones(0x10000, bool), False, 0)
    an = smc._Native(mem, 0xFD, smc.VECTORS, *options)
    regs = [sets.get(i, m).to_bytes(32, "little") for i, m in enumerate(smc._registers({}))]
    an.an.enter(0x0800, regs, False)
    with pytest.raises(RuntimeError, match=rf"at \$0800: .*{what}"):
        an.run(1)


def test_no_python_engine_runs(monkeypatch):
    """The self-modification fixpoint and the table resolver step no instruction in Python."""

    def python(*_args, **_kw):
        raise AssertionError("a Python step")

    lines = ["TAX", "CPX #2", "BCS out", "LDA lo,X", "STA jmp+1", "LDA hi,X", "STA jmp+2"]
    lines += ["jmp: JMP $0000", "h0: INX", "out: RTS", "h1: BRK", "NOP", "RTI"]
    img, at = assemble("\n".join(lines + ["lo: .byte 0,0", "hi: .byte 0,0"]), 0x0800)
    mem = np.frombuffer(bytes(img), np.uint8).copy()
    for k, h in enumerate(("h0", "h1")):
        mem[at["lo"] + k], mem[at["hi"] + k] = at[h] & 0xFF, at[h] >> 8
    for name in ("step", "apply", "evaluate"):
        monkeypatch.setattr(vsa, name, python)
    monkeypatch.setattr(resolve, "step", python)
    monkeypatch.setattr(resolve.View, "__init__", python)
    resolve._RUNS.clear()
    found = smc.analyze(mem, [0x0800], edges=[(at["jmp"], at["h0"])], executed=np.zeros(0x10000))
    assert at["h0"] in found.starts
    assert {at["h0"], at["h1"]} <= found.unresolved_transfers[at["jmp"]]
    succ, owned, todo = {}, np.zeros(0x10000, bool), [0x0800, at["h0"], at["h1"]]
    while todo:
        a = todo.pop()
        if a not in succ:
            succ[a] = list(successors(mem, a)[0])
            owned[a : a + int(LEN[mem[a]])] = True
            todo += [t for _, t in succ[a] if t]
    image = np.zeros(0x10000, bool)
    image[0x0800 : at["hi"] + 2] = True
    tables = resolve.Tables(mem, succ, owned, image, {0x0800}, set())
    assert tables.targets(tables.plan(at["jmp"]))[0] == [at["h0"], at["h1"]]
