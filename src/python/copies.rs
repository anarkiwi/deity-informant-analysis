//! `_native.places`: the copies of code (`deity_informant_analysis.flow.graph.copies`).

use crate::nmos::copies::{places as walk, Code, Ctrl, Kind, NONE};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};

/// ``(length, control kind, uses the stack, addresses data, zero page, immediate)``.
type PyKind = (u32, String, bool, bool, bool, bool);
/// ``{pc: [(kind, operand)]}``.
type PyForms = HashMap<u32, Vec<(u32, Option<u32>)>>;
/// ``(nodes, entries, successors, predecessors, straight runs by head)``.
type PyGraph = (
    Vec<u32>,
    Vec<u32>,
    HashMap<u32, Vec<u32>>,
    HashMap<u32, Vec<u32>>,
    HashMap<u32, Vec<u32>>,
);

/// ``{pc: tuple}``: the copies of each instruction of a class of copies that walk ``size``
/// together, None for a copy lacking it; ``kinds`` what the walks read of each mnemonic and
/// mode, ``decode`` the kind of each opcode, ``mem`` the bytes where ``forms`` has no instruction.
#[pyfunction]
pub fn places(
    kinds: Vec<PyKind>,
    decode: Vec<u32>,
    mem: Vec<u8>,
    forms: PyForms,
    graph: PyGraph,
    size: usize,
) -> PyResult<BTreeMap<u32, Vec<Option<u32>>>> {
    if mem.len() != 0x10000 || decode.len() != 0x100 {
        return Err(PyValueError::new_err("64 KiB and 256 opcodes"));
    }
    let kind = |(len, ctrl, stack, addressed, zp, imm): PyKind| Kind {
        len,
        ctrl: match &ctrl[..] {
            "next" => Ctrl::Next,
            "br" => Ctrl::Branch,
            "jmp" => Ctrl::Jump,
            "jsr" => Ctrl::Call,
            "jmpind" => Ctrl::Computed,
            _ => Ctrl::Other,
        },
        stack,
        addressed,
        zp,
        imm,
    };
    let (nodes, entries, out, pred, blocks) = graph;
    let code = Code {
        kinds: kinds.into_iter().map(kind).collect(),
        decode,
        mem,
        forms: forms.into_iter().collect(),
        nodes,
        entries,
        out: out.into_iter().collect(),
        pred: pred.into_iter().collect(),
        blocks: blocks.into_iter().collect(),
    };
    let held = |p: u32| (p != NONE).then_some(p);
    let got = walk(&code, size).into_iter();
    Ok(got
        .map(|(pc, t)| (pc, t.into_iter().map(held).collect()))
        .collect())
}
