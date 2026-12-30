//! The copies of a routine (`deity_informant_analysis.flow.graph.copies`): lockstep walks from starts of one
//! opcode over the code's successors.

use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// The place in a tuple of a copy that lacks the instruction.
pub const NONE: u32 = u32::MAX;

/// Where control goes from an instruction.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Ctrl {
    #[default]
    Next,
    Branch,
    Jump,
    Call,
    /// By a pointer.
    Computed,
    /// Off the walk but for the executed edges: a return, `BRK` or a jam.
    Other,
}

/// What the walks read of a mnemonic in a mode.
#[derive(Clone, Copy, Default)]
pub struct Kind {
    pub len: u32,
    pub ctrl: Ctrl,
    /// Whether it uses the stack.
    pub stack: bool,
    /// Whether its operand is a data address, one of the zero page, or data.
    pub addressed: bool,
    pub zp: bool,
    pub imm: bool,
}

/// The code to walk: `forms` `{pc: [(kind, operand)]}` of its instructions, the operand None where
/// it is not fixed, and `mem` the bytes decoded elsewhere, `decode` the kind of each opcode; `out`
/// and `pred` the instructions each leads to and is led to by, `nodes` those of the graph,
/// `blocks` its straight runs by head.
pub struct Code {
    /// In the order an instruction only some copies have is looked for.
    pub kinds: Vec<Kind>,
    pub decode: Vec<u32>,
    pub mem: Vec<u8>,
    pub forms: FxHashMap<u32, Vec<(u32, Option<u32>)>>,
    pub nodes: Vec<u32>,
    pub entries: Vec<u32>,
    pub out: FxHashMap<u32, Vec<u32>>,
    pub pred: FxHashMap<u32, Vec<u32>>,
    pub blocks: FxHashMap<u32, Vec<u32>>,
}

/// One opcode an instruction holds, its operand negative where it is not fixed.
struct Form {
    op: u32,
    kind: Kind,
    opd: i64,
}

impl Form {
    /// What copies of the instruction share of it: its opcode and whether its operand is fixed,
    /// but an immediate's (its data, which a copy may patch), and a `JSR`'s target.
    fn key(&self) -> (u32, i64) {
        let opd = match self.kind.ctrl {
            Ctrl::Call => self.opd,
            _ => (!self.kind.imm && self.kind.len > 1 && self.opd < 0) as i64,
        };
        (self.op, opd)
    }
}

/// An instruction and the successors its forms give it.
struct Insn {
    forms: Vec<Form>,
    succ: Vec<u32>,
}

/// The copies of one instruction, one per copy of the routine.
pub type Tuple = Vec<u32>;
type Region = Rc<Vec<Tuple>>;

impl Code {
    fn insn(&self, pc: u32) -> Insn {
        let byte = |k: u32| self.mem[((pc + k) & 0xFFFF) as usize] as u32;
        let form = |(op, opd): (u32, Option<u32>)| Form {
            op,
            kind: self.kinds[op as usize],
            opd: opd.map_or(-1, |v| v as i64),
        };
        let forms: Vec<Form> = match self.forms.get(&pc).filter(|f| !f.is_empty()) {
            Some(fs) => fs.iter().map(|&f| form(f)).collect(),
            None => {
                let op = self.decode[byte(0) as usize];
                let opd = match self.kinds[op as usize].len {
                    1 => None,
                    2 => Some(byte(1)),
                    _ => Some(byte(1) | byte(2) << 8),
                };
                vec![form((op, opd))]
            }
        };
        let mut succ = BTreeSet::new();
        for f in &forms {
            let known = f.opd >= 0;
            match f.kind.ctrl {
                Ctrl::Next => drop(succ.insert((pc + f.kind.len) & 0xFFFF)),
                Ctrl::Branch if known => {
                    let fall = pc + 2;
                    let offset = f.opd as u8 as i8 as i32 as u32;
                    succ.extend([fall & 0xFFFF, fall.wrapping_add(offset) & 0xFFFF]);
                }
                Ctrl::Jump | Ctrl::Call if known => drop(succ.insert(f.opd as u32)),
                _ => succ.extend(self.out.get(&pc).into_iter().flatten()),
            }
        }
        let succ = succ.into_iter().collect();
        Insn { forms, succ }
    }
}

/// Lockstep walks over copies of code, each whole walk taken once.
struct Walk<'a> {
    code: &'a Code,
    /// The instructions met, by address.
    at: Vec<OnceCell<Insn>>,
    /// Starts entered other than by a flow edge: the entries and the callees.
    ext: FxHashSet<u32>,
    /// Per address the walk whose region holds it, and the one that banned it.
    held: Vec<u32>,
    banned: Vec<u32>,
    epoch: u32,
    done: FxHashMap<Tuple, Region>,
}

impl Walk<'_> {
    fn i(&self, pc: u32) -> &Insn {
        self.at[pc as usize].get_or_init(|| self.code.insn(pc))
    }

    /// The instructions control may be at past `pc`: its successors and a call's return.
    fn near(&self, pc: u32) -> impl Iterator<Item = u32> + '_ {
        let back = self.calls(pc).then_some((pc + 3) & 0xFFFF);
        self.i(pc).succ.iter().copied().chain(back)
    }

    fn calls(&self, pc: u32) -> bool {
        self.i(pc).forms.iter().any(|f| f.kind.ctrl == Ctrl::Call)
    }

    fn pred(&self, pc: u32) -> &[u32] {
        self.code.pred.get(&pc).map_or(&[], |v| &v[..])
    }

    /// Whether the starts `t` are distinct, none in the walk's region or banned.
    fn free(&self, t: &[u32], ban: u32) -> bool {
        t.iter().enumerate().all(|(k, &p)| {
            !t[..k].contains(&p)
                && self.held[p as usize] != self.epoch
                && self.banned[p as usize] != ban
        })
    }

    /// Whether the instructions `t` are copies of one instruction.
    fn paired(&self, t: &[u32]) -> bool {
        let key = |p: u32| self.i(p).forms.iter().map(Form::key);
        t[1..].iter().all(|&p| key(p).eq(key(t[0])))
    }

    /// Whether the starts `t` (one per copy) can be one tuple of the walk, past the entries none
    /// entered other than by a flow edge.
    fn fits(&self, t: &[u32], ban: u32, entry: bool) -> bool {
        self.free(t, ban) && (entry || !t.iter().any(|&p| self.ext.contains(&p))) && self.paired(t)
    }

    /// Push the copies' successors at one offset from each copy's instruction `t`, then each
    /// copy's others paired in address order where every copy has as many (a computed jump's
    /// targets, one per entry of its copy's table).
    fn matched(&self, t: &[u32], todo: &mut Vec<Tuple>) {
        let near: Vec<&[u32]> = t.iter().map(|&p| &self.i(p).succ[..]).collect();
        let off = |q: u32, p: u32| q.wrapping_sub(p) & 0xFFFF;
        let mut common: Vec<u32> = near[0].iter().map(|&q| off(q, t[0])).collect();
        common.retain(|&d| (1..t.len()).all(|k| near[k].iter().any(|&q| off(q, t[k]) == d)));
        common.sort_unstable();
        common.dedup();
        for &d in &common {
            todo.push(t.iter().map(|&p| (p + d) & 0xFFFF).collect());
        }
        let rest: Vec<Vec<u32>> = near
            .iter()
            .zip(t)
            .map(|(ns, &p)| {
                ns.iter()
                    .copied()
                    .filter(|&q| !common.contains(&off(q, p)))
                    .collect()
            })
            .collect();
        if rest.iter().all(|r| r.len() == rest[0].len()) {
            for j in 0..rest[0].len() {
                todo.push(rest.iter().map(|r| r[j]).collect());
            }
        }
    }

    /// `(tuple, next)` where the starts `t` differ in an instruction only some copies have: of
    /// two opcodes, the copies of one each at a straight instruction leaving the stack alone,
    /// alike, past which they resume at the others' opcode; `tuple` that instruction ([`NONE`]
    /// for the copies lacking it), `next` the starts past it.
    fn optional(&mut self, t: &[u32], ban: u32) -> Option<(Tuple, Tuple)> {
        if t.iter().any(|&p| self.i(p).forms.len() != 1) {
            return None;
        }
        let op = |w: &Self, p: u32| w.i(p).forms[0].op;
        let kinds: BTreeSet<u32> = t.iter().map(|&p| op(self, p)).collect();
        if kinds.len() != 2 {
            return None;
        }
        let kinds: Vec<u32> = kinds.into_iter().collect();
        for (extra, other) in [(kinds[0], kinds[1]), (kinds[1], kinds[0])] {
            let has: Vec<usize> = (0..t.len()).filter(|&k| op(self, t[k]) == extra).collect();
            let ins: Tuple = has.iter().map(|&k| t[k]).collect();
            let r = self.i(ins[0]).forms[0].kind;
            if r.ctrl != Ctrl::Next || r.stack || !self.fits(&ins, ban, false) {
                continue;
            }
            let mut nxt = t.to_vec();
            for &k in &has {
                nxt[k] = (t[k] + r.len) & 0xFFFF;
            }
            if has.iter().any(|&k| op(self, nxt[k]) != other) || ins.iter().any(|p| nxt.contains(p))
            {
                continue;
            }
            if self.fits(&nxt, ban, false) {
                let got = (0..t.len()).map(|k| if has.contains(&k) { t[k] } else { NONE });
                return Some((got.collect(), nxt));
            }
        }
        None
    }

    /// The instruction tuples a lockstep walk from the copies' entries `first` pairs over their
    /// successors and a call's return, each instruction in one tuple; a tuple that does not pair,
    /// holds an instruction already in another, or past the entries one entered other than by a
    /// flow edge, is an exit. Tuples whose address operands are not aligned are banned and the walk
    /// taken again (two copies are always aligned). It stops once it holds `limit` tuples.
    fn region(&mut self, first: &[u32], limit: usize) -> Vec<Tuple> {
        self.epoch += 1;
        let ban = self.epoch;
        loop {
            self.epoch += 1;
            let (mut out, mut todo) = (Vec::new(), vec![first.to_vec()]);
            while out.len() < limit {
                let Some(t) = todo.pop() else { break };
                if self.fits(&t, ban, t == first) {
                    for &p in &t {
                        self.held[p as usize] = self.epoch;
                    }
                    self.matched(&t, &mut todo);
                    if self.calls(t[0]) {
                        todo.push(t.iter().map(|&p| (p + 3) & 0xFFFF).collect());
                    }
                    out.push(t);
                } else if t != first {
                    if let Some((got, nxt)) = self.optional(&t, ban) {
                        for &p in got.iter().filter(|&&p| p != NONE) {
                            self.held[p as usize] = self.epoch;
                        }
                        out.push(got);
                        todo.push(nxt);
                    }
                }
            }
            let bad = if first.len() > 2 {
                self.unaligned(&out)
            } else {
                Vec::new()
            };
            if bad.is_empty() {
                return out;
            }
            for p in bad {
                self.banned[p as usize] = ban;
            }
        }
    }

    /// The instructions of the tuples of `region` an address operand of which is neither affine
    /// in the copy index, at one offset from each copy's instruction, nor in each copy's own code
    /// (the bytes of its instructions in `region`).
    fn unaligned(&self, region: &[Tuple]) -> Vec<u32> {
        let Some(n) = region.first().map(Vec::len) else {
            return Vec::new();
        };
        let mut code = vec![FxHashSet::default(); n];
        let width = |p: u32| {
            self.i(p)
                .forms
                .iter()
                .map(|f| f.kind.len)
                .max()
                .unwrap_or(0)
        };
        for t in region {
            for (k, &p) in t.iter().enumerate().filter(|x| *x.1 != NONE) {
                code[k].extend((0..width(p)).map(|d| ((p + d) & 0xFFFF) as i64));
            }
        }
        let mut bad = Vec::new();
        for t in region {
            let ks: Vec<usize> = (0..n).filter(|&k| t[k] != NONE).collect();
            let ok = self.i(t[ks[0]]).forms.iter().enumerate().all(|(j, f)| {
                if f.opd < 0 || f.kind.ctrl != Ctrl::Next || !f.kind.addressed {
                    return true;
                }
                let vals: Vec<(i64, i64)> = ks
                    .iter()
                    .map(|&k| (k as i64, self.i(t[k]).forms[j].opd))
                    .collect();
                let mask = if f.kind.zp { 0xFF } else { 0xFFFF };
                let rel = |(k, v): (i64, i64)| (v - t[k as usize] as i64) & 0xFFFF;
                line(&vals, mask)
                    || vals.iter().all(|&x| rel(x) == rel(vals[0]))
                    || vals.iter().all(|&(k, v)| code[k as usize].contains(&v))
            });
            if !ok {
                bad.extend(ks.iter().map(|&k| t[k]));
            }
        }
        bad
    }

    /// Whether the copies of `region` hold state of their own: an address operand they differ in,
    /// an operand not fixed (a patched one, each copy's own) or a computed jump. Copies alike in
    /// every address are one routine repeated.
    fn indexed(&self, region: &[Tuple]) -> bool {
        region.iter().any(|t| {
            let ps: Vec<u32> = t.iter().copied().filter(|&p| p != NONE).collect();
            ps.len() > 1
                && self.i(ps[0]).forms.iter().enumerate().any(|(j, f)| {
                    f.kind.len > 1 && f.opd < 0
                        || f.kind.ctrl == Ctrl::Computed
                        || f.kind.addressed
                            && f.kind.ctrl == Ctrl::Next
                            && ps.iter().any(|&p| self.i(p).forms[j].opd != f.opd)
                })
        })
    }

    /// The whole region of the copies entered at `t`.
    fn walk(&mut self, t: &[u32]) -> Region {
        if let Some(r) = self.done.get(t) {
            return r.clone();
        }
        let r = Rc::new(self.region(t, usize::MAX));
        self.done.insert(t.to_vec(), r.clone());
        r
    }

    /// The copies with head `h` saving the most that walk `size` together, indexed, and their
    /// region: from `h`, each of its `partners` added in turn, the furthest walking with `h`
    /// first, where the copies so joined save more; None where fewer than three join.
    fn widest(&mut self, h: u32, partners: &[u32], size: usize) -> Option<(Tuple, Region)> {
        let mut order = Vec::new();
        for &p in partners {
            order.push((usize::MAX - self.walk(&[h.min(p), h.max(p)]).len(), p));
        }
        order.sort_unstable();
        let (mut best, mut got): (Option<(Tuple, Region)>, Tuple) = (None, vec![h]);
        for (inv, p) in order {
            let n = got.len() + 1;
            let most = best.as_ref().map_or(0, |b| saved(b.0.len(), &b.1));
            let len = (usize::MAX - inv) as i64;
            if best.is_some() && len * (n as i64 - 1) - n as i64 <= most {
                break;
            }
            let mut more = got.clone();
            more.push(p);
            more.sort_unstable();
            let region = self.walk(&more);
            if region.len() < size || !self.indexed(&region) {
                continue;
            }
            if got.len() < 2 || saved(n, &region) > most {
                got = more.clone();
                if n > 2 {
                    best = Some((more, region));
                }
            }
        }
        best
    }

    /// The copies entered at `pcs` with `region`, their entries moved back while every copy's
    /// entry is entered from one instruction only and the walk from those saves more, still
    /// indexed.
    fn entered(&mut self, mut pcs: Tuple, mut region: Region) -> (Tuple, Region) {
        while pcs.iter().all(|&p| self.pred(p).len() == 1) {
            let back: Tuple = pcs.iter().map(|&p| self.pred(p)[0]).collect();
            let wider = self.walk(&back);
            if saved(pcs.len(), &wider) <= saved(pcs.len(), &region) || !self.indexed(&wider) {
                break;
            }
            (pcs, region) = (back, wider);
        }
        (pcs, region)
    }
}

/// Whether the `(copy index, value)`s lie on `base + stride * index` modulo `mask + 1`.
fn line(vals: &[(i64, i64)], mask: i64) -> bool {
    let (k0, v0) = vals[0];
    let Some(&(k1, v1)) = vals.iter().find(|x| x.1 != v0) else {
        return true;
    };
    let (dv, dk) = ((v1 - v0) & mask, k1 - k0);
    dv % dk == 0
        && vals
            .iter()
            .all(|&(k, v)| (v0 + dv / dk * (k - k0)) & mask == v)
}

/// The instructions `n` copies of a routine of `region` save as one routine called once per
/// copy: those the copies hold less the routine's and a call per copy.
fn saved(n: usize, region: &[Tuple]) -> i64 {
    let held: usize = region
        .iter()
        .map(|t| t.iter().filter(|&&p| p != NONE).count())
        .sum();
    held as i64 - region.len() as i64 - n as i64
}

/// Per instruction the copies of it in a class of copies that walk `size` instructions together.
/// Classes are entered at the entries, the callees, the heads of straight runs, and each control
/// instruction's successors and a call's return. Two copies alone do not show their operands are
/// one family, so a pair is only its heads' straight runs, of the same opcodes. A site takes its
/// place in the class saving most.
pub fn places(code: &Code, size: usize) -> BTreeMap<u32, Tuple> {
    let callees = code.forms.values().flatten().filter_map(|&(op, opd)| {
        let call = code.kinds[op as usize].ctrl == Ctrl::Call;
        opd.filter(|_| call)
    });
    let mut w = Walk {
        code,
        at: (0..0x10000).map(|_| OnceCell::new()).collect(),
        ext: callees.chain(code.entries.iter().copied()).collect(),
        held: vec![0; 0x10000],
        banned: vec![0; 0x10000],
        epoch: 0,
        done: FxHashMap::default(),
    };
    let mut leaders: BTreeSet<u32> = w.ext.iter().copied().collect();
    for &pc in &code.nodes {
        if w.i(pc).forms.iter().any(|f| f.kind.ctrl != Ctrl::Next) {
            leaders.extend(w.near(pc));
        }
    }
    leaders.retain(|pc| code.forms.contains_key(pc));
    leaders.extend(code.blocks.keys());
    let ops = |w: &Walk, p: u32| -> Vec<u32> { w.i(p).forms.iter().map(|f| f.op).collect() };
    let run = |w: &Walk, b: &[u32]| -> Vec<u32> { b.iter().flat_map(|&p| ops(w, p)).collect() };
    let mut shape: BTreeMap<Vec<u32>, Vec<u32>> = BTreeMap::new();
    for pc in leaders {
        shape.entry(ops(&w, pc)).or_default().push(pc);
    }
    let mut classes: Vec<(Tuple, Region)> = Vec::new();
    for alike in shape.values() {
        let mut partners: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (i, &a) in alike.iter().enumerate() {
            for &b in &alike[i + 1..] {
                if w.region(&[a, b], size).len() < size {
                    continue;
                }
                partners.entry(a).or_default().push(b);
                partners.entry(b).or_default().push(a);
                if let (Some(x), Some(y)) = (code.blocks.get(&a), code.blocks.get(&b)) {
                    let same = run(&w, x);
                    if same.len() >= size && same == run(&w, y) {
                        let r = x.iter().zip(y).map(|(&p, &q)| vec![p, q]).collect();
                        classes.push((vec![a, b], Rc::new(r)));
                    }
                }
            }
        }
        for (h, ps) in partners {
            if let Some((pcs, region)) = w.widest(h, &ps, size) {
                classes.push(w.entered(pcs, region));
            }
        }
    }
    classes.sort_by_key(|(pcs, r)| (-saved(pcs.len(), r), pcs.clone()));
    let mut place = BTreeMap::new();
    for t in classes.iter().flat_map(|(_, region)| region.iter()) {
        if !t.iter().any(|p| place.contains_key(p)) {
            place.extend(t.iter().filter(|&&p| p != NONE).map(|&p| (p, t.clone())));
        }
    }
    place
}
