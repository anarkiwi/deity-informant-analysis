//! NMOS program discovery, dispatch and relational value-set analysis.
pub mod addressing;
pub mod analysis;
pub mod bank;
pub mod certified;
pub mod dev;
pub mod dispatch;
pub mod inst;
pub mod ir;
pub mod known;
pub mod memo;
pub mod once;
pub mod par;
pub mod prof;
pub mod scev;
pub mod steps;
pub mod vsa;
pub mod why;
use rustc_hash::FxHashMap;
/// Lift options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opts {
    /// Optimize (otherwise the emitted P-Code as is).
    pub optimize: bool,
    /// Count cycles: `CY`, cycle-budget checks, volatile accesses at their cycle.
    pub cycles: bool,
    /// The SP every entry is called at (after its return address), as a calling convention
    /// rather than an observation: outermost plans are specialized to it, pointer stores
    /// are checked to stay out of the volatile pages too, and while the stack is private only
    /// a store that may hit the stack bytes the program can hold is checked, against those
    /// bytes (*Stack extent*).
    pub entry_sp: Option<u8>,
    /// The volatile addresses whose reads have effects (none: every volatile address): a
    /// throw-away read that may reach none of them is not made.
    pub sensitive: Option<Vec<u16>>,
    /// The `[lo, hi)` the program was loaded to: tables end at its end at the latest
    /// (*Static proofs*, *Table extents*).
    pub loaded: Option<(u32, u32)>,
    /// Lift copies of one routine that differ only in their operands as one function taking
    /// the copy's index ([`inst`]); without facts and a bank map only.
    pub fold: bool,
    /// The variables the host's init leaves (`(address, values over its runs)`, one per run in
    /// run order): bytes the image holds one run's values of, whose values the lift does not
    /// take (*Init*).
    pub free: Vec<(u16, Vec<u8>)>,
    /// Bytes the host's init stored that hold one value after it on every run, the image's:
    /// data the program has past its image, as the bytes of `free` are (*Init*).
    pub held: Vec<u16>,
    /// Hold constant the bytes of `free` holding one value on every run that no store of the
    /// program may write ([`analysis::Hold`]): `held`, `known` and `driven` (where given) are
    /// taken from them, `free` without them.
    pub hold: bool,
    /// Each entry runs once, from `img` (a host's init): a store into code makes cells only of
    /// the instructions that may run after it in the same call, and needs no code check of the
    /// others, which ran or never run (*Init*).
    pub once: bool,
    /// What the volatile addresses answer ([`dev`]).
    pub devices: dev::Devices,
    /// Runs `[lo, hi)` of bytes past the program the host holds as data besides those the
    /// lift's stores write (another lift's stores, a host's init's): its
    /// data block holds them ([`certified`]).
    pub holds: Vec<(u32, u32)>,
    /// The host checks the entries' declared `A`, `X` and `Y` values before each call: the
    /// analysis takes them, and no entry guard tests them.
    pub checked: bool,
    /// Bytes of `free` and every value each may hold after the host's init: its entry byte
    /// and the values of the init's stores that may write it, each of known addresses and
    /// values.
    pub known: Vec<(u16, Vec<u8>)>,
    /// The host calls the entries in a loop after its init, which leaves these values in
    /// these bytes whatever the data (`Program::exit` of its lift): each entry starts from the
    /// driver head ([`vsa`]).
    pub driven: Option<Vec<(u16, Vec<u8>)>>,
    /// The entries are lifted from start states, apart from the prologue that left them: the
    /// accesses that stay in the data block are plain accesses into it ([`certified`]).
    pub started: bool,
    /// The instruction starts the run facts show ran: any other is lifted as none, a path
    /// to it a deopt ([`why::Kind::Unrun`]); none: every reached instruction is lifted.
    pub ran: Option<Vec<u16>>,
    /// With [`Opts::ran`], the transfers the run facts record: a branch arm none records is
    /// a deopt ([`why::Kind::Unrun`]), and a computed transfer the code does not resolve goes
    /// to the targets they record.
    pub ran_edges: Vec<(u16, u16)>,
    /// With [`Opts::ran`], the branch arms `(branch, target)` none records that are
    /// unreachable (the execution adapter’s synthetic facts' sides the code alone rules out): the branch
    /// goes to its other arm, no deopt.
    pub unreachable: Vec<(u16, u16)>,
    /// Instructions left out of `ran` that no run facts prove: a copy of one of
    /// [`Opts::proving`] is taken to have run ([`Runs::proven`]).
    pub unproven: Vec<u16>,
    /// The instructions the certified runs make, whose copies among [`Opts::unproven`] run.
    pub proving: Vec<u16>,
    /// With [`Opts::ran`], per access site `(pc, store)` the addresses it reached in the
    /// certified runs: each access of the instruction takes those inside its interval as its
    /// proven bound. With [`Opts::entry_sp`] and no bank they are every access the runs make,
    /// and bound the data accesses in place of the static pointer model ([`certified`]).
    pub ran_accesses: Vec<(u16, bool, Vec<u16>)>,
    /// Per instruction loading through a pointer whose accesses the facts tell apart, those of
    /// its [`Opts::ran_accesses`] its data access takes: a pointer's own bytes may be data.
    pub ran_data: Vec<(u16, Vec<u16>)>,
    /// Per start state (as `free` orders them) those of [`Opts::ran_accesses`] its own runs
    /// may make: another state's stores leave its code as it holds it ([`steps`]); none: any.
    pub ran_states: Vec<Vec<(u16, bool, Vec<u16>)>>,
    /// The values the certified runs fetch of an instruction byte their stores patch: a byte
    /// not here is unbounded.
    pub ran_fetches: Vec<(u16, Vec<u8>)>,
    /// The store instructions made only inside their table objects (a translation's table
    /// extents): none is forwarded into a load ([`ir::mem::GUARD`]).
    pub guarded: Vec<u16>,
    /// The fields of the cells the translation decides (storage layout): per byte of a field,
    /// the field's number. Copies of one routine whose cells lie in different fields are no
    /// instance class ([`inst`]).
    pub fields: Vec<(u16, u32)>,
}

impl Opts {
    /// These options with the bytes `h` holds constant: `held` those, `known` and `driven`
    /// (where given) the bytes of `free` of one value it lets go, each with every value
    /// `known` gives it besides (the values the runs leave it at any call), `free` the
    /// others.
    pub fn holding(&self, h: &analysis::Hold) -> Opts {
        let more: FxHashMap<u16, &Vec<u8>> = self.known.iter().map(|(a, v)| (*a, v)).collect();
        let known: Vec<(u16, Vec<u8>)> = (h.known().into_iter())
            .map(|(a, mut v)| {
                v.extend(more.get(&a).into_iter().copied().flatten());
                v.sort_unstable();
                v.dedup();
                (a, v)
            })
            .collect();
        Opts {
            free: h.free(),
            held: h.held.ones().map(|a| a as u16).collect(),
            driven: self.driven.as_ref().map(|_| known.clone()),
            known,
            hold: false,
            ..self.clone()
        }
    }
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            optimize: true,
            cycles: false,
            entry_sp: None,
            sensitive: None,
            loaded: None,
            fold: false,
            free: Vec::new(),
            held: Vec::new(),
            hold: false,
            once: false,
            devices: dev::Devices::default(),
            holds: Vec::new(),
            checked: false,
            known: Vec::new(),
            driven: None,
            started: false,
            ran: None,
            ran_edges: Vec::new(),
            unreachable: Vec::new(),
            unproven: Vec::new(),
            proving: Vec::new(),
            ran_accesses: Vec::new(),
            ran_data: Vec::new(),
            ran_states: Vec::new(),
            ran_fetches: Vec::new(),
            guarded: Vec::new(),
            fields: Vec::new(),
        }
    }
}
/// Runs `[lo, hi)` of the strictly ascending values `vs`.
pub fn runs(vs: impl IntoIterator<Item = u32>) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for a in vs {
        match runs.last_mut() {
            Some(r) if r.1 == a => r.1 = a + 1,
            _ => runs.push((a, a + 1)),
        }
    }
    runs
}

/// Inclusive runs `[lo, hi]` of the strictly ascending values `vs`.
pub fn inclusive_runs(vs: impl IntoIterator<Item = u32>) -> Vec<(u32, u32)> {
    let mut v = runs(vs);
    v.iter_mut().for_each(|r| r.1 -= 1);
    v
}
