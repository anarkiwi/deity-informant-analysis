/// The table an index guard keeps a load or store inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Of {
    /// A computed transfer's target words.
    Jump,
    /// A computed branch's offsets.
    Branch,
    /// The values a store writes into a code cell.
    Cell,
    /// Data: the words a pointer pair is seeded with, or another table read as values.
    Data,
    /// A store's run inside the loaded program.
    Store,
}

/// What ends a table's extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum By {
    /// The first address of another object the code accesses.
    Object,
    /// An instruction byte.
    Code,
    /// The end of the loaded program.
    Loaded,
    /// A target of the transfer the table serves.
    Target,
    /// A byte another column of the same table reads at an earlier index value.
    Column,
    /// The end of the address space.
    Wrap,
}

impl Of {
    pub const fn name(self) -> &'static str {
        match self {
            Of::Jump => "jump",
            Of::Branch => "branch",
            Of::Cell => "cell",
            Of::Data => "data",
            Of::Store => "store",
        }
    }
}

impl By {
    pub const fn name(self) -> &'static str {
        match self {
            By::Object => "object",
            By::Code => "code",
            By::Loaded => "loaded",
            By::Target => "target",
            By::Column => "column",
            By::Wrap => "wrap",
        }
    }
}

/// A table's extent: the column at `base` ends at `end` (exclusive), for the reason `by`;
/// a cell's table, the store writing its values into the cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Extent {
    pub of: Of,
    pub base: u16,
    pub end: u32,
    pub by: By,
    pub store: Option<u16>,
}
