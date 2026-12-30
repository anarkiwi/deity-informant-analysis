//! Exact value-set semantics of the P-Code templates (`deity_informant_analysis.vsa`) and the forward
//! runs of table resolution (`deity_informant_analysis.vsa.resolve`) and the self-modification fixpoint
//! (`deity_informant_analysis.vsa.smc`), on byte and word value sets.

pub mod resolve;
pub mod set;
pub mod smc;
pub mod step;
