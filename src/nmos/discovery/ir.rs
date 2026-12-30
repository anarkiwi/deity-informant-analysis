pub use crate::known::mask;
use di_pcode::{binop, Opc};
/// `opc(a, b)` over inputs masked to their sizes, into `size` bytes; `size0` is input 0's.
pub fn fold(opc: Opc, a: u32, b: u32, size: u32, size0: u32) -> u32 {
    let m = mask(size);
    match opc {
        Opc::Copy | Opc::IntZext => a & m,
        o => binop(o, a, b, mask(size0)) & m,
    }
}
