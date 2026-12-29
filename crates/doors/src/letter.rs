// SPDX-License-Identifier: Apache-2.0
//! What the host tells a card in front of a round, and the card the host behind it, brought by one launch (`kernels/round/letter.h`).

use crate::parts::*;
use crate::walk::Kernels;
use card::Pair;
use std::ffi::c_void;

/// `ROUND_PIECES`
const PIECES: usize = 160;
const WORD: u64 = 4;

/// `round_piece_t`
#[repr(C)]
pub(crate) struct Raw {
    to: u64,
    from: u64,
    words: u32,
}

pub(crate) type Letter = unsafe extern "C" fn(*const Raw, i32, *mut c_void) -> i32;

impl Kernels {
    /// Puts short copies in line of which none writes where another reads or writes (`card::sets`, `card::short`).
    pub fn letter<'id>(&self, on: &impl Orders<'id>, set: &[Pair<'id>]) -> Done {
        if let Some((to, from)) = set.iter().find(|(to, from)| to.bytes() != from.bytes()) {
            return Err(refused("round_letter", format!("{} bytes for {}", from.bytes(), to.bytes())));
        }
        let pieces = set.iter().filter(|(to, _)| to.bytes() > 0).map(|(to, from)| Raw { to: to.address(), from: from.address(), words: (to.bytes() / WORD) as u32 });
        for some in pieces.collect::<Vec<_>>().chunks(PIECES) {
            // SAFETY: the signature of kernels/round/letter.h. Every piece lies in memory of this card or in the host's that it can reach, none of which is ever given back.
            answer("round_letter", unsafe { (self.letter)(some.as_ptr(), some.len() as i32, on.handle()) }, self.why)?;
        }
        Ok(())
    }
}
