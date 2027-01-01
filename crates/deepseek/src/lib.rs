// SPDX-License-Identifier: Apache-2.0
//! DeepSeek V4.1 Flash, revision 1214. All positions count input tokens.

mod attend;
mod borrow;
mod draft;
mod family;
mod guessers;
mod held;
mod host;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod keeper;
mod places;
mod policy;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod processor;
mod read;
mod round;
mod share;
mod shelf;
mod sight;
#[cfg(test)]
mod hang_up_tests;
#[cfg(test)]
mod one_board_tests;
#[cfg(test)]
mod short_bypass_tests;
#[cfg(test)]
mod sweep_tests;
#[cfg(test)]
mod strangers;
#[cfg(test)]
mod two_board_tests;
#[cfg(test)]
mod gain_attack;
mod tower;
pub use attend::{KEYS, LATENT, OUT, compress, plane_queries, plane_read, quick, raw, search};
pub use draft::spark_verify;
pub use family::DeepSeek;
pub use host::{Engram, EngramChoice, Lexicon, Table, probe_drive};
pub use pack::deepseek::{Attention, Image, Sizes, Stage};
pub use policy::{Policy, verify};
pub use read::{ReadPiece, ReadingStep};
pub use share::{Shape, Share, plain};
pub use shelf::Wanted;
pub use sight::{PICTURE, text};
