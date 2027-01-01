// SPDX-License-Identifier: Apache-2.0
//! Qwen4 MoE. See docs/qwen4.md for the state and arithmetic.
pub use pack::qwen4::{FAMILY, Sizes};
/// The pack pads the vocabulary to 248,320. The tokenizer ends at <|audio_pad|>.
const WORDS: u32 = 248077;
mod policy;
mod positions;
pub use policy::Policy;

mod chat;
mod draft;
mod tools;
pub use chat::Chat;
mod family;
mod memory;
mod panels;
mod mesh;
mod round;
mod share;
mod sift;
mod slot;
mod tower;
mod twelve;
mod weights;
pub use {
    family::Qwen4,
    round::{Batch, Drafter, End, Shape},
    share::Share,
};

#[cfg(test)]
mod idle_probe_tests;
#[cfg(test)]
mod check_tests;
