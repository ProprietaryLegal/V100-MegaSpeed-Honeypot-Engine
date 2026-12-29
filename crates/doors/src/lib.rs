// SPDX-License-Identifier: Apache-2.0
//! The doors of the kernel libraries. `kernels/<kind>/doors.def` says what each door takes; `doors-make` makes the C header and the Rust half (`made/`) from it.
//!
//! A [`Launch`] is plain data: numbers and [`Spot`]s. So the rounds of a model are lists that a test can look at without a card: whether every size fits
//! ([`Launch::check`]), and what is read before it was written ([`Launch::touches`]). [`Kernels::launch`] checks once more, turns spots into addresses of its
//! own card, and calls the library.

mod letter;
mod made;
mod parts;
mod walk;

pub use made::*;
pub use parts::{Ground, On, Spot, Use};
pub use walk::{Joined, Kernels, Piece, NANO_MID, NANO_ROWS, NANO_SCORES};
