// SPDX-License-Identifier: Apache-2.0
//! Parts of a model that more than one family has. What only one family has stays with it.

mod angles;
pub mod codes;
pub mod dice;
mod pages;
mod pieces;
mod weights;

pub use angles::Angles;
pub use pages::{Held, Pool, Table, Tables};
pub use pieces::Pieces;
pub use weights::{Cursor, Encoding, Matrix, Projection, Weights};
