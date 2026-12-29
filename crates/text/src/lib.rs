// SPDX-License-Identifier: Apache-2.0
//! Between text and words of the model. The web door hands over a [`Conversation`], a model's [`Form`] makes words of it and reads the answer's words back
//! into [`Piece`]s while they come.

mod classes;
mod conversation;
mod forms;
mod passages;
mod reader;
mod split;
mod tokenizer;

pub use conversation::*;
pub use forms::{ChatForm, FORMS, form};
pub use tokenizer::{Tokenizer, UnknownWord};
