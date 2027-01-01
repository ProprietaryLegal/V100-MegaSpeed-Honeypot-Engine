// SPDX-License-Identifier: Apache-2.0
//! The desk decides which chat does what next. Events in, orders out: no input or output, no clock, no cards.
//!
//! One thread owns a [`Desk`]. It tells it what happened ([`Desk::arrive`], [`Desk::offer`], [`Desk::done`], [`Desk::leave`], [`Desk::fault`])
//! and asks [`Desk::next`] until it says "none". The cards carry out the orders in the sequence they were given. RULES.md says where every rule comes from.
//!
//! ```
//! use desk::*;
//! let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 });
//! let question = Question { more: None, prompt: (0..300).map(Word).collect(), most: Rows(2), ends: [Word(1)].into(), draw: Draw::Greedy };
//! let chat = desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
//!
//! let read = desk.next(Time(0)).unwrap(); // to the cards
//! assert!(matches!(&read, Order::Read { chunks, .. } if matches!(&chunks[..], [Chunk::Read(p)] if p.chat == chat && p.rows == Rows(300) && p.last.is_some())));
//! assert_eq!(desk.next(Time(0)), None); // nothing more until something happens
//!
//! desk.done(read.piece(), vec![Said { logs: None, words: vec![Word(7)], drafts: Rows(5) }]);
//! let write = desk.next(Time(90_000)).unwrap();
//! assert!(matches!(&write, Order::Write { rounds, .. } if rounds[0].from == Pos(300) && rounds[0].rows == Rows(6)));
//!
//! let got = desk.done(write.piece(), vec![Said { logs: None, words: vec![Word(8), Word(9)], drafts: Rows(5) }]).pop().unwrap();
//! assert_eq!((got.words, got.finish), (vec![Word(8)], Some(Finish::Length))); // two words were asked for
//! ```

mod batching;
mod chat;
mod copies;
mod deepseek_v41;
mod desk;
mod gallery;
mod lanes;
mod lineup;
mod model;
mod order;
mod overlap_two;
mod pages;
mod phrases;
mod picture_cut;
mod policy;
mod prefix;
mod rehearsal;
mod surest;
mod transfer;
mod waypoints;

#[cfg(test)]
mod walk;

pub use batching::{Batching, Drafter, Pass, Window};
pub use chat::{Ask, Finish, Offer, Record, Refusal, shared};
pub use pages::Pool;
pub use phrases::Phrases;
pub use prefix::{Prefix, Snapshot, Verified};
pub use deepseek_v41::{ALONE, DeepSeekV41, Ending, Layers, Memory, Ring};
pub use desk::{BatchSettings, Desk, Got, Look, Said, Settings};
pub use model::{Cut, Model, Reading, Sizes, Tower, WriteTimes};
pub use order::*;
pub use overlap_two::OverlapTwo;
pub use rehearsal::Rehearsal;
pub use transfer::*;
pub use ::units::*;
