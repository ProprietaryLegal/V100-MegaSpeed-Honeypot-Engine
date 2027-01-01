// SPDX-License-Identifier: Apache-2.0
//! What every family of models says and does on a card. All of it is plain data and pure functions: a test looks at a plan or at the steps of a round
//! without a card. The runner (`crates/runner`) is the only one that touches a card, and it is the same for all families.
//!
//! ```text
//! at the start   Family::part(card, room) --> Part --> Plan: how the card's one block is divided, where the weights go
//!                                                  --> steps(shape) for every recorded shape
//! for an order   Part::letter(order) --> Letter: what the host tells the card; the shape of the round
//!                runner: letter to the card, the round, its answer back to the host
//!                Part::said(order, answer) --> what each chat drew
//! ```
//! A card keeps nothing of a chat but rows in pages (and a state, for models that carry one). Everything else comes with the letter, every time.

mod audit;
mod away;
mod block;
mod lay;
mod letter;
mod pages;
pub use block::{
    BlockRails, CARD_PAGE, GRAPH_FIXED, GRAPH_PER_ROUND, PROBE_TAIL, block_bytes, block_bytes_for,
    block_rails, card_bytes, check_room, graph_bytes,
};
pub use pages::{PagePool, PagePools, PageUnit};

pub use audit::{audit, audit_kept, audit_of};
pub use away::Away;
pub use desk::{Batching, Order, Said, Settings};
pub use doors::{Launch, On, Spot, Use};
pub use lay::{ALIGNED, Lay};
pub use letter::Letter;

use pack::{Head, Pack};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;
use units::{LastRow, Pos, Rows};

/// One thing a card does in a round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    Run(Launch),
    Copy { to: Spot, from: Spot },
}

impl<L: Into<Launch>> From<L> for Step {
    fn from(launch: L) -> Self {
        Step::Run(launch.into())
    }
}

/// What a card brings from the host beside its rounds, a little at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carry {
    /// No more until another order has begun or ended.
    Nothing,
    /// There is more, but something that is in a hurry has the way just now.
    Later,
    Copy { to: Spot, from: Spot },
}

/// A kind of model, read from the heads of its pack.
pub trait Family<S = Batching>: Sized + Send + Sync {
    type Part: Part;
    /// Desk rules for the state carried by a chat.
    type Policy: desk::Model<Proposal = desk::Drafts, Memory: Send + Sync> + Clone + Send + Sync + 'static;
    fn policy(batching: S) -> Self::Policy;
    /// `heads`: one a card, in the order of the cards.
    fn read(heads: &[&Head]) -> Result<Self, String>;
    /// The last row that came from a drive while the cards worked. A family that reads none then keeps this one, and nothing ever comes.
    fn row(&self) -> LastRow {
        LastRow::default()
    }
    /// How the model is divided among its cards and what the desk may ask of them. `room`: bytes nobody has on the fullest of them.
    fn fit(&self, room: u64, wishes: &Wishes) -> Result<Fit<Self::Part, S>, String>;
}

/// What whoever starts the engine may choose. What is not said the family decides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wishes {
    /// The most words of a chat, prompt and answer.
    pub longest: Option<Pos>,
    /// So many chats have an answer under way at the same time.
    pub chats: Option<u8>,
    /// So many chats, running or kept for their next turn, can have their windows on the cards.
    pub windows: Option<u32>,
    /// Rows of prompts that are read at once: more go faster, fewer leave more room for chats and let the others write sooner.
    pub pass: Option<Rows>,
    /// At most this many proposals per chat. Zero turns off the drafter.
    pub drafts: Option<Rows>,
    /// Require a chain even when the family can verify a tree.
    pub chain: bool,
}

/// A model that fits its cards.
pub struct Fit<P, S = Batching> {
    /// One a card.
    pub parts: Vec<P>,
    pub batching: S,
    pub settings: Settings,
    /// How many different words there are.
    pub words: u32,
}

/// What a model wants of one card, worked out before any memory is taken.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// So many bytes the card's one block has. What nobody writes at the start begins as zeros.
    pub here: u64,
    /// The data part of the pack goes here as it is in the file, without what stays away (`Part::away`) and without the end that `Part::replicated_tail` names.
    pub weights: Spot,
    /// Written once, at the start.
    pub fixed: Vec<(Spot, Vec<u8>)>,
    /// What holds something when a round begins, besides `weights` and `fixed`: pages, tables, and what every letter fills.
    pub kept: Vec<Spot>,
    /// The longest letter has so many bytes.
    pub letter: u64,
    /// What a round tells the host lies here when it is over.
    pub answer: Spot,
}

/// Callback used by [`Part::load_card`] to copy transformed host bytes synchronously into card memory.
pub type CardWriter<'a> = dyn FnMut(Spot, &[u8]) -> Result<(), String> + 'a;

/// One card's share of a model.
pub trait Part: Send + 'static {
    /// Which round: how many rows, of how many chats, with which end. Two orders of one shape have the same steps.
    type Shape: Clone + Eq + Hash + Debug + Send;

    /// Open host-resident weights once, after fitting and before laying out the card.
    fn bind(&mut self, _folder: &std::path::Path) -> Result<(), String> {
        Ok(())
    }
    /// Whether staged passes use `links_shuttle` between the first and last boards.
    fn uses_shuttles(&self) -> bool { false }
    /// Exclusive bytes in the shared host block at startup. Other ranks
    /// cannot use these bytes until all cards have finished loading.
    fn host_range(&self) -> Option<std::ops::Range<u64>> { None }
    /// What of the range no other card ever reads, whole pages of 2 MiB: a card needs 8 bytes of its own memory for every 4,096 that it sees. Then what is in the range before and
    /// behind it are whole pages of 2 MiB, too, and every card's part has one.
    fn host_alone(&self) -> Option<std::ops::Range<u64>> { None }
    /// What of the range is shared with just one partner rank (in addition to this card), whole pages of 2 MiB.
    fn host_partner(&self) -> Option<(std::ops::Range<u64>, usize)> { None }
    /// What of the pack's data never goes to the card. `Plan::weights` is where the rest goes.
    fn away(&self) -> Away { Away::default() }
    /// The range, and `host_exchange` behind it, part after part: how many bytes, and in which of the host's memories they are to lie, by turns if there are several. None: anywhere.
    fn host_homes(&self) -> Result<Vec<(u64, Vec<u32>)>, String> { Ok(vec![]) }
    /// A byte-identical suffix of every rank file. Load it once into this
    /// host range, dividing the work among all ranks before the startup barrier.
    fn replicated_tail(&self) -> Option<Spot> { None }
    /// Called once on this card's thread for a declared range, before begin. The card's own pack may have some of it.
    fn fill_host(&mut self, _own: &Pack, _into: &mut [u8]) -> Result<(), String> { Ok(()) }
    /// Extra bytes immediately after this rank's weights for words exchanged
    /// with the cards. Included in the same exclusive load grant.
    fn host_exchange(&self) -> u64 { 0 }
    /// The process mapping survives all ranks. After fill_host the weights
    /// stay immutable. Only the separate exchange words can change.
    fn host_loaded(&mut self, _weights: &'static [u8], _words: &'static [std::sync::atomic::AtomicU32]) -> Result<(), String> {
        Ok(())
    }
    /// Files beside the rank's own, and where the data of each goes as it is. `bind` has opened them.
    fn beside(&self) -> Vec<(Arc<Pack>, Spot)> { Vec::new() }
    /// Extra spans transformed on the host from `own` at load time, written synchronously into card memory without leaking host buffers.
    fn load_card(&mut self, _own: &Pack, _write: &mut CardWriter<'_>) -> Result<(), String> { Ok(()) }
    /// Whatever `bind` has begun beside the loading is there when this returns. Called once, when the card is laid, before its first run.
    fn settle(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn plan(&self) -> &Plan;
    /// What a card makes out of its weights once, when they are loaded and before its first round. Only these steps may write to them.
    fn begin(&self) -> Vec<Step> {
        Vec::new()
    }
    /// Every layer indexed by the desk's page numbers, in stable order.
    fn page_pools(&self) -> Option<PagePools> { None }
    /// The family may verify more copied words than it proposes itself.
    fn verification(&self, batching: Batching) -> Batching { batching }
    /// Only this prefix is copied back for a given shape. The rest can contain stale bytes.
    fn answer_bytes(&self, _shape: &Self::Shape) -> u64 { self.plan().answer.bytes }
    /// The shapes that are recorded at the start. All others are launched one by one.
    fn recorded(&self) -> Vec<Self::Shape>;
    /// Card memory the driver needs for this part's recorded rounds and runtime overhead.
    fn graph_bytes(&self) -> u64 { 0 }
    /// A recorded body through HeadCapped and the number of a reusable draw
    /// sequence. None as number means its arguments vary with this request.
    /// When present the draw precedes any drafter steps after HeadCapped.
    fn drawing(&self, _shape: &Self::Shape) -> Option<(Self::Shape, Option<u32>)> { None }
    fn draw_steps(&self, _shape: &Self::Shape) -> Vec<Step> { unreachable!("no drawing for this family") }
    /// Whether a round of this shape, if it is none of `recorded`, is worth a recording once it has come a few times.
    fn comes_again(&self, _shape: &Self::Shape) -> bool { false }
    /// Of the others so many that every kernel is in one of them, each at its largest.
    fn others(&self) -> Vec<Self::Shape>;
    /// This one of the others with only so many rows, if it is a pass over a prompt and has more: the first run of a kernel needs no long one.
    fn shorter(&self, _shape: &Self::Shape, _rows: u32) -> Option<Self::Shape> { None }
    fn steps(&self, shape: &Self::Shape) -> Vec<Step>;
    /// Says what is wrong with the steps of this shape. A family whose steps name a whole array and come only to parts of it says here which parts.
    fn audit(&self, shape: &Self::Shape) -> Result<(), String> { self.plan().audit(&self.steps(shape)) }
    /// A letter that lets a round of this shape run through and change nothing that counts: for the first run of every kernel.
    fn blank(&self, shape: &Self::Shape, letter: &mut Letter);
    /// Called once on each card after warm-up has finished and before any real order begins.
    fn warmed(&mut self) -> Result<(), String> { Ok(()) }
    /// Writes what the card must be told for this order.
    fn letter(&mut self, order: &Order, letter: &mut Letter) -> Self::Shape;
    /// What each chat drew, in the sequence of `Order::answers`. `answer`: the bytes of `Plan::answer`. An error: what the card says is no answer, so something
    /// went wrong in this round or before it.
    fn said(&self, order: &Order, answer: &[u8]) -> Result<Vec<Said>, String>;
    /// This card is through with an order that had a letter here. What came of it may still be on its way from another board. Every card hears of every order, in their
    /// sequence.
    fn ended(&mut self, _order: &Order) -> Result<(), String> { Ok(()) }
    /// Again and again while the card is at work: time for what the next letter will say. It has to be short, and next to nothing when there is nothing to think about.
    fn thinks(&mut self) -> Result<(), String> { Ok(()) }
    /// The next of the copies that go beside the rounds, on a queue of their own. `through`: so many of those that this card was given have ended. No round waits for
    /// them, and they for none: the part alone knows when a round may use what has come, and when what is to be written over has rested. `between`: a round has just ended,
    /// and the next one may come at any moment. Its letter goes over the same link, so nothing is to begin now.
    fn carry(&mut self, _through: u64, _between: bool) -> Result<Carry, String> { Ok(Carry::Nothing) }
    /// Whether the order of the last letter works where such a copy may still be on its way to. Then it begins when all that were given have ended.
    fn clears(&mut self) -> bool { false }
}

impl Plan {
    /// Goes through the steps of a round and says what is wrong with them.
    pub fn audit(&self, steps: &[Step]) -> Result<(), String> {
        audit_kept(steps, &self.given())
    }

    /// What holds something when a round begins.
    pub fn given(&self) -> Vec<Spot> {
        let fixed = self.fixed.iter().map(|(spot, _)| *spot);
        fixed.chain(self.kept.iter().copied()).chain([self.weights]).collect()
    }
}

/// Whole numbers of four bytes, as they lie in letters and answers.
pub fn numbers(bytes: &[u8]) -> impl Iterator<Item = i32> {
    bytes.as_chunks::<4>().0.iter().map(|four| i32::from_le_bytes(*four))
}
