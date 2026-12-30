// SPDX-License-Identifier: Apache-2.0
//! One card on the processor. The plan and letter are unchanged. All offsets
//! address the same block for the lifetime of a chat.
//!
//! For a server, pass the fitted part, open pack, order receiver and
//! completion callback to [`work`]. For a comparison, keep the card and
//! part alive and inspect any [`Spot`] between steps using [`Card::read`].
//!
//! ```
//! use model::{Order,Part,Said};
//! use paper::Card;
//! fn one<P:Part>(card:&mut Card, part:&mut P, order:&Order) -> Result<Vec<Said>,String> {
//!     let shape = card.letter(|l| part.letter(order,l))?;
//!     let answer = card.run(&part.steps(&shape))?;
//!     part.said(order,answer)
//! }
//! ```
//!
//! As in the door definitions, sums use FP32. A matrix row has eight
//! independent pieces, added left to right. Within a piece AVX2 uses
//! eight lanes, so low bits may differ from a sequential scalar sum.
//! Only the outputs of a door are rounded to binary16, nearest even.
//! The processor allocates temporary rows per launch. It needs no driver,
//! recorded rounds or warmup.
mod attention;
mod block;
mod draw;
mod matrix;
mod number;
mod rows;
use block::Block;
use card::{Done, Fault};
use model::{Launch, Letter, On, Part, Plan, Said, Spot, Step};
use pack::Pack;
use runner::Errand;
use std::sync::mpsc::Receiver;
use units::{CardNo, PieceNo};

pub struct Card {
    block: Block,
    answer: Spot,
    room: Vec<u8>,
}

fn check(here: u64, spot: Spot) -> Result<(), String> {
    if spot.on != On::Here || spot.at.checked_add(spot.bytes).is_none_or(|end| end > here) {
        return Err(format!("{spot:?} outside card of {here} bytes"));
    }
    Ok(())
}

fn range(spot: Spot) -> std::ops::Range<usize> {
    spot.at as usize..spot.end() as usize
}

impl Card {
    /// A plan without a pack, for checking individual steps.
    pub fn empty(plan: &Plan) -> Result<Self, String> {
        if plan.weights.bytes != 0 {
            return Err("plan requires a pack".into());
        }
        Self::lay(plan, None)
    }

    /// Map the completed pack into this card, checking every block.
    /// The start of the weights must be page aligned.
    ///
    /// # Safety
    /// Nobody may modify or truncate the pack file while this card lives.
    pub unsafe fn map(plan: &Plan, path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        // SAFETY: the caller guarantees the backing file stays immutable.
        let block = unsafe { Block::map(plan, path.as_ref()) }?;
        Self::lay(plan, Some(block))
    }

    fn lay(plan: &Plan, mapped: Option<Block>) -> Result<Self, String> {
        for &spot in plan.kept.iter().chain([&plan.answer, &plan.weights]) {
            check(plan.here, spot)?
        }
        let zero = |bytes: u64| -> Result<Vec<u8>, String> {
            let mut v = Vec::new();
            v.try_reserve_exact(bytes as usize).map_err(|e| e.to_string())?;
            v.resize(bytes as usize, 0);
            Ok(v)
        };
        let mut card = Self {
            block: match mapped {
                Some(block) => block,
                None => Block::Owned(zero(plan.here)?),
            },
            answer: plan.answer,
            room: zero(plan.letter)?,
        };
        for (spot, bytes) in &plan.fixed {
            check(plan.here, *spot)?;
            if spot.bytes != bytes.len() as u64 || spot.meets(plan.weights) {
                return Err(format!("bad fixed data for {spot:?}"));
            }
            card.block[range(*spot)].copy_from_slice(bytes);
        }
        Ok(card)
    }

    /// Copy each verified block from an open pack into the card. Pack owns
    /// its descriptor. For file-backed pages use [`Card::map`] with a path.
    pub fn new(plan: &Plan, pack: &Pack) -> Result<Self, String> {
        if pack.head().data_bytes as u64 != plan.weights.bytes {
            return Err("pack and plan disagree on weight size".into());
        }
        let mut card = Self::lay(plan, None)?;
        let weights = &mut card.block[range(plan.weights)];
        let size = 8 * pack::BLOCK;
        let mut storage = vec![0; size + pack::PAGE - 1];
        let mut buffers: Vec<_> = pack::aligned(&mut storage, size)
            .map_err(|e| e.to_string())?
            .as_chunks_mut::<{ pack::BLOCK }>()
            .0
            .iter_mut()
            .map(|b| b.as_mut_slice())
            .collect();
        pack.with_blocks(8, &mut buffers, |blocks| {
            for block in blocks {
                let block = block?;
                weights[block.offset..][..block.bytes().len()].copy_from_slice(block.bytes());
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        Ok(card)
    }

    /// Borrow the current bytes without disturbing the card.
    pub fn read(&self, spot: Spot) -> Result<&[u8], String> {
        check(self.block.len() as u64, spot)?;
        Ok(&self.block[range(spot)])
    }

    fn copy(&mut self, to: Spot, from: Spot) -> Result<(), String> {
        if to.bytes != from.bytes {
            return Err(format!("copy {from:?} to {to:?} changes size"));
        }
        check(self.block.len() as u64, to)?;
        check(self.block.len() as u64, from)?;
        self.block.copy_within(range(from), to.at as usize);
        Ok(())
    }

    /// Letter keeps its byte slice private. Fill it here so that its room
    /// stays borrowed until both lists of copies are complete.
    pub fn letter<S>(&mut self, fill: impl FnOnce(&mut Letter) -> S) -> Result<S, String> {
        let mut letter = Letter::new(&mut self.room);
        let shape = fill(&mut letter);
        let parts = letter.parts().to_vec();
        let copies = letter.copies().to_vec();
        for (to, start) in parts {
            check(self.block.len() as u64, to)?;
            self.block[range(to)].copy_from_slice(&self.room[start..start + to.bytes as usize]);
        }
        for (to, from) in copies {
            self.copy(to, from)?
        }
        Ok(shape)
    }

    /// Return the plan's entire answer area. As on hardware, only a round
    /// that asks for words writes them. Pass the bytes to [`Part::said`].
    pub fn run(&mut self, steps: &[Step]) -> Result<&[u8], String> {
        for (i, step) in steps.iter().enumerate() {
            match *step {
                Step::Copy { to, from } => self.copy(to, from).map_err(|e| format!("step {i} copy: {e}"))?,
                Step::Run(door) => self.launch(door).map_err(|e| format!("step {i} {}: {e}", door.name()))?,
            }
        }
        self.read(self.answer)
    }

    fn launch(&mut self, door: Launch) -> Result<(), String> {
        door.check()?;
        for (_, name, spot) in door.touches() {
            check(self.block.len() as u64, spot).map_err(|e| format!("{name}: {e}"))?;
        }
        #[allow(unreachable_patterns)] // Future doors must fail by name.
        match door {
            Launch::MultiplyLtPlain(doors::multiply::LtPlain { rows, width, columns, scale, codes, scales, input, output, .. })
            | Launch::MultiplyTallPlain(doors::multiply::TallPlain {
                rows,
                width,
                columns,
                scale,
                codes,
                scales,
                input,
                output,
            }) => self.plain(doors::multiply::Plain {
                rows,
                width,
                columns,
                parts: 1,
                scale,
                codes,
                scales,
                bases: None,
                input,
                sums: None,
                met: None,
                output,
            }),
            Launch::MultiplyLtSplit(doors::multiply::LtSplit { rows, width, columns, kv_columns, scale, codes, scales, input, q, gate, k, v, .. })
            | Launch::MultiplyTallSplit(doors::multiply::TallSplit {
                rows,
                width,
                columns,
                kv_columns,
                scale,
                codes,
                scales,
                input,
                q,
                gate,
                k,
                v,
            }) => self.split(doors::multiply::Split {
                rows,
                width,
                columns,
                kv_columns,
                parts: 1,
                scale,
                codes,
                scales,
                bases: None,
                input,
                sums: None,
                met: None,
                q,
                gate,
                k,
                v,
            }),
            Launch::MultiplyLtSilu(doors::multiply::LtSilu { rows, width, columns, scale, codes, scales, input, output, .. })
            | Launch::MultiplyTallSilu(doors::multiply::TallSilu {
                rows,
                width,
                columns,
                scale,
                codes,
                scales,
                input,
                output,
            }) => self.silu(doors::multiply::Silu {
                rows,
                width,
                columns,
                parts: 1,
                scale,
                codes,
                scales,
                bases: None,
                input,
                sums: None,
                met: None,
                output,
            }),
            Launch::MultiplyPlain(d) => self.plain(d),
            Launch::MultiplySplit(d) => self.split(d),
            Launch::MultiplySilu(d) => self.silu(d),
            Launch::AttentionKeepWindow(d) => self.keep_window(d),
            Launch::AttentionKeepAll(d) => self.keep_all(d),
            Launch::AttentionPromptWindow(d) => self.prompt_window(d),
            Launch::AttentionPromptAll(d) => self.prompt_all(d),
            Launch::AttentionRoundsWindow(d) => self.rounds_window(d),
            Launch::AttentionRoundsAll(d) => self.rounds_all(d),
            Launch::AttentionRoundAll(d) => self.all(d),
            Launch::AttentionRoundWindow(d) => self.window(d),
            Launch::NormFirst(d) => self.first(d),
            Launch::NormSandwich(d) => self.sandwich(d),
            Launch::NormRms(d) => self.rms(d),
            Launch::DrawAdjust(d) => self.adjust(d),
            Launch::DrawMask(d) => self.mask(d),
            Launch::DrawLogprobs(d) => self.logprobs(d),
            Launch::DrawPick(d) => self.pick(d),
            Launch::DrawChoose(d) => self.choose(d),
            Launch::DrawTiles(d) => self.tiles(d),
            Launch::HeadCapped(d) => self.capped(d),
            _ => Err(format!("{} has no processor implementation", door.name())),
        }
    }
}

/// What `Runner::work` does, one errand at a time.
pub fn work<P: Part>(mut part: P, pack: &Pack, errands: &Receiver<Errand>, mut tell: impl FnMut(PieceNo, Vec<Said>)) -> Done {
    let mut card = Card::new(part.plan(), pack).map_err(Fault::refused)?;
    for errand in errands {
        let (told, round) = match errand {
            Errand::Order(order, round) => {
                let piece = order.piece();
                let fault = |e: String| Fault::refused(format!("paper {piece:?}: {e}"));
                let shape = card.letter(|letter| part.letter(&order, letter)).map_err(fault)?;
                let answer = card.run(&part.steps(&shape)).map_err(fault)?;
                (Some((piece, part.said(&order, answer).map_err(fault)?)), round)
            }
            Errand::Probe(round) => (None, round),
        };
        round.done(CardNo(0), round.number())?;
        if let Some((piece, said)) = told {
            tell(piece, said);
        }
    }
    Ok(())
}
