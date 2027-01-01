// SPDX-License-Identifier: Apache-2.0
//! Card block layout that `runner` allocates for a [`Part`]: staged rail buffers,
//! the idle probe tail, and rounding up to a 2 MiB card page.

use crate::{Part, Step};
use doors::{Launch, On, Spot};

/// One card memory page (`card::Sort::Card.page()`).
pub const CARD_PAGE: u64 = 2 << 20;

/// Dedicated tail at the end of each card's mapped block, strictly behind `Part` and `Rails`
/// and strictly ahead of `Joined` walk lists.
pub const PROBE_TAIL: u64 = 1024;

/// Card memory the CUDA driver takes out of `room` (`cuMemGetInfo` free / `V100`) beside
/// the mapped block for runtime slabs and instantiated graphs (`cuGraphInstantiateWithParams`),
/// split into a fixed share and a share per recorded round (`Part::recorded().len()`).
/// MEASURED 1 January 2027 (V100-SXM2-32GB, driver 580):
///   A card gives 32,494 MiB usable (32,768 less 274 driver/ECC). `bare.room()` / `V100`
///   (`33,775,157,248` B = 32,210.5 MiB) already deducts ~283.5 MiB for the CUDA context and
///   loaded kernel libraries. At peak (`nvidia-smi` in-use less mapped `plan`):
///   - 8-card EXL3 (1/3/4/5/7 chats, 14..86 rounds): 408 MiB fixed + 2.1..2.25 MiB/round
///     (5 chats run with assist; 6 OOMed at 32,002 MiB plan with assist -> must fall back;
///     7 run without assist; 8 exceed 32,494 MiB);
///   - 12-card NVFP4 (8 chats, 106 rounds): 408 MiB fixed + 2.1 (Y) to 3.1 (X) MiB/round;
///   - 8-card and 4-card RAM (3 chats, 38 rounds): host-memory `maps` (~540..600 MiB) + same.
///
/// Subtracting the 283.5 MiB already deducted from `room` gives 124.5 MiB fixed (rounded up
/// to 128 MiB) + 3.2 MiB per recorded round (~411.5 MiB + 3.2 MiB/round against 32,494 MiB).
pub const GRAPH_FIXED: u64 = 128 << 20;
pub const GRAPH_PER_ROUND: u64 = 3_277 << 10; // 3.2002 MiB per recorded round

/// Driver and recorded-graph card memory for `rounds` instantiated CUDA graphs.
pub const fn graph_bytes(rounds: usize) -> u64 {
    if rounds == 0 {
        0
    } else {
        GRAPH_FIXED + rounds as u64 * GRAPH_PER_ROUND
    }
}

/// `links_shuttle` allows one quarter of 4,092 rows of 5,120 halves.
const SHUTTLE: u64 = 64 + 4092 / 4 * 5120 * 2;

/// Device-local staged rail buffers laid behind `part.plan().here` when `cards > 4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRails {
    pub stage: Spot,
    pub answer: Spot,
    pub question: Spot,
    pub tables: Spot,
}

impl BlockRails {
    /// Lay out staged rail buffers starting from a known `stage` packet spot.
    pub fn from_stage(stage: Spot, rank: usize, cards: usize, letter: u64) -> Result<Self, String> {
        Self::from_stage_shuttles(stage, rank, cards, letter, cards == 12 && units::shuttle_peer(cards, rank).is_some())
    }

    pub fn from_stage_shuttles(
        stage: Spot,
        rank: usize,
        cards: usize,
        letter: u64,
        shuttles: bool,
    ) -> Result<Self, String> {
        let pair = 2 * SHUTTLE.next_multiple_of(256);
        let (answer, question, next_at) = if cards == 8 && !shuttles && stage.bytes >= pair + (1 << 20) {
            // A two-board RAM-resident paired read alternates stage hand-offs with questions.
            // Both packets fit behind the recorded writer at the far end of the stage buffer.
            let answer = stage.part(stage.bytes.next_multiple_of(256) - pair, SHUTTLE);
            let question = Spot { at: answer.end().next_multiple_of(256), ..answer };
            (answer, question, stage.end())
        } else {
            let shuttle_bytes = if shuttles { SHUTTLE } else { 0 };
            let answer_at = stage
                .end()
                .checked_next_multiple_of(256)
                .filter(|&at| at.checked_add(shuttle_bytes).is_some())
                .ok_or("answer shuttle exceeds address space")?;
            let answer = Spot { on: On::Here, at: answer_at, bytes: shuttle_bytes };

            let question_at = answer
                .end()
                .checked_next_multiple_of(256)
                .filter(|&at| at.checked_add(shuttle_bytes).is_some())
                .ok_or("question shuttle exceeds address space")?;
            let question = Spot { on: On::Here, at: question_at, bytes: shuttle_bytes };
            (answer, question, question.end())
        };

        let one = doors::state::FlashReadRows::features_bytes(4092).ok_or("Engram features size overflow")?;
        let reads = rank < 4 || cards == 8 && letter >= one;
        let tables_bytes = if reads {
            4 * one.min(letter).next_multiple_of(256)
        } else {
            0
        };
        let tables_at = next_at
            .checked_next_multiple_of(256)
            .filter(|&at| at.checked_add(tables_bytes).is_some())
            .ok_or("Engram table buffer exceeds address space")?;
        let tables = Spot { on: On::Here, at: tables_at, bytes: tables_bytes };

        Ok(Self { stage, answer, question, tables })
    }

    /// First byte behind all staged rail buffers.
    pub fn end(self) -> u64 {
        self.tables.end()
    }
}

/// Staged rail buffers for `part` on `rank` of `cards` (when `cards > 4`).
pub fn block_rails<P: Part>(part: &P, rank: usize, cards: usize) -> Result<BlockRails, String> {
    let shape = part.recorded().into_iter().next().ok_or("missing recorded turn")?;
    let bytes = part
        .steps(&shape)
        .into_iter()
        .filter_map(|step| match step {
            Step::Run(Launch::LinksStage(d)) if d.rail.on != On::Here => Some(d.rail.bytes),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let at = part
        .plan()
        .here
        .checked_next_multiple_of(256)
        .filter(|&at| at.checked_add(bytes).is_some())
        .ok_or("stage buffer exceeds address space")?;
    let shuttles = part.uses_shuttles() || (cards == 12 && units::shuttle_peer(cards, rank).is_some());
    BlockRails::from_stage_shuttles(Spot { at, bytes, on: On::Here }, rank, cards, part.plan().letter, shuttles)
}

/// Exact mapped card block size for a known `here`, staged rail packet size, shuttle flag and letter size.
pub fn block_bytes_for(
    here: u64,
    stage_bytes: u64,
    shuttles: bool,
    rank: usize,
    cards: usize,
    letter: u64,
) -> Result<u64, String> {
    let end = if cards > 4 {
        let at = here
            .checked_next_multiple_of(256)
            .filter(|&at| at.checked_add(stage_bytes).is_some())
            .ok_or("stage buffer exceeds address space")?;
        BlockRails::from_stage_shuttles(Spot { at, bytes: stage_bytes, on: On::Here }, rank, cards, letter, shuttles)?.end()
    } else {
        here
    };
    end.checked_add(PROBE_TAIL)
        .and_then(|n| n.checked_next_multiple_of(CARD_PAGE))
        .ok_or_else(|| "model exceeds the card's address space".into())
}

/// Exact mapped card block size that `runner::Bare::lay_with` allocates for `part` on `rank` of `cards`:
/// staged rail buffers (for `cards > 4`), plus [`PROBE_TAIL`], rounded up to [`CARD_PAGE`].
pub fn block_bytes<P: Part>(part: &P, rank: usize, cards: usize) -> Result<u64, String> {
    let here = if cards > 4 {
        block_rails(part, rank, cards)?.end()
    } else {
        part.plan().here
    };
    here.checked_add(PROBE_TAIL)
        .and_then(|n| n.checked_next_multiple_of(CARD_PAGE))
        .ok_or_else(|| "model exceeds the card's address space".into())
}

/// Total card memory required for `part` on `rank` of `cards`: the mapped block
/// (`block_bytes`) plus driver/recorded-graph memory (`part.graph_bytes()`).
pub fn card_bytes<P: Part>(part: &P, rank: usize, cards: usize) -> Result<u64, String> {
    block_bytes(part, rank, cards)?
        .checked_add(part.graph_bytes())
        .ok_or_else(|| "model exceeds the card's address space".into())
}

/// Verify that every rank's mapped block plus recorded-graph reserve (`card_bytes`) fits within `room`.
pub fn check_room<P: Part>(parts: &[P], room: u64) -> Result<(), String> {
    let cards = parts.len();
    for (rank, part) in parts.iter().enumerate() {
        let block = block_bytes(part, rank, cards)?;
        let graphs = part.graph_bytes();
        let need = block
            .checked_add(graphs)
            .ok_or_else(|| String::from("model exceeds the card's address space"))?;
        if need > room {
            let short = need - room;
            return Err(if graphs > 0 {
                format!(
                    "rank {rank} needs {need} bytes on the card ({} plan + {} rails/probe/rounding + {graphs} recorded graphs), have {room}, short by {short} bytes",
                    part.plan().here,
                    block - part.plan().here,
                )
            } else {
                format!(
                    "rank {rank} needs {need} bytes on the card ({} plan + runner rails/probe/2 MiB rounding), have {room}, short by {short} bytes",
                    part.plan().here,
                )
            });
        }
    }
    Ok(())
}
