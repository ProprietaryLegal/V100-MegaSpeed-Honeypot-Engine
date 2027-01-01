// SPDX-License-Identifier: Apache-2.0
//! DeepSeek-V4.1: a ring of 256 rows a layer, compressed rows behind it, and layers that rows far from a prompt's end need not pass.
//! The numbers are those of the engine that serves today; RULES.md, sections 6 and 8, says where each stands.

use std::sync::Arc;

use crate::chat::{Record, shared};
use crate::model::*;
use crate::order::{Depth, Overlap, Save, Start};
use crate::prefix::{BLOCK, Prefix};
use ::units::*;

const CHUNK: u32 = 4092;
/// Ordinary scheduling allowance and the equal-thirds tail on two boards.
const TAIL: u32 = 3072;
const LAYERS_WHEN_SKIPPED: u8 = 21;
/// The last layer that stores keys of a prompt's rows. Behind it a row leaves nothing but its place in the windows.
const LAST_SOURCE: u8 = LAYERS_WHEN_SKIPPED - 1;
const TAIL_CHUNKS: u32 = 3;
const GRAIN: u32 = 64;
const ONE_CHUNK_BELOW: u32 = 2048;

const RING: u32 = 256;
/// The rows before a place that must still be in the ring to go on from it.
const WINDOW: u32 = 127;
/// Behind a skipped chunk the rings are exact again after 18 layers of 127 rows.
const CONE: u32 = WINDOW * 18;
/// A shortened prefix must still leave all 256 exact rows of the final
/// ring. The first whole stripe covering 2,286 + 256 rows ends at 2,560.
const EXACT_TAIL: u32 = (CONE + RING).next_multiple_of(GRAIN);

/// How the rows of a prompt's end pass the layers from the last source on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// With every earlier row in sight, as if no chunk had left layers out.
    Exact,
    /// By themselves. The model's makers serve it so, with the last 128 rows (DeepSeek-V4.1 technical report, section 3.2.2).
    /// Where the experts lie in the host's memory each pass of a layer fetches most of them again, and here a prompt has one.
    Alone,
}

/// The rows of such an end, four times the makers', and up to three more: what lies before them is a multiple of four.
pub const ALONE: u32 = 512;
/// A read below this is one chunk.
const ONE_CHUNK_ALONE: u32 = 768;
impl Overlap<'_> {
    /// Keep the same entry point as the original five-age schedule.
    /// One admission and five shared passes precede its ordinary ending.
    pub const MIN_READ: Rows = Rows(6 * CHUNK + TAIL);
    /// All live shared passes must leave at least the exact final ring.
    pub const MIN_TAIL: Rows = Rows(EXACT_TAIL);
}

/// Ordinary rewind bound. Ring::holds also checks the oldest surviving
/// position after all writes, including both unconfirmed copy rounds.
const REACH: u32 = RING - WINDOW - 5;
/// A chat goes on at a multiple of this, and reads one more of them again. Proven on the cards.
const STEP: u32 = 16;

/// A stage's layers, and how long a full chunk takes in one of them.
#[derive(Clone, Copy, Debug)]
pub struct Layers {
    pub count: u8,
    pub full_ms: f64,
}

#[derive(Clone, Debug)]
pub struct DeepSeekV41 {
    pub stages: Vec<Layers>,
    pub lag: Vec<u8>,
    pub ending: Ending,
    /// See `Model::lends`.
    pub lends: bool,
}

/// The part of a layer's time that does not shrink with the rows, and the length of a part.
const FIXED_MS: f64 = 4.0;
const PART_MS: f64 = 30.0;

impl DeepSeekV41 {
    /// Slowest-board (`beat`) and end-to-end (`way`) round times (us) for DeepSeek V4.1 on twelve V100s
    /// (three boards X/Y/P, cut 14/29/40, 32K).
    /// MEASURED 1 January 2027, run `m12n3b` (`answers/many2-trace.txt`, 04:07Z–04:12Z, `8eea189b`) & `answers/rounds.txt` (`86ffa620`):
    ///   - 1 chat (recorded): X busy 2r..6r = 3.02, 3.30, 3.60, 3.95, 4.28 ms; way = 8.8, 9.5, 10.3, 11.1, 12.0 ms.
    ///   - 2 chats (unrecorded): X busy 5r..8r = 5.20, 5.50, 5.83, 6.00 ms; way = 15.1, 15.9, 16.7, 17.8 ms.
    ///   - 3 chats (`rounds.txt` / `rounds-full.txt`): 8r beat 6.55 ms, way 19.56 ms (~300 us/row beat, ~850 us/row way).
    ///   - 4 chats (`steps.txt` +1.25 ms/chat on P): 8r beat 7.80 ms, way 22.11 ms.
    pub const THREE_BOARD_TIMES: WriteTimes = WriteTimes {
        beat: [
            [2740, 3020, 3300, 3600, 3950, 4280,    0,    0],
            [   0, 4300, 4600, 4900, 5200, 5500, 5830, 6000],
            [   0,    0, 5050, 5350, 5650, 5950, 6250, 6550],
            [   0,    0,    0, 6600, 6900, 7200, 7500, 7800],
        ],
        way: [
            [8100,  8800,  9500, 10300, 11100, 12000,     0,     0],
            [   0, 12400, 13300, 14200, 15100, 15900, 16700, 17800],
            [   0,     0, 15310, 16160, 17010, 17860, 18710, 19560],
            [   0,     0,     0, 18710, 19560, 20410, 21260, 22110],
        ],
        part_us: 16_800,
    };

    /// Slowest-board (`beat`, P = 20 layers + drafter + head) and end-to-end (`way`, order to words)
    /// round times (us) for DeepSeek V4.1 on eight V100s with resident EXL3 (`crew_eight`, two boards 0..20 and 20..40).
    /// MEASURED 1 January 2027, 04:20Z–04:26Z, run `join7a` (`b8b50b24`, 8 V100-SXM2-32GB 185 W, 32K, `answers/rounds8.txt`):
    ///   - 1 chat (two chats alone, line full): 2..6r beat = 5.45, 5.81, 6.17, 6.66, 7.29 ms; way = 11.90, 12.50, 12.80, 13.40, 14.25 ms.
    ///   - 2 chats (two shared rounds): 4..8r beat = 8.17, 8.64, 9.09, 9.52, 10.09 ms; way = 16.70, 17.20, 17.50, 18.10, 18.80 ms
    ///     (2..3r extrapolated at ~470 us/row beat, ~500 us/row way; 3..4 chats +1.95 ms/chat beat, +2.90 ms/chat way ESTIMATE).
    pub const TWO_BOARD_EXL3_TIMES: WriteTimes = WriteTimes {
        beat: [
            [5090, 5450, 5810,  6170,  6660,  7290,     0,     0],
            [   0, 7230, 7700,  8170,  8640,  9090,  9520, 10090],
            [   0,    0, 9650, 10120, 10590, 11040, 11470, 12040],
            [   0,    0,    0, 12070, 12540, 12990, 13420, 13990],
        ],
        way: [
            [11300, 11900, 12500, 12800, 13400, 14250,     0,     0],
            [    0, 15700, 16200, 16700, 17200, 17500, 18100, 18800],
            [    0,     0, 19100, 19600, 20100, 20400, 21000, 21700],
            [    0,     0,     0, 22500, 23000, 23300, 23900, 24600],
        ],
        part_us: 25_000,
    };

    /// The three boards that serve today.
    pub fn three_stages() -> Self {
        let layers = |count, full_ms| Layers { count, full_ms };
        DeepSeekV41 { stages: vec![layers(14, 29.0), layers(14, 30.0), layers(12, 34.0)], lag: vec![1, 2], ending: Ending::Exact, lends: true }
    }

    /// Keep the same row boundaries and skipped layers as the three-board
    /// read. Only the split into parts depends on the boards present.
    pub fn next_chunk_with_staged_rows(&self, r: &Reading) -> Cut {
        if self.ending == Ending::Alone && !r.every_row {
            return self.chunk_before_alone(r);
        }
        let whole = r.end.since(r.began).0;
        // Below two thousand rows the split was priced on equal
        // quarters. Keep a ragged single pass whole on that path.
        if !r.every_row && (whole >= ONE_CHUNK_BELOW || whole.is_multiple_of(4)) {
            self.cut(r, staged_rows(r.end.since(r.at).0, whole), EXACT_TAIL)
        } else {
            self.ordinary_chunk(r)
        }
    }

    fn ordinary_chunk(&self, r: &Reading) -> Cut {
        self.cut(r, chunk_rows(r.end.since(r.at).0, r.end.since(r.began).0), TAIL)
    }

    /// Full chunks to the last source, then the end by itself through all layers.
    fn chunk_before_alone(&self, r: &Reading) -> Cut {
        let (whole, left) = (r.end.since(r.began).0, r.end.since(r.at).0);
        let ending = ALONE + whole % 4;
        let (rows, depth) = if whole < ONE_CHUNK_ALONE {
            (left, Depth::All)
        } else if left <= ending {
            (left, Depth::Alone { from: LAST_SOURCE })
        } else {
            // A rest below 64 rows takes a stripe from the full chunk before it.
            let before = left - ending;
            let rows = if (CHUNK + 1..CHUNK + GRAIN).contains(&before) { before - GRAIN } else { before.min(CHUNK) };
            (rows, Depth::First { layers: LAYERS_WHEN_SKIPPED })
        };
        let save = (left == rows).then_some(Save::Prompt);
        Cut { rows: Rows(rows), depth, parts: self.parts(rows, depth), save }
    }

    fn cut(&self, r: &Reading, rows: u32, tail: u32) -> Cut {
        let to = r.at.0 + rows;
        let skipped = !r.every_row && to + tail <= r.end.0;
        let depth = if skipped { Depth::First { layers: LAYERS_WHEN_SKIPPED } } else { Depth::All };
        let chunks = to / CHUNK;
        let edge = skipped && r.from_edge && rows == CHUNK && to.is_multiple_of(CHUNK) && (chunks <= 4 || chunks.is_multiple_of(8));
        let save = if to == r.end.0 { Some(Save::Prompt) } else { edge.then_some(Save::Place) };
        Cut { rows: Rows(rows), depth, parts: self.parts(rows, depth), save }
    }

    fn parts(&self, rows: u32, depth: Depth) -> Vec<u8> {
        // round.rs uses the writing kernels for a read of up to six rows.
        // Even the whole six-row round fits a 30 ms part on the three boards.
        if rows <= 6 && self.stages.len() == 3 {
            return vec![1; 3];
        }
        let mut left = match depth {
            Depth::All | Depth::Alone { .. } => u8::MAX,
            Depth::First { layers } => layers,
        };
        self.stages
            .iter()
            .map(|stage| {
                let run = stage.count.min(left);
                left -= run;
                let layer = FIXED_MS + (stage.full_ms - FIXED_MS) * f64::from(rows.min(CHUNK)) / f64::from(CHUNK);
                ((f64::from(run) * layer / PART_MS).round_ties_even() as u8).min(run).max(1)
            })
            .collect()
    }

    /// Where a chat can go on in a slot whose rows are its own for the first `same` words.
    pub fn go_on(&self, memory: &Memory, record: Option<&Record>, words: &[Word], same: Pos) -> Option<Start> {
        let at = (same.0.min(words.len() as u32 - 1) / STEP * STEP).checked_sub(STEP)?;
        if let Some(record) = record {
            let near = (record.done.0.saturating_sub(REACH)..=record.done.0).contains(&at);
            if near && memory.ring.holds(at) && at <= record.shared(words).0 {
                return Some(Start::Slot { at: Pos(at), from_copy: false });
            }
        }
        let copy = memory.copy.as_ref().filter(|copy| words.starts_with(&copy.prompt))?;
        let end = copy.ring.end.0;
        let at = at.min(end) / STEP * STEP;
        let fits = at + REACH >= end && copy.ring.holds(at);
        fits.then_some(Start::Slot { at: Pos(at), from_copy: !memory.ring.holds(at) })
    }
}

/// Which rows a ring holds exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ring {
    pub from: Pos,
    pub end: Pos,
}

impl Ring {
    /// A chat can go on at `at`: the window before it is there.
    fn holds(&self, at: u32) -> bool {
        at > 0 && at <= self.end.0 && self.from.0 <= at.saturating_sub(WINDOW)
    }
}

/// The rings of a slot, and their copy from the end of the last prompt that was read in it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Memory {
    pub ring: Ring,
    copy: Option<Copy>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Copy {
    ring: Ring,
    prompt: Arc<[Word]>,
}

impl Memory {
    /// What a saved chat's rings hold.
    pub fn saved(ring: Ring) -> Self {
        Memory { ring, copy: None }
    }
}

impl Model for DeepSeekV41 {
    type Memory = Memory;
    type Proposal = Rows;

    fn sizes(&self) -> Sizes {
        Sizes { chunk: Rows(CHUNK), tail: Rows(TAIL), tail_chunks: TAIL_CHUNKS }
    }

    fn lag(&self) -> &[u8] {
        &self.lag
    }

    fn lends(&self) -> bool {
        self.lends
    }

    fn next_chunk(&self, r: &Reading) -> Cut {
        if self.stages.len() == 3 || self.ending == Ending::Alone {
            self.next_chunk_with_staged_rows(r)
        } else {
            self.ordinary_chunk(r)
        }
    }

    fn unused(&self) -> Memory {
        Memory::saved(Ring { from: Pos::ZERO, end: Pos::ZERO })
    }

    fn begin(&self, memory: &mut Memory, start: Start, saved: Option<Memory>) {
        match start {
            Start::Empty => *memory = self.unused(),
            Start::Fork { .. } | Start::Waypoint { .. } => panic!("a sliding window cannot fork a prompt"),
            Start::Pages { .. } => panic!("pages alone cannot restore a window"),
            Start::Store { .. } => *memory = Memory::saved(saved.expect("a start from the store without its note").ring),
            Start::Slot { from_copy: true, .. } => {
                memory.ring.from = memory.copy.as_ref().expect("a start from a copy that is not there").ring.from;
            }
            // From here on the chat may leave the copied prompt, and then writes over rows that belong to it.
            Start::Slot { at, .. } => memory.copy = memory.copy.take().filter(|copy| at >= copy.ring.end),
        }
        memory.ring.end = start.at();
    }

    fn ordered(&self, memory: &mut Memory, to: Pos, prompt: &Arc<[Word]>) {
        // Never walk this lower bound back on a shorter replacement write.
        let mut from = memory.ring.from.0.max(to.0.saturating_sub(RING));
        match self.ending {
            Ending::Exact if to.0 as usize + EXACT_TAIL as usize <= prompt.len() => from = from.max(to.0 + CONE),
            // The end begins at or behind this place, and nothing else fills the rings.
            Ending::Alone if (to.0 as usize) < prompt.len() => from = from.max(to.0),
            _ => (),
        }
        memory.ring = Ring { from: Pos(from), end: to };
        if to.0 as usize == prompt.len() {
            memory.copy = Some(Copy { ring: memory.ring, prompt: prompt.clone() });
        }
    }

    fn pick_up(&self, memory: &Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let same = match record {
            Some(record) => record.shared(words),
            None => Pos::of(shared(&memory.copy.as_ref()?.prompt, words)),
        };
        self.go_on(memory, record, words, same)
    }

    fn pick_up_with_prefix<'a>(
        &self,
        memory: &Memory,
        record: Option<&Record>,
        words: &[Word],
        record_prefix: Option<&Prefix>,
        copy_prefix: Option<&Prefix>,
        query_prefix: &dyn Fn() -> Option<&'a Prefix>,
    ) -> Option<Start> {
        if words.len() <= 2 * STEP as usize {
            return None;
        }
        let max_from_words = (words.len() as u32 - 1) / STEP * STEP - STEP;
        let mut prompt_ruled_out = false;
        if let Some(record) = record {
            let mut min_at = record.done.0.saturating_sub(REACH).next_multiple_of(STEP).max(STEP);
            if memory.ring.from.0 > 0 {
                min_at = min_at.max((memory.ring.from.0 + WINDOW).next_multiple_of(STEP));
            }
            let max_at = record.done.0.min(memory.ring.end.0).min(max_from_words) / STEP * STEP;
            if min_at <= max_at {
                let need = (min_at + STEP) as usize;
                let total = record.prompt.len() + record.answer.len();
                if total >= need && words.len() >= need {
                    let aligned = need / BLOCK * BLOCK;
                    // Check the partial trailing block first (at most 255 words), then the block sum.
                    let may = record_slice_eq(record, words, aligned, need)
                        && (aligned == 0
                            || record_prefix.is_none_or(|rp| {
                                rp.is_empty() || query_prefix().is_none_or(|qp| rp.may_match(qp, aligned))
                            }));
                    if may && record_slice_eq(record, words, 0, aligned) {
                        let same = record_shared_from(record, words, need);
                        let at = (same.0.min(words.len() as u32 - 1) / STEP * STEP).checked_sub(STEP)?;
                        if (record.done.0.saturating_sub(REACH)..=record.done.0).contains(&at)
                            && memory.ring.holds(at)
                        {
                            return Some(Start::Slot { at: Pos(at), from_copy: false });
                        }
                    } else if need <= record.prompt.len() {
                        prompt_ruled_out = true;
                    }
                }
            }
        }
        let copy = memory.copy.as_ref()?;
        if prompt_ruled_out && record.is_some_and(|r| Arc::ptr_eq(&r.prompt, &copy.prompt)) {
            return None;
        }
        let copy_len = copy.prompt.len();
        if words.len() < copy_len {
            return None;
        }
        let end = copy.ring.end.0;
        let mut min_at = end.saturating_sub(REACH).next_multiple_of(STEP).max(STEP);
        if copy.ring.from.0 > 0 {
            min_at = min_at.max((copy.ring.from.0 + WINDOW).next_multiple_of(STEP));
        }
        let max_at = end.min(max_from_words) / STEP * STEP;
        if min_at > max_at {
            return None;
        }
        let aligned = copy_len / BLOCK * BLOCK;
        if words[aligned..copy_len] != copy.prompt[aligned..copy_len] {
            return None;
        }
        if aligned > 0
            && let Some(cp) = copy_prefix
            && !cp.is_empty()
            && let Some(qp) = query_prefix()
            && !cp.may_match(qp, aligned)
        {
            return None;
        }
        if words[..aligned] != copy.prompt[..aligned] {
            return None;
        }
        let same = match record {
            Some(record) if Arc::ptr_eq(&record.prompt, &copy.prompt) => {
                Pos::of(copy_len + shared(&record.answer, &words[copy_len..]))
            }
            Some(record) => record.shared(words),
            None => Pos::of(copy_len),
        };
        let at = (same.0.min(words.len() as u32 - 1) / STEP * STEP).checked_sub(STEP)?;
        let at = at.min(end) / STEP * STEP;
        let fits = at + REACH >= end && copy.ring.holds(at);
        fits.then_some(Start::Slot { at: Pos(at), from_copy: !memory.ring.holds(at) })
    }

    fn reach(&self) -> Rows {
        Rows(REACH)
    }
}

/// Endings of ordinary three-board reads. The search in
/// tests/deepseek_cuts.rs prices the three queues, including the return
/// of the oldest bank before the fourth cut. Keep its results here in stripes
/// of 64, so choosing a cut never runs the timing model on the host.
/// ESTIMATE from a short run on twelve V100s. Break close ties with the second host rate.
/// First column is the largest remainder, the other three are the
/// trailing cuts. The first cut takes the balance, including odd rows.
const ENDINGS: &[(u32, [u32; 3])] = &[
    (511, [0, 0, 0]),
    (703, [0, 0, 4]),
    (831, [0, 0, 5]),
    (959, [0, 0, 6]),
    (1087, [0, 0, 7]),
    (1215, [0, 0, 8]),
    (1343, [0, 0, 9]),
    (1471, [0, 8, 5]),
    (1599, [0, 8, 6]),
    (1727, [0, 9, 6]),
    (1855, [0, 10, 6]),
    (1983, [0, 11, 6]),
    (2111, [0, 12, 6]),
    (2239, [0, 12, 7]),
    (2367, [0, 13, 7]),
    (2623, [0, 14, 7]),
    (2751, [0, 15, 7]),
    (2879, [0, 15, 8]),
    (3007, [0, 16, 7]),
    (3135, [0, 16, 8]),
    (3391, [0, 17, 8]),
    (3647, [0, 18, 8]),
    (3903, [0, 19, 8]),
    (4159, [0, 20, 9]),
    (4287, [0, 21, 8]),
    (6207, [19, 14, 7]),
    (6463, [20, 15, 7]),
    (CHUNK + 2816 - 1, [22, 15, 7]),
    (CHUNK + TAIL - 1, [24, 16, 8]),
];

// ESTIMATE from the same grid after a shared prefix. 19 + 14 + 7
// stripes cover the exact ring and let P finish on the smallest pass.
const ASSISTED_END: [u32; 3] = [19, 14, 7];

fn staged_rows(left: u32, whole: u32) -> u32 {
    let (rem, ending) = if whole >= Overlap::MIN_READ.0 {
        let head = (whole - EXACT_TAIL) % CHUNK;
        // Leave no pass shorter than a stripe. Borrow from the last
        // full pass, keeping the final 40 stripes at their priced sizes.
        let borrow = if (1..GRAIN).contains(&head) { GRAIN } else { 0 };
        (head + borrow + EXACT_TAIL, ASSISTED_END)
    } else {
        let rem = whole - whole.saturating_sub(TAIL) / CHUNK * CHUNK;
        let index = ENDINGS.partition_point(|&(limit, _)| limit < rem);
        (rem, ENDINGS[index].1)
    };
    if left > rem {
        // Even a limited issue must finish the preceding cut first.
        return (CHUNK - (whole - left) % CHUNK).min(left - rem);
    }
    // Count back from the end. A previous cut may have been shortened
    // by the desk. In that case stop at the next planned boundary.
    let mut after = 0;
    for stripes in ending.into_iter().rev() {
        let next = after + stripes * GRAIN;
        if next >= left {
            break;
        }
        after = next;
    }
    left - after
}

fn record_slice_eq(record: &Record, words: &[Word], from: usize, to: usize) -> bool {
    if from == to {
        return true;
    }
    let p = record.prompt.len();
    if to <= p {
        record.prompt[from..to] == words[from..to]
    } else if from >= p {
        record.answer[from - p..to - p] == words[from..to]
    } else {
        record.prompt[from..p] == words[from..p] && record.answer[..to - p] == words[p..to]
    }
}

fn record_shared_from(record: &Record, words: &[Word], verified: usize) -> Pos {
    let p = record.prompt.len();
    if verified < p {
        let more = shared(&record.prompt[verified..], &words[verified..]);
        let done = verified + more;
        let ans = if done == p { shared(&record.answer, &words[done..]) } else { 0 };
        Pos::of(done + ans)
    } else {
        let a = verified - p;
        Pos::of(verified + shared(&record.answer[a..], &words[verified..]))
    }
}

/// The rows of the next chunk: `left` to the prompt's end, `whole` when the chat began.
/// The last 3,072 rows go in three equal chunks counted from the end, the rows before them in full chunks; fewer than 64 never stand alone.
fn chunk_rows(left: u32, whole: u32) -> u32 {
    if whole < ONE_CHUNK_BELOW {
        return left.min(CHUNK);
    }
    let tail = whole.min(TAIL);
    let size = tail.div_ceil(TAIL_CHUNKS).next_multiple_of(GRAIN);
    let head = left.saturating_sub(tail);
    if head >= GRAIN {
        return head.min(CHUNK);
    }
    let in_tail = left.min(tail);
    let rows = head + in_tail - (in_tail.div_ceil(size) - 1) * size;
    if rows < GRAIN && left > rows { rows + size } else { rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_chunks(prompt: u32) -> Vec<u32> {
        let mut left = prompt;
        let mut out = vec![];
        while left > 0 {
            out.push(chunk_rows(left, prompt));
            left -= out.last().unwrap();
        }
        out
    }

    #[test]
    fn prompts_are_cut_as_the_rule_says() {
        // by hand from RULES.md, section 6
        assert_eq!(all_chunks(2047), [2047]);
        assert_eq!(all_chunks(2048), [640, 704, 704]);
        assert_eq!(all_chunks(3072), [1024; 3]);
        assert_eq!(all_chunks(4092 + 3072), [4092, 1024, 1024, 1024]);
        assert_eq!(all_chunks(4092 + 3072 + 63), [4092, 63 + 1024, 1024, 1024]);
        assert_eq!(all_chunks(4092 + 3072 + 64), [4092, 64, 1024, 1024, 1024]);
        assert!((2048..40_000).all(|n| all_chunks(n).iter().all(|c| (64..=4092).contains(c))));
    }

    #[test]
    fn parts_follow_the_layer_times() {
        // 14 layers of 29 ms are 13.5 parts of 30 ms, 14 of 30 are 14, 12 of 34 are 13.6 but only 12 layers; a skipped chunk runs 14, 7 and none
        let model = DeepSeekV41::three_stages();
        assert_eq!(model.parts(4092, Depth::All), [14, 14, 12]);
        assert_eq!(model.parts(4092, Depth::First { layers: 21 }), [14, 7, 1]);
        assert_eq!(model.parts(64, Depth::All), [2, 2, 2]);
    }

    #[test]
    fn hash_collision_never_confirms_a_mismatch() {
        let model = DeepSeekV41::three_stages();
        let prompt: Arc<[Word]> = (0..1024).map(|i| Word(100 + i)).collect();
        let mut memory = model.unused();
        model.begin(&mut memory, Start::Empty, None);
        model.ordered(&mut memory, Pos(1024), &prompt);
        let record = Record { prompt: prompt.clone(), pictures: Default::default(), answer: vec![], done: Pos(1024) };

        // Differ inside the hashed blocks (word 100), keeping the trailing block identical.
        let mut other = prompt.to_vec();
        other[100] = Word(999_999);
        // Forge identical sums for both slot and query so `may_match` returns true.
        let forged = Prefix::from_sums(vec![42; 4]);
        let hit = model.pick_up_with_prefix(
            &memory,
            Some(&record),
            &other,
            Some(&forged),
            Some(&forged),
            &|| Some(&forged),
        );
        assert_eq!(hit, None, "a matching sum must never confirm unequal words");
        assert_eq!(hit, model.pick_up(&memory, Some(&record), &other));
    }
}
