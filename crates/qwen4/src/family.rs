// SPDX-License-Identifier: Apache-2.0
use crate::memory::{Memory, PASS, ROWS, fixed, local_page_bytes};
use crate::mesh::{Mesh, One};
use crate::{FAMILY, Share, Sizes};
use desk::{Batching, Pass, Settings, Window};
use model::{Family, Fit, Wishes};
use pack::Head;
use units::{PAGE, Pos, Rows, Time};

pub struct Qwen4 {
    pictures: Option<std::sync::Arc<pack::Pack>>,
    heads: Vec<Head>,
    count: usize,
    pub sizes: Sizes,
}

/// Chunk size of Qwen4's joined drafter launches (`QwenBlock`, `QwenBlockOne`, `QwenPick`, `QwenPickOne`).
const DRAFT_CHUNK: u32 = 16;

/// Calibrated IncoAI DFlash-2 offers `(predicted %, observed %)` for guesses 1..=7 across
/// prose, law, code, and reasoning (greedy and T=1), derived from 2027-01-01 four-card V100
/// benchmark recordings (`documents/plans/qwen-caps.md`).
const OFFERS: [([u8; 7], [u8; 7]); 72] = [
    ([39, 16, 6, 2, 1, 0, 0], [39, 16, 6, 2, 1, 0, 0]), ([44, 20, 9, 4, 2, 1, 0], [44, 20, 9, 4, 2, 1, 0]), ([50, 25, 12, 6, 3, 1, 1], [50, 25, 12, 6, 3, 1, 1]),
    ([54, 30, 16, 9, 5, 3, 1], [54, 30, 16, 9, 5, 3, 1]), ([60, 35, 21, 13, 7, 4, 3], [60, 35, 21, 13, 7, 4, 3]), ([64, 42, 27, 17, 11, 7, 5], [64, 42, 27, 17, 11, 7, 5]),
    ([70, 48, 34, 23, 16, 11, 8], [70, 48, 34, 23, 16, 11, 8]), ([74, 56, 41, 31, 23, 17, 13], [74, 56, 41, 31, 23, 17, 13]), ([80, 63, 50, 40, 32, 25, 20], [80, 63, 50, 40, 32, 25, 20]),
    ([36, 13, 5, 2, 1, 0, 0], [36, 13, 5, 2, 1, 0, 0]), ([41, 17, 7, 3, 1, 0, 0], [41, 17, 7, 3, 1, 0, 0]), ([46, 21, 10, 5, 2, 1, 0], [46, 21, 10, 5, 2, 1, 0]),
    ([51, 26, 13, 7, 4, 2, 1], [51, 26, 13, 7, 4, 2, 1]), ([56, 32, 18, 10, 6, 3, 2], [56, 32, 18, 10, 6, 3, 2]), ([61, 37, 23, 14, 9, 5, 3], [61, 37, 23, 14, 9, 5, 3]),
    ([66, 44, 29, 19, 13, 8, 6], [66, 44, 29, 19, 13, 8, 6]), ([71, 51, 36, 26, 18, 13, 9], [71, 51, 36, 26, 18, 13, 9]), ([76, 58, 44, 34, 26, 20, 15], [76, 58, 44, 34, 26, 20, 15]),
    ([43, 18, 8, 3, 1, 1, 0], [43, 18, 8, 3, 1, 1, 0]), ([48, 23, 11, 5, 2, 1, 1], [48, 23, 11, 5, 2, 1, 1]), ([53, 28, 15, 8, 4, 2, 1], [53, 28, 15, 8, 4, 2, 1]),
    ([58, 33, 19, 11, 6, 4, 2], [58, 33, 19, 11, 6, 4, 2]), ([63, 39, 25, 15, 10, 6, 4], [63, 39, 25, 15, 10, 6, 4]), ([68, 46, 31, 21, 14, 10, 6], [68, 46, 31, 21, 14, 10, 6]),
    ([73, 53, 38, 28, 20, 15, 11], [73, 53, 38, 28, 20, 15, 11]), ([78, 60, 47, 36, 28, 22, 17], [78, 60, 47, 36, 28, 22, 17]), ([83, 68, 56, 47, 38, 32, 26], [83, 68, 56, 47, 38, 32, 26]),
    ([39, 16, 6, 2, 1, 0, 0], [39, 16, 6, 2, 1, 0, 0]), ([44, 20, 9, 4, 2, 1, 0], [44, 20, 9, 4, 2, 1, 0]), ([49, 24, 12, 6, 3, 1, 1], [49, 24, 12, 6, 3, 1, 1]),
    ([54, 30, 16, 9, 5, 3, 1], [54, 30, 16, 9, 5, 3, 1]), ([59, 35, 21, 12, 7, 4, 3], [59, 35, 21, 12, 7, 4, 3]), ([64, 41, 27, 17, 11, 7, 5], [64, 41, 27, 17, 11, 7, 5]),
    ([69, 48, 33, 23, 16, 11, 8], [69, 48, 33, 23, 16, 11, 8]), ([74, 55, 41, 31, 23, 17, 13], [74, 55, 41, 31, 23, 17, 13]), ([79, 63, 50, 40, 32, 25, 20], [79, 63, 50, 40, 32, 25, 20]),
    ([47, 22, 10, 5, 2, 1, 0], [47, 22, 10, 5, 2, 1, 0]), ([52, 27, 14, 7, 4, 2, 1], [52, 27, 14, 7, 4, 2, 1]), ([57, 32, 18, 10, 6, 3, 2], [57, 32, 18, 10, 6, 3, 2]),
    ([62, 38, 24, 15, 9, 6, 3], [62, 38, 24, 15, 9, 6, 3]), ([67, 45, 30, 20, 13, 9, 6], [67, 45, 30, 20, 13, 9, 6]), ([72, 52, 37, 27, 19, 14, 10], [72, 52, 37, 27, 19, 14, 10]),
    ([77, 59, 45, 35, 27, 21, 16], [77, 59, 45, 35, 27, 21, 16]), ([82, 67, 55, 45, 37, 30, 25], [82, 67, 55, 45, 37, 30, 25]), ([87, 76, 66, 57, 50, 43, 37], [87, 76, 66, 57, 50, 43, 37]),
    ([41, 17, 7, 3, 1, 0, 0], [41, 17, 7, 3, 1, 0, 0]), ([46, 21, 10, 4, 2, 1, 0], [46, 21, 10, 4, 2, 1, 0]), ([51, 26, 13, 7, 3, 2, 1], [51, 26, 13, 7, 3, 2, 1]),
    ([56, 31, 17, 10, 5, 3, 2], [56, 31, 17, 10, 5, 3, 2]), ([61, 37, 22, 14, 8, 5, 3], [61, 37, 22, 14, 8, 5, 3]), ([66, 43, 28, 19, 12, 8, 5], [66, 43, 28, 19, 12, 8, 5]),
    ([71, 50, 35, 25, 18, 13, 9], [71, 50, 35, 25, 18, 13, 9]), ([76, 57, 44, 33, 25, 19, 14], [76, 57, 44, 33, 25, 19, 14]), ([81, 65, 53, 43, 34, 28, 22], [81, 65, 53, 43, 34, 28, 22]),
    ([70, 50, 35, 25, 17, 12, 9], [70, 50, 35, 25, 17, 12, 9]), ([75, 57, 43, 32, 24, 18, 14], [75, 57, 43, 32, 24, 18, 14]), ([80, 65, 52, 42, 34, 27, 22], [80, 65, 52, 42, 34, 27, 22]),
    ([85, 73, 62, 53, 45, 39, 33], [85, 73, 62, 53, 45, 39, 33]), ([90, 82, 74, 67, 60, 55, 49], [90, 82, 74, 67, 60, 55, 49]), ([95, 91, 87, 83, 79, 75, 72], [95, 91, 87, 83, 79, 75, 72]),
    ([98, 96, 94, 92, 90, 89, 87], [98, 96, 94, 92, 90, 89, 87]), ([98, 96, 94, 92, 90, 89, 87], [98, 96, 94, 92, 90, 89, 87]), ([98, 96, 94, 92, 90, 89, 87], [98, 96, 94, 92, 90, 89, 87]),
    ([64, 41, 26, 17, 11, 7, 4], [64, 41, 26, 17, 11, 7, 4]), ([69, 48, 33, 23, 16, 11, 8], [69, 48, 33, 23, 16, 11, 8]), ([74, 55, 41, 30, 22, 17, 12], [74, 55, 41, 30, 22, 17, 12]),
    ([79, 63, 50, 39, 31, 25, 20], [79, 63, 50, 39, 31, 25, 20]), ([84, 71, 60, 50, 42, 36, 30], [84, 71, 60, 50, 42, 36, 30]), ([89, 80, 71, 63, 56, 50, 45], [89, 80, 71, 63, 56, 50, 45]),
    ([94, 89, 84, 79, 74, 70, 66], [94, 89, 84, 79, 74, 70, 66]), ([98, 96, 94, 92, 90, 89, 87], [98, 96, 94, 92, 90, 89, 87]), ([98, 96, 94, 92, 90, 89, 87], [98, 96, 94, 92, 90, 89, 87]),
];

// Joined written-round upper bounds in microseconds for 1..=8 writers of eight rows each behind 1,000 words:
//   - 4 cards: MEASURED 2026-12-30 on four V100s at 185 W (1x8 4,644, 2x8 6,729, 4x8 11,326 us); remaining
//     widths ESTIMATE from those anchors and 8x4 (13,282 us). Replaced by live startup timing before serving.
//   - 1 card (twelve-bit weights, also conservative bound for 2 cards): MEASURED 2027-01-01 on one V100 at
//     200 W (1x1 7.7, 1x4 9.5, 1x8 11.2, 2x4 12.3, 2x8 18.6, 3x8 32.0, 4x4 21.0, 4x8 34.3, 8x2 25.0,
//     8x4 38.6, 8x8 68.4 ms) with ~5% headroom for 185 W; remaining widths ESTIMATE. Start value only
//     (replaced by live startup timing before serving); re-measure with:
//     `honeypot time PACK --card 0 --chats 8 --behind 1000 --rounds 1x1,1x4,1x8,2x4,2x8,3x8,4x4,4x8,8x2,8x4,8x8`.
fn write_passes(cards: usize, slots: u8) -> Vec<Pass> {
    let (full, extra) = match cards {
        4 => ([4_644, 6_729, 11_070, 11_326, 15_720, 17_920, 22_130, 22_560], 500),
        1 | 2 => ([11_800, 19_600, 33_600, 36_100, 51_000, 56_000, 70_000, 72_000], 1_000),
        _ => unreachable!("Qwen4 accepts one, two or four ranks"),
    };
    let mut high = 0u64;
    (1..=slots)
        .map(|n| {
            let micros: u64 = (full[usize::from(n - 1)] + u64::from(slots - n) * extra).next_multiple_of(1000);
            high = high.max(micros);
            Pass::new(ROWS as u32 * u32::from(n), high)
        })
        .collect()
}

/// Rows of a pass on one card (twelve-bit weights), and what the desk is told that it takes, in microseconds.
/// Start value (upcoming pass lanes will shave 7-9 ms and speed up 24-64 rows); whoever makes a pass quicker
/// changes it here (`crates/qwen4/src/family.rs`) and nowhere else, re-measured with:
/// `honeypot time PACK --card 0 --behind 1000` (and `--behind 60000` for long-context check).
/// MEASURED 2027-01-01 on one V100 at 185 W behind 1,000 words (4,096 rows takes ~520 ms behind 1K, ~700 ms
/// behind 60K). At 149.3 ms <= 170 ms budget, 1,024 rows is the pass read beside active writers.
/// Also used as an upper bound for two cards.
const ONE_READ: [(u32, u64); 6] = [(8, 11_300), (64, 42_700), (256, 60_600), (1024, 149_300), (2048, 271_400), (PASS, 520_000)];

/// Rows of a pass over four cards, and what the desk is told that it takes, in microseconds. Whoever makes a pass quicker changes it here and nowhere else: `honeypot time PACK
/// --card ... --behind 30000`. MEASURED 2026-12-30 on four V100s at 185 W behind 30,000 words, where a pass takes longer; behind 1,000 words these take 7,645, 26,186,
/// 33,150, 56,539, 101,039 and 181,572.
const FOUR_READ: [(u32, u64); 6] = [(8, 8_787), (64, 28_389), (256, 39_605), (1024, 67_765), (2048, 120_541), (PASS, 218_856)];

/// The time of the shortest pass in the build's table that is at least `rows` long.
fn read_cost(table: &[(u32, u64)], rows: u32) -> u64 {
    table.iter().find(|&&(most, _)| most >= rows).expect("no pass is longer than the last").1
}

fn one_reads(rows: u32) -> u64 {
    read_cost(&ONE_READ, rows)
}

fn four_reads(rows: u32) -> u64 {
    read_cost(&FOUR_READ, rows)
}

/// Build the desk's batching plan and (when adaptive chunked drafting is active) the shared write pass
/// that startup timing fills with per-chat-count drafter limits.
/// `drafter_steps`: `Some(7)` for 8-row IncoAI, `Some(4)` for 5-row Prexon, `None` when no drafter is attached.
fn plan_batching(
    cards: usize,
    chats: u8,
    pass: u32,
    pages: u32,
    explicit_drafts: Option<Rows>,
    drafter_steps: Option<u32>,
    joined_drafter: bool,
) -> (Batching, Option<Pass>) {
    let drafts = explicit_drafts.unwrap_or(Rows(7));
    // Preserve explicit --drafts N; without it allow up to 7 verification rows per writer so
    // copying chats keep full speed while surest::choose prices every guess against measured rounds.
    let limits = vec![drafts; usize::from(chats)];
    let mut write = write_passes(cards, chats);
    let max_wait = Time(170_000 + write.last().expect("at least one Qwen4 slot").cost.0);
    // When the joined drafter is active and the caller did not pin --drafts N, let startup timing
    // choose the optimal drafter length per chat count (0..=most) from measured 16-row launch costs.
    let draft_pass = if explicit_drafts.is_none() && joined_drafter {
        drafter_steps.map(|most| {
            let timed = write.pop().expect("at least one Qwen4 write pass").drafting_in_chunks(cards, &limits, DRAFT_CHUNK, most, &OFFERS);
            write.push(timed.clone());
            timed
        })
    } else {
        None
    };
    let read = [8, 64, 256, 1024, 2048]
        .into_iter()
        .filter(|&n| n < pass)
        .chain([pass])
        .map(|n| match cards {
            4 => Pass::new(n, four_reads(n)),
            _ => Pass::new(n, one_reads(n)),
        })
        .collect();
    let mut batching = Batching { company: vec![], common: pages, window: Window::None, drafts: limits, read, write, mixed: false, max_wait };
    if draft_pass.is_none() {
        batching = batching.time_writes();
    }
    (batching, draft_pass)
}

impl Qwen4 {
    pub fn with_pictures(mut self, folder: &std::path::Path) -> Result<Self, String> {
        let file = pack::qwen4_eyes::open(folder, &self.heads[0]).map_err(|e| format!("pictures.hpk: {e}"))?;
        if file.is_some() && self.heads.len() != 4 {
            return Err("Qwen4 pictures require a four-card pack".into());
        }
        self.pictures = file.map(std::sync::Arc::new);
        Ok(self)
    }

    pub fn sees(&self) -> bool {
        self.pictures.is_some()
    }
}

impl Family for Qwen4 {
    type Part = Share;
    type Policy = crate::Policy;
    fn policy(batching: Batching) -> Self::Policy {
        crate::Policy(batching)
    }

    fn read(heads: &[&Head]) -> Result<Self, String> {
        if !matches!(heads.len(), 1 | 2 | 4) {
            return Err("expected 1, 2 or 4 ranks".into());
        }
        let head = heads[0];
        for (i, h) in heads.iter().enumerate() {
            if h.family != FAMILY
                || h.rank.index() != i
                || h.rank.count() != heads.len()
                || h.pictures
                || h.drafter != head.drafter
                || h.fingerprint != head.fingerprint
                || h.sizes != head.sizes
                || h.data_bytes != head.data_bytes
                || h.tokenizer != head.tokenizer
                || h.chat_form != head.chat_form
                || h.tensors != head.tensors
            {
                return Err(format!("incompatible Qwen4 text rank {i} of {}", heads.len()));
            }
        }
        let sizes = Sizes::read(&head.sizes).map_err(|e| e.to_string())?;
        let count = match head.sizes.get("test_layers") {
            None => sizes.layers.len(),
            Some(n) if matches!(n.at("test_layers").whole::<usize>(), Ok(4)) => 4,
            Some(_) => return Err("expected a four-layer Qwen4 trial".into()),
        };
        if head.drafter.is_some() && count != sizes.layers.len() {
            return Err("IncoAI needs all 40 Qwen4 layers".into());
        }
        Ok(Self { pictures: None, heads: heads.iter().map(|h| (*h).clone()).collect(), sizes, count })
    }

    fn fit(&self, room: u64, wishes: &Wishes) -> Result<Fit<Share>, String> {
        let chats = wishes.chats.unwrap_or(1);
        if !(1..=8).contains(&chats) || wishes.windows.is_some() {
            return Err("Qwen4 takes one to eight chats and no sliding windows".into());
        }
        let pass = wishes.pass.unwrap_or(Rows(PASS)).0;
        let drafts = wishes.drafts.unwrap_or(Rows(7));
        if drafts.0 > 7 {
            return Err("Qwen4 can check at most seven words after the anchor".into());
        }
        if !(8..=PASS).contains(&pass) {
            return Err(format!("Qwen4 accepts passes of 8 to {PASS} rows, requested {pass}"));
        }
        // A short prompt limit must still leave room for eight rows per writer.
        let capacity = pass.max(ROWS as u32 * u32::from(chats));
        let eyes = self.pictures.as_deref().map_or(0, crate::tower::Tower::bytes);
        let base_fixed = fixed(&self.heads[0], self.count, capacity, chats, drafts.0) + eyes;
        let page_bytes = local_page_bytes(self.count, capacity, self.heads.len());
        let door_pages = if One::by_letters(&self.heads[0]) {
            524_288 / PAGE
        } else if Mesh::by_letters(&self.heads[0]) {
            1_048_576 / PAGE
        } else {
            self.sizes.longest / PAGE
        };
        let cap_pages = u64::from((self.sizes.longest / PAGE).min(door_pages));
        let (use_twelve, fixed_all) = if self.heads.len() == 1 && crate::mesh::One::by_letters(&self.heads[0]) {
            let away_bytes = crate::twelve::away(&self.heads[0], &self.sizes, self.count)?.bytes();
            let twelve_bytes = crate::twelve::Twelve::bytes(self.count);
            let extra_scratch = crate::twelve::extra_scratch(capacity);
            let fixed_twelve = base_fixed + twelve_bytes + extra_scratch - away_bytes;
            let forced_off = std::env::var_os("HONEYPOT_QWEN_TWELVE").as_deref().and_then(|v| v.to_str()) == Some("0");
            let chosen = !forced_off && fixed_twelve <= room;
            let fixed_used = if chosen { fixed_twelve } else { base_fixed };
            let tokens = (room.saturating_sub(fixed_used) / page_bytes).min(cap_pages) as u32 * PAGE;
            if chosen {
                eprintln!(
                    "honeypot: qwen4 one-card rounds read twelve-bit weights ({:.1} MiB, {:.1} MiB less than FP16, {} tokens chat room)",
                    twelve_bytes as f64 / 1048576.0,
                    (away_bytes - twelve_bytes - extra_scratch) as f64 / 1048576.0,
                    tokens
                );
            } else {
                eprintln!("honeypot: qwen4 one-card rounds read FP16 weights ({} tokens chat room)", tokens);
            }
            (chosen, fixed_used)
        } else {
            (false, base_fixed)
        };
        let spare = room.checked_sub(fixed_all).ok_or_else(|| format!("need {fixed_all} bytes before pages, have {room}"))?;
        let pages = (spare / page_bytes).min(cap_pages) as u32;
        let longest = wishes.longest.unwrap_or(Pos(pages * PAGE));
        if longest.0 == 0 || longest.0 > pages * PAGE {
            return Err(format!("Qwen4 has room for {} tokens, requested {}", pages * PAGE, longest.0));
        }
        let pages = pages.min((longest.0.div_ceil(PAGE) + 1) * u32::from(chats));
        let angles = std::sync::Arc::new(layers::Angles::with_width(f64::from(self.sizes.theta), longest.max(Pos(8)), 64));
        let table = std::sync::Arc::new(std::sync::OnceLock::new());
        let joined_drafter = Mesh::by_letters(&self.heads[0]) || One::by_letters(&self.heads[0]);
        let drafter_steps = self.heads[0]
            .drafter
            .as_ref()
            .map(|config| pack::qwen4::draft::Shape::read(config).map(|s| s.steps()).map_err(|e| e.to_string()))
            .transpose()?;
        let (batching, draft_pass) =
            plan_batching(self.heads.len(), chats, pass, pages, wishes.drafts, drafter_steps, joined_drafter);
        let parts: Vec<Share> = self
            .heads
            .iter()
            .map(|head| {
                let mut memory = Memory::new(head, &self.sizes, pages, capacity, self.count, chats, drafts.0, draft_pass.clone(), use_twelve)?;
                let tower = self.pictures.as_ref().map(|file| crate::tower::Tower::new(&mut memory.plan, head.rank.index(), file.clone()));
                let waypoints = vec![None; usize::from(memory.waypoints)];
                Ok(Share {
                    tower,
                    memory,
                    angles: angles.clone(),
                    sizes: self.sizes.clone(),
                    slots: (0..chats).map(|_| Default::default()).collect(),
                    waypoints,
                    lexicon: None,
                    table: table.clone(),
                })
            })
            .collect::<Result<_, String>>()?;
        model::check_room(&parts, room)?;
        Ok(Fit { parts, batching, settings: Settings { slots: chats, longest, company_us: 0 }, words: crate::WORDS })
    }
}

#[cfg(test)]
mod caps_tests {
    use super::*;
    use desk::{Ask, Chance, Chunk, Desk, Drafts, Draw, Order, Question, Said};
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use units::{ChatNo, Word};

    // Round-time cost models from documents/plans/qwen-caps.md (us, behind 1,000 words),
    // calibrated to the 7 MEASURED 4-card anchors (1x1 3.46, 1x4 3.91, 1x8 4.64, 2x8 6.73,
    // 4x4 7.88, 4x8 11.33, 8x4 13.28 ms) and the 26 MEASURED 1-card rounds in answers/1.log
    // (1.8% mean error across --drafts 7, 3, and 0).
    fn target_us(cards: usize, chats: u32, rows: u32) -> u64 {
        if cards == 4 {
            let one = |r: u32| if r <= 8 { 2_120 + 160 * u64::from(r) } else { 3_120 + 130 * u64::from(r) };
            let comp = |r: u32| if r <= 16 { one(r) } else { (one(r / 2) + one(r - r / 2)) * 83 / 100 };
            let body = if rows <= 32 { comp(rows) } else { comp(rows / 2) + comp(rows - rows / 2) };
            body + 100 * u64::from(chats - 1)
        } else {
            let one = |r: u32| if r <= 8 { 7_800 + 450 * u64::from(r) } else { 10_200 + 500 * u64::from(r) };
            let comp = |r: u32| if r <= 16 { one(r) } else { (one(r / 2) + one(r - r / 2)) * 92 / 100 };
            let body = if rows <= 32 { comp(rows) } else { comp(rows / 2) + comp(rows - rows / 2) };
            body + 420 * u64::from(chats - 1)
        }
    }

    fn draft_us(cards: usize, chats: u32, steps: u32) -> u64 {
        if chats == 0 || steps == 0 {
            return 0;
        }
        let b_launches = chats.div_ceil((DRAFT_CHUNK / (1 + steps)).max(1));
        let p_launches = chats.div_ceil((DRAFT_CHUNK / steps).max(1));
        if cards == 4 {
            u64::from(b_launches) * 760 + u64::from(p_launches) * 320 + 10 * u64::from(chats * steps)
        } else {
            u64::from(b_launches) * 920 + u64::from(p_launches) * 360 + 10 * u64::from(chats * steps)
        }
    }

    /// Build a measured `Batching` + per-chat-count drafter step table for `cards` cards and `slots` slots.
    fn measured_plan(cards: usize, slots: u8, mode: Mode) -> (Batching, Vec<u32>) {
        let explicit = match mode {
            Mode::Adaptive => None,
            Mode::FrozenSeven | Mode::FixedEight => Some(Rows(7)),
            Mode::Fixed(n) => Some(Rows(n)),
        };
        let (batching, _) = plan_batching(cards, slots, PASS, 512, explicit, Some(7), true);
        let widest = 8 * u32::from(slots);
        let drafter = desk::Drafter::Chunked { chunk: DRAFT_CHUNK, most: 7, offers: &OFFERS };
        let steps: Vec<u32> = (1..=slots)
            .map(|c| match mode {
                Mode::Adaptive => drafter
                    .best_guesses(c.into(), Rows(7), Rows(widest - u32::from(c)), |rows, g| {
                        Time(target_us(cards, c.into(), rows.0) + draft_us(cards, c.into(), g.0))
                    })
                    .0,
                Mode::FrozenSeven | Mode::FixedEight => 7,
                Mode::Fixed(n) => n,
            })
            .collect();
        if matches!(mode, Mode::FixedEight) {
            return (batching, steps);
        }
        let mut table: Vec<Vec<Time>> = (1..=slots)
            .map(|c| {
                let d = draft_us(cards, c.into(), steps[usize::from(c - 1)]);
                (1..=widest).map(|r| Time(target_us(cards, c.into(), r) + d)).collect()
            })
            .collect();
        for c in 1..table.len() {
            let (before, rest) = table.split_at_mut(c);
            for (t, &lower) in rest[0].iter_mut().zip(&before[c - 1]) {
                *t = lower.max(*t);
            }
        }
        (batching.with_times(table).unwrap(), steps)
    }

    #[derive(Clone, Copy)]
    enum Mode {
        Adaptive,
        FrozenSeven,
        FixedEight,
        Fixed(u32),
    }

    struct SimSpec {
        prompt: Vec<Word>,
        most: u32,
        /// Per-step conditional draft survival probability in 0..=100 (used for neural draft proposals).
        survival_pct: u32,
        /// If true, the target oracle copies its own prompt from offset 0 (testing host copy speed).
        copies_prompt: bool,
    }

    struct SimResult {
        outputs: BTreeMap<ChatNo, Vec<Word>>,
        write_us: u64,
        write_words: u64,
        full_us: u64,
        full_words: u64,
        copy_rounds: u64,
        copy_words: u64,
    }

    fn oracle_word(seed: u64, pos: u32, copies_prompt: bool, prompt: &[Word]) -> Word {
        if copies_prompt {
            return prompt[(pos as usize) % prompt.len()];
        }
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(pos).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        Word(100 + (x as u32 % 50_000))
    }

    fn run_sim(cards: usize, slots: u8, mode: Mode, specs: &[SimSpec]) -> SimResult {
        let (batching, steps_table) = measured_plan(cards, slots, mode);
        let mut desk = Desk::new(crate::Policy(batching), Settings { slots, longest: Pos(4096), company_us: 0 });
        let mut chats = Vec::new();
        for spec in specs {
            let question = Question {
                prompt: Arc::from(spec.prompt.as_slice()),
                most: Rows(spec.most),
                ends: Arc::from([]),
                draw: Draw::Greedy,
                more: None,
            };
            let no = desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
            chats.push(no);
        }
        let mut by_chat: BTreeMap<ChatNo, (usize, Pos, Vec<Word>)> = chats
            .iter()
            .enumerate()
            .map(|(i, &no)| (no, (i, Pos::of(specs[i].prompt.len()), Vec::new())))
            .collect();
        let mut write_us = 0u64;
        let mut write_words = 0u64;
        let mut full_us = 0u64;
        let mut full_words = 0u64;
        let mut copy_rounds = 0u64;
        let mut copy_words = 0u64;
        let mut now = Time(0);
        let mut rng_step = 0u64;

        let make_drafts = |spec_idx: usize, anchor_pos: u32, steps: u32, rng: &mut u64| -> Drafts {
            if steps == 0 {
                return Drafts::default();
            }
            let spec = &specs[spec_idx];
            let p = f32::from(spec.survival_pct as u16) / 100.0;
            let mut words = Vec::with_capacity(steps as usize);
            let mut chances = Vec::with_capacity(steps as usize);
            let mut alive = true;
            for k in 0..steps {
                *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let hit = ((*rng >> 33) % 100) < u64::from(spec.survival_pct);
                let truth = oracle_word(spec_idx as u64 + 1, anchor_pos + k + 1, spec.copies_prompt, &spec.prompt);
                let guess = if alive && hit {
                    truth
                } else {
                    alive = false;
                    Word(truth.0 + 70_000)
                };
                words.push(guess);
                chances.push(Chance::of(p.powi(k as i32 + 1)).unwrap());
            }
            Drafts { words, parents: vec![], chances }
        };

        while let Some(order) = desk.next(now) {
            let piece = order.piece();
            let said: Vec<Said> = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    let drafting = chunks.iter().filter(|c| matches!(c, Chunk::Read(p) if p.last.is_some())).count();
                    let steps = if drafting == 0 { 0 } else { steps_table[drafting - 1] };
                    for chunk in chunks {
                        let Chunk::Read(p) = chunk else { panic!("unexpected chunk") };
                        if p.last.is_some() {
                            let (idx, _, _) = by_chat[&p.chat];
                            let first = oracle_word(idx as u64 + 1, 0, specs[idx].copies_prompt, &specs[idx].prompt);
                            let drafts = make_drafts(idx, 0, steps, &mut rng_step);
                            out.push(Said { words: vec![first], logs: None, drafts });
                        }
                    }
                    now.0 += 1_000;
                    out
                }
                Order::Write { rounds, .. } => {
                    let c = rounds.len() as u32;
                    let total_rows: u32 = rounds.iter().map(|r| r.rows.0).sum();
                    let drafting = rounds.iter().filter(|r| !r.copies_on).count() as u32;
                    let steps = if drafting == 0 { 0 } else { steps_table[drafting as usize - 1] };
                    let full = rounds.len() == specs.len();
                    let round_cost = target_us(cards, c, total_rows) + draft_us(cards, drafting, steps);
                    write_us += round_cost;
                    if full {
                        full_us += round_cost;
                    }
                    now.0 += round_cost;
                    let mut out = Vec::new();
                    for r in rounds {
                        let (idx, prompt_len, _) = by_chat[&r.chat];
                        let base = r.from.0 - prompt_len.0;
                        let mut emitted = Vec::new();
                        for (i, &w) in r.words.iter().enumerate() {
                            if i > 0 {
                                let expected = oracle_word(idx as u64 + 1, base + i as u32, specs[idx].copies_prompt, &specs[idx].prompt);
                                if w != expected {
                                    break;
                                }
                            }
                            let next = oracle_word(idx as u64 + 1, base + i as u32 + 1, specs[idx].copies_prompt, &specs[idx].prompt);
                            emitted.push(next);
                        }
                        write_words += emitted.len() as u64;
                        if full {
                            full_words += emitted.len() as u64;
                        }
                        if specs[idx].copies_prompt && r.copies_on {
                            copy_rounds += 1;
                            copy_words += emitted.len() as u64;
                        }
                        let anchor_pos = base + emitted.len() as u32;
                        let drafts = if r.copies_on { Drafts::default() } else { make_drafts(idx, anchor_pos, steps, &mut rng_step) };
                        out.push(Said { words: emitted, logs: None, drafts });
                    }
                    out
                }
                _ => panic!("unexpected Qwen4 order"),
            };
            for got in desk.done(piece, said) {
                by_chat.get_mut(&got.chat).unwrap().2.extend(got.words);
            }
            desk.tidy();
        }
        let outputs = by_chat.into_iter().map(|(chat, (_, _, words))| (chat, words)).collect();
        SimResult { outputs, write_us, write_words, full_us, full_words, copy_rounds, copy_words }
    }

    #[test]
    fn one_card_read_times_fit_1024_rows_beside_writers_and_match_twelve_bit() {
        // Monotonic tables covering 8..=PASS.
        for table in [&ONE_READ[..], &FOUR_READ[..]] {
            assert_eq!(table.first().unwrap().0, 8);
            assert_eq!(table.last().unwrap().0, PASS);
            assert!(table.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1));
        }
        // MEASURED 2027-01-01 (1xV100 185 W, 12-bit, behind 1,000 words): 1,024 rows = 149.3 ms <= 170 ms budget,
        // 2,048 rows = 271.4 ms > 170 ms, 4,096 rows ~ 520 ms.
        assert!(one_reads(1024) <= 170_000, "1024 rows took {} us > 170 ms budget", one_reads(1024));
        assert!(one_reads(2048) > 170_000, "2048 rows took {} us <= 170 ms budget", one_reads(2048));
        assert!(one_reads(PASS) <= 550_000, "4096 rows took {} us (expected ~520 ms)", one_reads(PASS));
        // Longest wait bound never exceeds 250 ms (was 225 ms on 4c, 251 ms on 1c).
        let (one, _) = plan_batching(1, 8, PASS, 512, None, Some(7), true);
        let (four, _) = plan_batching(4, 8, PASS, 512, None, Some(7), true);
        assert!(one.max_wait.0 <= 242_000, "1c max_wait {} > 242 ms (budget 250 ms)", one.max_wait.0);
        assert!(four.max_wait.0 <= 193_000, "4c max_wait {} > 193 ms (old 225 ms)", four.max_wait.0);
        // Verify Desk interleaves a 1,024-row read pass beside an active writer on 1 card (was 64 rows),
        // and a 2,048-row read pass beside an active writer on 4 cards.
        for (cards, want_rows) in [(1usize, 1024u32), (4usize, 2048u32)] {
            let (batching, _) = plan_batching(cards, 8, PASS, 1024, None, Some(7), true);
            let mut desk = Desk::new(crate::Policy(batching), Settings { slots: 8, longest: Pos(8192), company_us: 0 });
            let short = Question { prompt: Arc::from([Word(1); 16]), most: Rows(32), ends: Arc::from([]), draw: Draw::Greedy, more: None };
            desk.arrive(Ask { question: short, alone: false, every_row: false }, Time(0)).unwrap();
            let first = desk.next(Time(0)).unwrap();
            desk.done(first.piece(), vec![Said { words: vec![Word(2)], logs: None, drafts: Drafts::default() }]);
            // Writer is now active; arrive a 4,096-word prompt and verify the chunk size beside the writer.
            let long = Question {
                prompt: Arc::from((100..4196).map(Word).collect::<Vec<_>>()),
                most: Rows(8),
                ends: Arc::from([]),
                draw: Draw::Greedy,
                more: None,
            };
            desk.arrive(Ask { question: long, alone: false, every_row: false }, Time(1)).unwrap();
            let next = desk.next(Time(1)).unwrap();
            let Order::Read { chunks, .. } = next else { panic!("expected interleaved read pass beside active writer") };
            let Chunk::Read(p) = &chunks[0] else { panic!("expected Read chunk") };
            assert_eq!(p.rows, Rows(want_rows), "{cards} cards read chunk beside writer");
        }
    }

    #[test]
    fn write_pass_bounds_reflect_joined_rounds_not_dec_28() {
        // Joined rounds (30 Dec 4c, 1 Jan 1c 12-bit): monotonic for every (cards, slots),
        // covering all measured rounds and strictly below Dec 28 bounds (55 ms 4c / 81 ms 1c).
        for cards in [1usize, 2, 4] {
            for slots in 1..=8u8 {
                let passes = write_passes(cards, slots);
                assert!(passes.windows(2).all(|w| w[0].rows < w[1].rows && w[0].cost <= w[1].cost), "{cards}c {slots} slots unordered");
            }
        }
        let four = write_passes(4, 8);
        let one = write_passes(1, 8);
        assert!(four.last().unwrap().cost.0 <= 25_000, "4c 8x8 bound {} us > 25 ms", four.last().unwrap().cost.0);
        assert!(one.last().unwrap().cost.0 <= 72_000, "1c 8x8 bound {} us > 72 ms (old 81 ms)", one.last().unwrap().cost.0);
        // Every MEASURED 1-card 12-bit anchor (200 W, 1 Jan 2027) is covered with headroom.
        for (rows, meas) in [(8u32, 12_300u64), (16, 25_000), (24, 32_000), (32, 38_600), (64, 68_400)] {
            let bound = one.iter().find(|p| p.rows >= Rows(rows)).unwrap().cost.0;
            assert!(bound >= meas, "1c {rows} rows bound {bound} us < measured {meas} us");
        }
    }

    #[test]
    fn explicit_drafts_and_apart_never_enable_adaptive_chunked_drafter() {
        for cards in [1usize, 4] {
            // Default with joined drafter enables Drafter::Chunked { chunk: 16, most } for both IncoAI (7) and Prexon (4).
            for most in [7u32, 4u32] {
                let (adaptive, pass) = plan_batching(cards, 8, PASS, 512, None, Some(most), true);
                let pass = pass.expect("joined drafter enables adaptive pass");
                assert!(matches!(adaptive.write.last().unwrap().drafter(), Some(desk::Drafter::Chunked { chunk: 16, most: m, .. }) if m == most));
                assert_eq!(pass.guesses(units::CardNo(0), 1), Rows(most));
                assert_eq!(adaptive.drafts, vec![Rows(7); 8]);
            }
            // Explicit --drafts N is never overruled.
            for n in [0u32, 1, 3, 7] {
                let (pinned, pass) = plan_batching(cards, 8, PASS, 512, Some(Rows(n)), Some(7), true);
                assert!(pass.is_none(), "explicit --drafts {n} must not use adaptive drafter");
                assert!(pinned.write.last().unwrap().drafter().is_none());
                assert!(pinned.write.last().unwrap().needs_time());
                assert_eq!(pinned.drafts, vec![Rows(n); 8]);
            }
            // Apart drafter or no drafter keeps fixed/copy limits [7; 8] without adaptive chunked drafting.
            for (steps, joined) in [(Some(7), false), (Some(4), false), (None, false), (None, true)] {
                let (b, pass) = plan_batching(cards, 8, PASS, 512, None, steps, joined);
                assert!(pass.is_none());
                assert!(b.write.last().unwrap().drafter().is_none());
                assert_eq!(b.drafts, vec![Rows(7); 8]);
            }
        }
    }

    #[test]
    fn model_desk_writes_more_words_per_second_without_slowing_solo_or_copying() {
        let prompt_for = |i: u32| (0..64).map(|k| Word(1000 + i * 200 + k)).collect::<Vec<_>>();
        // 1. Solo chat: adaptive must never be slower than fixed-8r or frozen-7-step.
        for cards in [4usize, 1] {
            let solo = [SimSpec { prompt: prompt_for(0), most: 120, survival_pct: 64, copies_prompt: false }];
            let fixed = run_sim(cards, 8, Mode::FixedEight, &solo);
            let adaptive = run_sim(cards, 8, Mode::Adaptive, &solo);
            let fixed_wps = fixed.write_words as f64 * 1e6 / fixed.write_us as f64;
            let adapt_wps = adaptive.write_words as f64 * 1e6 / adaptive.write_us as f64;
            assert!(adapt_wps >= fixed_wps * 0.99, "{cards}c solo regressed: {adapt_wps:.1} < {fixed_wps:.1}");
        }
        // 2. Four chats (prose, law, code, reasoning) with proportional lengths so all four write together.
        let four_specs: Vec<_> = [(58u32, 95u32), (61, 100), (64, 110), (87, 210)]
            .into_iter()
            .enumerate()
            .map(|(i, (p, most))| SimSpec { prompt: prompt_for(i as u32), most, survival_pct: p, copies_prompt: false })
            .collect();
        for (cards, min_vs_fixed, min_vs_frozen) in [(4usize, 1.15, 1.06), (1usize, 1.20, 1.00)] {
            let fixed = run_sim(cards, 8, Mode::FixedEight, &four_specs);
            let frozen = run_sim(cards, 8, Mode::FrozenSeven, &four_specs);
            let adapt = run_sim(cards, 8, Mode::Adaptive, &four_specs);
            let wps = |r: &SimResult| r.write_words as f64 * 1e6 / r.write_us as f64;
            assert!(
                wps(&adapt) >= wps(&fixed) * min_vs_fixed,
                "{cards}c 4 chats: adaptive {:.1} vs fixed-8r {:.1} (want >= {min_vs_fixed}x)",
                wps(&adapt),
                wps(&fixed)
            );
            assert!(
                wps(&adapt) >= wps(&frozen) * min_vs_frozen,
                "{cards}c 4 chats: adaptive {:.1} vs frozen-7 {:.1} (want >= {min_vs_frozen}x)",
                wps(&adapt),
                wps(&frozen)
            );
        }
        // 3. Eight chats (2x prose, 2x law, 2x code, 2x reasoning) writing together.
        let eight_specs: Vec<_> = [(58u32, 80u32), (58, 80), (61, 85), (61, 85), (64, 95), (64, 95), (87, 175), (87, 175)]
            .into_iter()
            .enumerate()
            .map(|(i, (p, most))| SimSpec { prompt: prompt_for(i as u32), most, survival_pct: p, copies_prompt: false })
            .collect();
        for (cards, min_vs_fixed, min_session_vs_frozen, min_full_vs_frozen) in [(4usize, 1.45, 1.20, 1.25), (1usize, 1.25, 1.03, 1.06)] {
            let fixed = run_sim(cards, 8, Mode::FixedEight, &eight_specs);
            let frozen = run_sim(cards, 8, Mode::FrozenSeven, &eight_specs);
            let adapt = run_sim(cards, 8, Mode::Adaptive, &eight_specs);
            let wps = |r: &SimResult| r.write_words as f64 * 1e6 / r.write_us as f64;
            let full_wps = |r: &SimResult| r.full_words as f64 * 1e6 / r.full_us as f64;
            assert!(
                wps(&adapt) >= wps(&fixed) * min_vs_fixed,
                "{cards}c 8 chats session: adaptive {:.1} vs fixed-8r {:.1} (want >= {min_vs_fixed}x)",
                wps(&adapt),
                wps(&fixed)
            );
            assert!(
                wps(&adapt) >= wps(&frozen) * min_session_vs_frozen,
                "{cards}c 8 chats session: adaptive {:.1} vs frozen-7 {:.1} (want >= {min_session_vs_frozen}x)",
                wps(&adapt),
                wps(&frozen)
            );
            assert!(
                full_wps(&adapt) >= full_wps(&frozen) * min_full_vs_frozen,
                "{cards}c 8 chats steady-state: adaptive {:.1} vs frozen-7 {:.1} (want >= {min_full_vs_frozen}x)",
                full_wps(&adapt),
                full_wps(&frozen)
            );
        }
        // 4. A copying chat among 8 concurrent writers on 4c keeps full 8-row copy speed even when
        // neural drafting is turned off (steps == 0) for the other 7 prose writers.
        let mut with_copy: Vec<_> = (0..7)
            .map(|i| SimSpec { prompt: prompt_for(i), most: 80, survival_pct: 58, copies_prompt: false })
            .collect();
        with_copy.push(SimSpec { prompt: (20_000..20_128).map(Word).collect(), most: 120, survival_pct: 58, copies_prompt: true });
        let copy_run = run_sim(4, 8, Mode::Adaptive, &with_copy);
        assert!(copy_run.copy_rounds >= 10, "expected copying rounds, got {}", copy_run.copy_rounds);
        let words_per_copy_round = copy_run.copy_words as f64 / copy_run.copy_rounds as f64;
        assert!(words_per_copy_round >= 6.5, "copying chat slowed to {words_per_copy_round:.2} words/round");
    }

    #[test]
    fn greedy_answers_match_word_for_word_for_every_guess_cap() {
        for chats in [1usize, 2, 4, 8] {
            let specs: Vec<_> = (0..chats)
                .map(|i| SimSpec {
                    prompt: (0..96).map(|k| Word(30_000 + i as u32 * 200 + k)).collect(),
                    // Staggered answer lengths so active chat count changes mid-run (triggering dynamic step changes).
                    most: 36 + (i as u32 * 7) % 25,
                    survival_pct: [58, 61, 64, 87][i % 4],
                    copies_prompt: i + 1 == chats && chats >= 2,
                })
                .collect();
            let base = run_sim(4, 8, Mode::Fixed(0), &specs).outputs;
            for mode in [Mode::Fixed(3), Mode::Fixed(7), Mode::Adaptive] {
                let got = run_sim(4, 8, mode, &specs).outputs;
                assert_eq!(got, base, "greedy answer mismatch for {chats} chats");
            }
        }
    }

    #[test]
    fn multi_chat_prompt_arrivals_cut_ttft_and_keep_writer_wait_under_250ms() {
        // Drive the real Desk<Policy> with MEASURED 1-card 12-bit read/write costs on 2, 4, and 8
        // simultaneous arrivals (1,000 and 8,000 words), comparing old 64-row beside-writer reads vs
        // the new 1,024-row table.
        let read_cost_us = |rows: u32, avg_behind: u32| -> u64 {
            let base = if rows <= 8 {
                11_300
            } else {
                let mut found = 520_000u64 * u64::from(rows) / 4096;
                for w in ONE_READ.windows(2) {
                    if rows <= w[1].0 {
                        found = w[0].1 + (w[1].1 - w[0].1) * u64::from(rows - w[0].0) / u64::from(w[1].0 - w[0].0);
                        break;
                    }
                }
                found
            };
            let ctx = u64::from(avg_behind.saturating_sub(1000)) * 180_000 * u64::from(rows) / (59_000 * 4096);
            base + ctx
        };
        let run_arrivals = |n_chats: usize, prompt_len: usize, old_64: bool| -> (u64, u64, u64) {
            let (mut batching, _) = plan_batching(1, 8, PASS, 8192, None, Some(7), true);
            if old_64 {
                batching.read = [8, 64, 256, 1024, 2048, PASS].into_iter().map(|r| Pass::new(r, 30_000 + 770 * u64::from(r))).collect();
                batching.max_wait = Time(170_000 + 81_000);
            }
            let mut desk_new = Desk::new(crate::Policy(batching.clone()), Settings { slots: 8, longest: Pos(32_768), company_us: 0 });
            let mut desk_old = Desk::new(batching, Settings { slots: 8, longest: Pos(32_768), company_us: 0 });
            let mut first_word = BTreeMap::<ChatNo, u64>::new();
            let mut last_write = BTreeMap::<ChatNo, u64>::new();
            for i in 0..n_chats {
                let prompt: Arc<[Word]> = (0..prompt_len).map(|k| Word(100 + (i * 10_000 + k) as u32 % 50_000)).collect();
                let q = Question { prompt, most: Rows(64), ends: Arc::from([]), draw: Draw::Greedy, more: None };
                if old_64 {
                    desk_old.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
                } else {
                    desk_new.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
                }
            }
            let mut now = 0u64;
            let mut max_gap = 0u64;
            while let Some(order) = if old_64 { desk_old.next(Time(now)) } else { desk_new.next(Time(now)) } {
                let piece = order.piece();
                let said = match &order {
                    Order::Read { chunks, .. } => {
                        let total: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                        let beh: u32 = chunks
                            .iter()
                            .map(|c| match c { Chunk::Read(p) => p.from.0 + p.rows.0 / 2, _ => 0 })
                            .max()
                            .unwrap_or(0);
                        now += read_cost_us(total, beh);
                        let mut out = Vec::new();
                        for c in chunks {
                            if let Chunk::Read(p) = c && p.last.is_some() {
                                first_word.insert(p.chat, now);
                                last_write.insert(p.chat, now);
                                out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                            }
                        }
                        out
                    }
                    Order::Write { rounds, .. } => {
                        let c = rounds.len() as u32;
                        let rows: u32 = rounds.iter().map(|r| r.rows.0).sum();
                        // Measured 12-bit write cost (~11.6 ms 1x8 .. ~21 ms 8x2).
                        now += (target_us(1, c, rows) * 90 / 100).max(11_000);
                        let mut out = Vec::new();
                        for r in rounds {
                            if let Some(&prev) = last_write.get(&r.chat) {
                                max_gap = max_gap.max(now - prev);
                            }
                            last_write.insert(r.chat, now);
                            out.push(Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() });
                        }
                        out
                    }
                    _ => panic!("unexpected order"),
                };
                if old_64 {
                    desk_old.done(piece, said);
                    desk_old.tidy();
                } else {
                    desk_new.done(piece, said);
                    desk_new.tidy();
                }
            }
            let last_ttft = *first_word.values().max().unwrap();
            (last_ttft, max_gap, now)
        };
        // 8,000 words: 2 chats (4.9s -> <=2.4s) and 4 chats (14s -> <=5.2s), writer gap always <= 250 ms.
        for (chats, max_ttft_us, min_speedup) in [(2usize, 2_400_000u64, 1.9), (4usize, 5_200_000u64, 2.5)] {
            let (old_ttft, _, old_total) = run_arrivals(chats, 8_000, true);
            let (new_ttft, max_gap, new_total) = run_arrivals(chats, 8_000, false);
            assert!(new_ttft <= max_ttft_us, "{chats}c 8K last first word {new_ttft} us > {max_ttft_us} us (old {old_ttft})");
            assert!(old_ttft as f64 / new_ttft as f64 >= min_speedup, "{chats}c 8K speedup {:.2}x < {min_speedup}x", old_ttft as f64 / new_ttft as f64);
            assert!(new_total < old_total, "{chats}c 8K total time did not improve");
            assert!(max_gap <= 250_000, "{chats}c 8K writer gap {max_gap} us > 250 ms");
        }
        // 1,000 words, 8 chats arriving together: Step 4's end-1 save packs prefixes into two ~4K
        // passes, cutting last first word to <= 1.1 s with writer gap <= 250 ms.
        let (new_ttft, max_gap, _) = run_arrivals(8, 1_000, false);
        assert!(new_ttft <= 1_150_000, "8c 1K simultaneous: {new_ttft} us > 1.15 s");
        assert!(max_gap <= 250_000, "8c 1K simultaneous writer gap {max_gap} us > 250 ms");
        // 1,000 words, 7 chats arriving beside 1 active writer (realistic HTTP stagger):
        // old 64-row rule takes >= 4.0 s while 1,024-row rule finishes in <= 1.35 s with gap <= 250 ms.
        let run_staggered_1k = |old_64: bool| -> (u64, u64) {
            let (mut batching, _) = plan_batching(1, 8, PASS, 8192, None, Some(7), true);
            if old_64 {
                batching.read = [8, 64, 256, 1024, 2048, PASS].into_iter().map(|r| Pass::new(r, 30_000 + 770 * u64::from(r))).collect();
                batching.max_wait = Time(170_000 + 81_000);
            }
            let mut desk = Desk::new(crate::Policy(batching), Settings { slots: 8, longest: Pos(32_768), company_us: 0 });
            let mk = |i: usize| Ask {
                question: Question {
                    prompt: (0..1000).map(|k| Word(100 + (i * 10_000 + k) as u32 % 50_000)).collect(),
                    most: Rows(64),
                    ends: Arc::from([]),
                    draw: Draw::Greedy,
                    more: None,
                },
                alone: false,
                every_row: false,
            };
            desk.arrive(mk(0), Time(0)).unwrap();
            let mut now = 0u64;
            let mut first_word = BTreeMap::<ChatNo, u64>::new();
            let mut last_write = BTreeMap::<ChatNo, u64>::new();
            let mut max_gap = 0u64;
            let mut staggered = false;
            while let Some(order) = desk.next(Time(now)) {
                let piece = order.piece();
                let said = match &order {
                    Order::Read { chunks, .. } => {
                        let total: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                        now += read_cost_us(total, 500);
                        let mut out = Vec::new();
                        for c in chunks {
                            if let Chunk::Read(p) = c && p.last.is_some() {
                                first_word.insert(p.chat, now);
                                last_write.insert(p.chat, now);
                                out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                            }
                        }
                        out
                    }
                    Order::Write { rounds, .. } => {
                        now += (target_us(1, rounds.len() as u32, rounds.iter().map(|r| r.rows.0).sum()) * 90 / 100).max(11_000);
                        let mut out = Vec::new();
                        for r in rounds {
                            if let Some(&prev) = last_write.get(&r.chat) {
                                max_gap = max_gap.max(now - prev);
                            }
                            last_write.insert(r.chat, now);
                            out.push(Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() });
                        }
                        out
                    }
                    _ => panic!("unexpected order"),
                };
                desk.done(piece, said);
                if !staggered && first_word.len() == 1 {
                    staggered = true;
                    for i in 1..8 {
                        desk.arrive(mk(i), Time(now)).unwrap();
                    }
                }
                desk.tidy();
            }
            (*first_word.values().max().unwrap(), max_gap)
        };
        let (old_stag, _) = run_staggered_1k(true);
        let (new_stag, stag_gap) = run_staggered_1k(false);
        assert!(new_stag <= 900_000 && old_stag >= 3_500_000, "staggered 8c 1K: new {new_stag}, old {old_stag}");
        assert!(stag_gap <= 250_000, "staggered 8c 1K writer gap {stag_gap} us > 250 ms");
    }

    #[test]
    fn writer_share_boosts_writers_beside_long_read_without_slowing_arrivals() {
        // Measured round-time tables (us) for 1..=8 chats x 1..=64 rows, matching 1c 12-bit 185 W and 4c 185 W.
        let make_times = |cards: usize| -> Vec<Vec<Time>> {
            let mut out = vec![vec![Time(0); 64]; 8];
            for c in 1..=8usize {
                for r in 1..=64u32 {
                    let raw = if cards == 1 {
                        match (c, r) {
                            (1, ..=8) => 11_200,
                            (2, ..=16) => 18_600,
                            (3, ..=16) => 20_500,
                            (3, ..=24) => 28_000,
                            (4, ..=16) => 21_000,
                            _ => (11_200 + (c as u64 - 1) * 5_500 + u64::from(r) * 700).min(72_000),
                        }
                    } else {
                        match (c, r) {
                            (1, ..=8) => 4_644,
                            (2, ..=16) => 6_729,
                            (3, ..=16) => 7_300,
                            (3, ..=24) => 10_500,
                            (4, ..=16) => 7_600,
                            _ => (4_644 + (c as u64 - 1) * 1_600 + u64::from(r) * 200).min(22_560),
                        }
                    };
                    let prev_r = if r > 1 { out[c - 1][r as usize - 2].0 } else { 0 };
                    let prev_c = if c > 1 { out[c - 2][r as usize - 1].0 } else { 0 };
                    out[c - 1][r as usize - 1] = Time(raw.max(prev_r).max(prev_c));
                }
            }
            out
        };
        let read_us = |cards: usize, rows: u32, prior: u32| -> u64 {
            let base = if cards == 1 { one_reads(rows) } else { four_reads(rows) };
            let extra = if cards == 1 {
                180_000 * u64::from(rows) / 4096 * u64::from(prior.saturating_sub(1000)) / 59_000
            } else {
                37_284 * u64::from(rows) / 4096 * u64::from(prior.saturating_sub(1000)) / 29_000
            };
            base + extra
        };
        // 1. 1, 2, 3 writers beside a 61,000-word reader on 1 card and 4 cards.
        for cards in [1usize, 4] {
            let (base_b, _) = plan_batching(cards, 8, PASS, 8192, None, Some(7), true);
            let b = base_b.with_times(make_times(cards)).unwrap();
            for writers in [1usize, 2, 3] {
                let mut desk = Desk::new(crate::Policy(b.clone()), Settings { slots: 8, longest: Pos(65_536), company_us: 0 });
                let mk = |seed: u32, len: usize, most: u32| Ask {
                    question: Question {
                        prompt: (0..len).map(|k| Word(100 + seed * 30_000 + (k as u32 % 20_000))).collect(),
                        most: Rows(most),
                        ends: Arc::from([]),
                        draw: Draw::Greedy,
                        more: None,
                    },
                    alone: false,
                    every_row: false,
                };
                // Admit writers first and finish their short 64-word prompts so they are actively writing.
                for w in 0..writers {
                    desk.arrive(mk(w as u32, 64, 500), Time(0)).unwrap();
                }
                while let Some(order) = desk.next(Time(0)) {
                    let piece = order.piece();
                    match &order {
                        Order::Read { chunks, .. } => {
                            let n = chunks.iter().filter(|c| matches!(c, Chunk::Read(p) if p.last.is_some())).count();
                            desk.done(piece, vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }; n]);
                        }
                        Order::Write { .. } => {
                            desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; writers]);
                            break;
                        }
                        _ => panic!("unexpected"),
                    }
                }
                // Arrive one 61,000-word reader while the writers are active.
                let long_chat = desk.arrive(mk(9, 61_000, 1), Time(0)).unwrap();
                let mut now = 0u64;
                let mut read_passes = 0u32;
                let mut write_rounds = 0u32;
                let mut last_write = 0u64;
                let mut max_gap = 0u64;
                let mut reader_done = false;
                while !reader_done {
                    let order = desk.next(Time(now)).unwrap();
                    let piece = order.piece();
                    let said = match &order {
                        Order::Read { chunks, .. } => {
                            read_passes += 1;
                            let mut total_r = 0u32;
                            let mut max_prior = 0u32;
                            let mut out = Vec::new();
                            for c in chunks {
                                if let Chunk::Read(p) = c {
                                    total_r += p.rows.0;
                                    max_prior = max_prior.max(p.from.0);
                                    if p.chat == long_chat && p.last.is_some() {
                                        reader_done = true;
                                        out.push(Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() });
                                    }
                                }
                            }
                            now += read_us(cards, total_r, max_prior);
                            out
                        }
                        Order::Write { rounds, .. } => {
                            write_rounds += 1;
                            let rows: u32 = rounds.iter().map(|r| r.rows.0).sum();
                            now += b.round_time(rounds.len(), Rows(rows)).0;
                            max_gap = max_gap.max(now - last_write);
                            last_write = now;
                            vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; rounds.len()]
                        }
                        _ => panic!("unexpected"),
                    };
                    desk.done(piece, said);
                }
                // With THE SHARE active (> 1 s left), writers must get roughly 1/4 of card time:
                // at least 3x more rounds than 1:1 for 1w on 1c, >= 2x for 2w, >= 1.5x for 3w (more on 4c).
                let min_ratio = match (cards, writers) {
                    (1, 1) => 3.5,
                    (1, 2) => 2.2,
                    (1, 3) => 1.5,
                    (4, 1) => 5.0,
                    (4, 2) => 3.5,
                    (4, 3) => 2.5,
                    _ => unreachable!(),
                };
                let ratio = write_rounds as f64 / read_passes as f64;
                assert!(
                    ratio >= min_ratio,
                    "{cards}c W={writers}: write_rounds/read_passes = {write_rounds}/{read_passes} ({ratio:.2}) < {min_ratio}"
                );
                assert!(max_gap <= 250_000, "{cards}c W={writers}: writer gap {max_gap} us > 250 ms");
            }
        }

        // 2. Short prompt (<= 6,000 words on 1c, <= 16,000 on 4c) beside 1 writer keeps exact 1:1 alternation.
        for (cards, short_len) in [(1usize, 6_000usize), (4, 16_000)] {
            let (base_b, _) = plan_batching(cards, 8, PASS, 4096, None, Some(7), true);
            let b = base_b.with_times(make_times(cards)).unwrap();
            let mut desk = Desk::new(crate::Policy(b), Settings { slots: 8, longest: Pos(32_768), company_us: 0 });
            let w_ask = Ask {
                question: Question { prompt: (0..64).map(|k| Word(100 + k)).collect(), most: Rows(200), ends: Arc::from([]), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            };
            desk.arrive(w_ask, Time(0)).unwrap();
            let r0 = desk.next(Time(0)).unwrap();
            desk.done(r0.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
            let short_ask = Ask {
                question: Question { prompt: (0..short_len).map(|k| Word(5000 + k as u32)).collect(), most: Rows(1), ends: Arc::from([]), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            };
            let sc = desk.arrive(short_ask, Time(1)).unwrap();
            let mut consecutive_writes = 0u32;
            let mut max_consecutive = 0u32;
            let mut done = false;
            while !done {
                let order = desk.next(Time(1)).unwrap();
                let piece = order.piece();
                let said = match &order {
                    Order::Read { chunks, .. } => {
                        consecutive_writes = 0;
                        if chunks.iter().any(|c| matches!(c, Chunk::Read(p) if p.chat == sc && p.last.is_some())) {
                            done = true;
                            vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }]
                        } else {
                            vec![]
                        }
                    }
                    Order::Write { rounds, .. } => {
                        consecutive_writes += 1;
                        max_consecutive = max_consecutive.max(consecutive_writes);
                        vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; rounds.len()]
                    }
                    _ => panic!("unexpected"),
                };
                desk.done(piece, said);
            }
            assert_eq!(max_consecutive, 1, "{cards}c {short_len}-word prompt must keep 1:1 alternation");
        }

        // 3. 4 and 8 chats of 8,000 words arriving together on 1c and 4c: last first word and done-after
        //    must stay within <= +3 % of baseline (1:1 alternation).
        for cards in [1usize, 4] {
            let (base_b, _) = plan_batching(cards, 8, PASS, 8192, None, Some(7), true);
            let b = base_b.with_times(make_times(cards)).unwrap();
            for n_chats in [4usize, 8] {
                let run = |use_share: bool| -> (u64, u64) {
                    let mut desk_p = Desk::new(crate::Policy(b.clone()), Settings { slots: 8, longest: Pos(16_384), company_us: 0 });
                    let mut desk_b = Desk::new(b.clone(), Settings { slots: 8, longest: Pos(16_384), company_us: 0 });
                    let mk = |i: usize| Ask {
                        question: Question {
                            prompt: (0..8_000).map(|k| Word(10_000 + i as u32 * 20_000 + k)).collect(),
                            most: Rows(80),
                            ends: Arc::from([]),
                            draw: Draw::Greedy,
                            more: None,
                        },
                        alone: false,
                        every_row: false,
                    };
                    for i in 0..n_chats {
                        if use_share {
                            desk_p.arrive(mk(i), Time(0)).unwrap();
                        } else {
                            desk_b.arrive(mk(i), Time(0)).unwrap();
                        }
                    }
                    let mut now = 0u64;
                    let mut last_ttft = 0u64;
                    loop {
                        let order = if use_share { desk_p.next(Time(now)) } else { desk_b.next(Time(now)) };
                        let Some(order) = order else { break };
                        let piece = order.piece();
                        let said = match &order {
                            Order::Read { chunks, .. } => {
                                let total_r: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                                let max_prior: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.from.0, _ => 0 }).max().unwrap_or(0);
                                now += read_us(cards, total_r, max_prior);
                                let mut out = Vec::new();
                                for c in chunks {
                                    if let Chunk::Read(p) = c && p.last.is_some() {
                                        last_ttft = last_ttft.max(now);
                                        out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                                    }
                                }
                                out
                            }
                            Order::Write { rounds, .. } => {
                                let rows: u32 = rounds.iter().map(|r| r.rows.0).sum();
                                now += b.round_time(rounds.len(), Rows(rows)).0;
                                vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; rounds.len()]
                            }
                            _ => panic!("unexpected"),
                        };
                        if use_share {
                            desk_p.done(piece, said);
                            desk_p.tidy();
                        } else {
                            desk_b.done(piece, said);
                            desk_b.tidy();
                        }
                    }
                    (last_ttft, now)
                };
                let (base_ttft, base_done) = run(false);
                let (new_ttft, new_done) = run(true);
                assert!(
                    new_ttft * 100 <= base_ttft * 103,
                    "{cards}c {n_chats}x8K last first word regressed >3%: new {new_ttft} vs base {base_ttft}"
                );
                assert!(
                    new_done * 100 <= base_done * 103,
                    "{cards}c {n_chats}x8K done-after regressed >3%: new {new_done} vs base {base_done}"
                );
            }
        }
    }
}
