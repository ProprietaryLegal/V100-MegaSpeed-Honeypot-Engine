// SPDX-License-Identifier: Apache-2.0
use crate::memory::{Memory, PASS, ROWS, fixed, local_page_bytes};
use crate::weights::{Projection, Prompt};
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

// MEASURED 2026-12-28 on V100s at 200 W, 21 laps behind 1000.
// One to eight writers with eight rows each, microseconds. For shorter
// groups ESTIMATE the cost of each additional state from the largest
// increment between adjacent one-row groups, rounded up to 100 us.
fn write_passes(cards: usize, slots: u8) -> Vec<Pass> {
    let (full, extra) = match cards {
        4 => ([11_617, 20_617, 25_468, 31_754, 38_805, 43_271, 48_595, 54_205], 2_300),
        // ESTIMATE for two cards uses the slower single-card curve.
        1 | 2 => ([16_645, 27_786, 35_774, 45_724, 55_907, 63_577, 72_199, 80_544], 3_500),
        _ => unreachable!("Qwen4 accepts one, two or four ranks"),
    };
    (1..=slots)
        .map(|n| {
            let micros: u64 = full[usize::from(n - 1)] + u64::from(slots - n) * extra;
            Pass::new(ROWS as u32 * u32::from(n), micros.next_multiple_of(1000))
        })
        .collect()
}

/// Microseconds that one card takes for a pass over so many rows. ESTIMATE from the reference. For two cards it is too much.
fn one_reads(rows: u32) -> u64 {
    30_000 + u64::from(rows) * 770
}

/// Rows of a pass over four cards, and what the desk is told that it takes, in microseconds. Whoever makes a pass quicker changes it here and nowhere else: `honeypot time PACK
/// --card ... --behind 30000`. MEASURED 2026-12-30 on four V100s at 185 W behind 30,000 words, where a pass takes longer; behind 1,000 words these take 7,645, 26,186,
/// 33,150, 56,539, 101,039 and 181,572.
const FOUR_READ: [(u32, u64); 6] = [(8, 8_787), (64, 28_389), (256, 39_605), (1024, 67_765), (2048, 120_541), (PASS, 218_856)];

/// The time of the shortest pass in the table that is as long.
fn four_reads(rows: u32) -> u64 {
    FOUR_READ.iter().find(|&&(most, _)| most >= rows).expect("no pass is longer than the last").1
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
        let fixed = fixed(&self.heads[0], self.count, capacity, chats, drafts.0) + eyes;
        let spare = room.checked_sub(fixed).ok_or_else(|| format!("need {fixed} bytes before pages, have {room}"))?;
        let pages = (spare / local_page_bytes(self.count, capacity, self.heads.len())).min(u64::from(self.sizes.longest / PAGE)) as u32;
        let longest = wishes.longest.unwrap_or(Pos(pages * PAGE));
        if longest.0 == 0 || longest.0 > pages * PAGE {
            return Err(format!("Qwen4 has room for {} tokens, requested {}", pages * PAGE, longest.0));
        }
        let pages = pages.min((longest.0.div_ceil(PAGE) + 1) * u32::from(chats));
        let angles = std::sync::Arc::new(layers::Angles::with_width(f64::from(self.sizes.theta), longest.max(Pos(8)), 64));
        let table = std::sync::Arc::new(std::sync::OnceLock::new());
        let parts: Vec<Share> = self
            .heads
            .iter()
            .map(|head| {
                let mut memory = Memory::new(head, &self.sizes, pages, capacity, self.count, chats, drafts.0)?;
                let tower = self.pictures.as_ref().map(|file| crate::tower::Tower::new(&mut memory.plan, head.rank.index(), file.clone()));
                Ok(Share {
                    tower,
                    memory,
                    angles: angles.clone(),
                    sizes: self.sizes.clone(),
                    slots: (0..chats).map(|_| Default::default()).collect(),
                    lexicon: None,
                    table: table.clone(),
                })
            })
            .collect::<Result<_, String>>()?;
        model::check_room(&parts, room)?;
        // MEASURED V100 4, 185 W, 877 MHz, 2026-12-29, one dual-pack
        // pass of 256 behind 1000: 114,872 us. ESTIMATE for up to 8192:
        // add 40% for split reads and longer attention, round up to 5 ms.
        // Leave the writer's wait limit and the other packs unchanged.
        let dual = self.heads.len() == 1 && longest.0 <= 8192
            && matches!(parts[0].memory.layers[0].projection, Projection::Packed { prompt: Prompt::Half(_), .. });
        let read = [8, 64, 256, 1024, 2048]
            .into_iter()
            .filter(|&n| n < pass)
            .chain([pass])
            .map(|n| match self.heads.len() {
                4 => Pass::new(n, four_reads(n)),
                _ if dual && n <= 256 => Pass::new(n, one_reads(n).min(165_000)),
                _ => Pass::new(n, one_reads(n)),
            })
            .collect();
        let write = write_passes(self.heads.len(), chats);
        let max_wait = Time(170_000 + write.last().expect("at least one Qwen4 slot").cost.0);
        // MEASURED 2026-12-28, V100s at 200 W. several.py, 1000
        // context, 400 words, one lap. Preserve explicit limits and the
        // separate drafter's chain length.
        let limits = match (wishes.drafts, &self.heads[0].drafter, self.heads.len()) {
            (None, None, 1) => [0, 0, 7, 7, 7, 7, 7, 7].map(Rows)[..usize::from(chats)].to_vec(),
            (None, None, 4) => [7, 7, 7, 3, 3, 3, 7, 7].map(Rows)[..usize::from(chats)].to_vec(),
            // Keep the requested limit, or seven for an unmeasured two-card pack or drafter.
            _ => vec![drafts; usize::from(chats)],
        };
        let batching = Batching { company: vec![], common: pages, window: Window::None, drafts: limits, read, write, mixed: false, max_wait }.time_writes();
        Ok(Fit { parts, batching, settings: Settings { slots: chats, longest, company_us: 0 }, words: crate::WORDS })
    }
}
