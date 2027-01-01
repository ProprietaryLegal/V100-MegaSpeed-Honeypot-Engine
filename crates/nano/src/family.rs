// SPDX-License-Identifier: Apache-2.0
use crate::draw::Drawing;
use crate::heads::ByRows;
use crate::proposal::{Coded, Proposal, Reduced, Words};
use crate::slot::Slot;
use crate::{FAMILY, Mixer, Sizes};
use desk::{Batching, Pass, Settings, Window};
use model::{Family, Fit, Lay, On, Plan, Spot, Wishes};
use pack::{
    Head, Layout, Rank,
    nano::{Image, Storage},
};
use std::{collections::HashMap, sync::Arc};
use units::{PAGE, Pos, Rows, Time};

pub const VOCAB: i32 = 262144;
pub const D: i32 = 3072;
pub const ROW_BYTES: u64 = 1280;
const LAYER_PAGE: u64 = ROW_BYTES * PAGE as u64;

/// The most rows of a round. On four cards one launch goes through all layers with that many. A round with more goes in single launches and takes three times as long.
pub(crate) fn round_rows(cards: usize, chats: u32) -> u32 {
    let all = 8 * chats;
    if cards == 4 { all.min(doors::NANO_ROWS as u32) } else { all }
}

/// Of a hundred rounds so many had the first guess right, the first two, all three: prose, law, code and reasoning with the best words, and the same at temperature 1.
/// MEASURED on four V100s, 2026-12-29: two chats each behind 1,000 words, 500 words of answer, every round with three guesses.
const FARED: [[u8; 3]; 8] = [[59, 27, 14], [55, 28, 14], [62, 33, 18], [79, 53, 27], [48, 24, 10], [48, 21, 11], [55, 30, 16], [74, 45, 27]];

#[derive(Clone)]
pub(crate) enum ReadWeights {
    Striped,
    Whole(Arc<HashMap<u64, Spot>>),
}

pub struct Nano {
    pub sizes: Sizes,
    ranks: Vec<Rank>,
    bytes: u64,
    // Only the first of each contiguous group of expert matrices is addressed.
    weights: Arc<HashMap<String, Spot>>,
    read_weights: ReadWeights,
}

impl Nano {
    pub(crate) fn weight(&self, name: &str) -> Spot {
        self.weights[name]
    }
}

impl Family for Nano {
    type Part = Share;
    type Policy = crate::Policy;
    fn policy(batching: Batching) -> Self::Policy {
        crate::Policy(batching)
    }

    fn read(heads: &[&Head]) -> Result<Self, String> {
        if !matches!(heads.len(), 2 | 4) {
            return Err("Nano takes two or four cards".into());
        }
        let first = heads[0];
        let sizes = Sizes::read(&first.sizes).map_err(|e| e.to_string())?;
        let params = json::Value::Object(first.sizes.clone());
        let draft = params
            .at("sizes")
            .field("mtp")
            .and_then(|v| v.object())
            .map_err(|e| e.to_string())?;
        for (index, h) in heads.iter().enumerate() {
            if h.family != FAMILY
                || h.rank.index() != index
                || h.rank.count() != heads.len()
                || h.pictures
                || h.fingerprint != first.fingerprint
                || h.sizes != first.sizes
                || h.drafter.as_ref() != Some(draft)
                || h.data_bytes != first.data_bytes
                || h.tensors != first.tensors
                || h.tokenizer != "tekken.json"
                || h.chat_form != "tekken.json"
            {
                return Err(format!("wrong Nano text pack at rank {index}"));
            }
        }
        let image = Image::new(&sizes, first.rank).map_err(|e| e.to_string())?;
        let extra = first.tensors.get(image.planes.len()..).ok_or("short Nano image")?;
        let mut weights = HashMap::new();
        for (p, t) in image.planes.iter().zip(&first.tensors) {
            let layout = match p.storage {
                Storage::Half => Layout::Fp16,
                Storage::Float => Layout::Fp32,
                Storage::Codes => Layout::Mxfp4Rows,
                Storage::Scales => Layout::Mxfp4Scales,
            };
            if p.name != t.name || p.offset != t.offset || p.bytes != t.bytes || p.shape != t.shape || t.layout != layout {
                return Err(format!("unexpected Nano plane at {}", p.name));
            }
            if !p.name.contains(".experts.") || p.name.contains(".experts.0.") {
                weights.insert(
                    p.name.clone(),
                    Spot {
                        on: On::Here,
                        at: p.offset as u64,
                        bytes: p.bytes as u64,
                    },
                );
            }
        }
        // A partial set would let ranks disagree on the exchange sequence.
        // All four headers were compared before looking at any projection.
        let read_weights = if extra.is_empty() && first.data_bytes == image.bytes {
            ReadWeights::Striped
        } else {
            let whole = image.row_matrices();
            let last = whole.last().ok_or("unexpected Nano image extension")?;
            if extra != whole || first.data_bytes != (last.offset + last.bytes).next_multiple_of(pack::STEP) {
                return Err("wrong Nano row matrices or image size".into());
            }
            ReadWeights::Whole(Arc::new(whole.iter().map(|t| {
                let stripe = weights[&t.name["rows.".len()..]];
                (stripe.at, Spot { on: On::Here, at: t.offset as u64, bytes: t.bytes as u64 })
            }).collect()))
        };
        Ok(Self {
            sizes,
            ranks: heads.iter().map(|h| h.rank).collect(),
            bytes: first.data_bytes as u64,
            weights: Arc::new(weights),
            read_weights,
        })
    }

    fn fit(&self, room: u64, wishes: &Wishes) -> Result<Fit<Share>, String> {
        let chats = wishes.chats.unwrap_or(1);
        let read = wishes.pass.unwrap_or(Rows(4096)).0;
        if !(1..=24).contains(&chats) {
            return Err("expected 1–24 Nano chats".into());
        }
        // Reserve private speculative positions so draft writes never touch a shared page.
        let private = (self.sizes.longest / u32::from(chats) / PAGE - 1) * PAGE;
        // Without a word about drafts the drafter guesses, unless it has no room for texts as long as they are asked for.
        let own = if wishes.longest.is_some_and(|n| n.0 > private) { 0 } else { self.sizes.depth };
        let depth = wishes.drafts.map_or(own, |n| n.0);
        if wishes.windows.is_some() || depth > self.sizes.depth {
            return Err("Nano uses no sliding window and proposes up to three words".into());
        }
        let limit = if depth == 0 { self.sizes.longest } else { private };
        let requested = wishes.longest.unwrap_or(Pos(limit)).0;
        if requested > limit {
            return Err(format!(
                "at this chat count Nano can address {limit} positions with {depth} drafts"
            ));
        }
        if !(1..=4096).contains(&read) || !(1..=self.sizes.longest).contains(&requested) {
            return Err("Nano takes 1–24 chats, 1–4096 prompt rows and at most 1048576 positions".into());
        }
        let columns = requested.div_ceil(PAGE);
        let cards = self.ranks.len();
        let limits = vec![Rows(depth); chats.into()];
        // How many words the drafter offers is settled at the start, for each number of chats: every word is a further run for all of them.
        let write = Pass::new(round_rows(cards, chats.into()), 30_000);
        let write = if depth == 0 { write } else { write.drafting_in_levels(cards, &limits, &FARED) };
        let layout = |rank, pages| Share::new(self, rank, chats, read, columns, pages, (depth > 0).then_some((depth, &write)));
        let one_page = layout(self.ranks[0], 1);
        let page_bytes = one_page.cache.len() as u64 * LAYER_PAGE;
        let fixed = one_page.plan.here - page_bytes;
        let max = columns.saturating_mul(u32::from(chats)).min(self.sizes.longest / PAGE);
        let mut pages = (room.saturating_sub(fixed) / page_bytes).min(u64::from(max)) as u32;
        while pages > 0 && model::block_bytes(&layout(self.ranks[0], pages), 0, cards)? > room {
            pages -= 1;
        }
        let available = pages.saturating_sub(u32::from(chats) - 1) * PAGE;
        if available == 0 || wishes.longest.is_some_and(|v| v.0 > available) {
            return Err(format!(
                "Nano needs {fixed} bytes before pages, room for {available} positions after reserving other chats"
            ));
        }
        let parts: Vec<Share> = self.ranks.iter().map(|rank| layout(*rank, pages)).collect();
        model::check_room(&parts, room)?;
        // Qwen4's scheduling estimates for a read. A start measures the writes.
        let batching = Batching {
            company: vec![],
            common: pages,
            window: Window::None,
            drafts: limits,
            read: vec![Pass::new(read, 30_000)],
            write: vec![write],
            mixed: false,
            max_wait: Time(200_000),
        };
        let settings = Settings {
            slots: chats,
            longest: Pos(requested.min(available)),
            company_us: 0,
        };
        Ok(Fit {
            parts,
            batching,
            settings,
            words: self.sizes.vocab,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Tape {
    pub tail: Spot,
    pub state: Spot,
}

#[derive(Clone, Copy)]
pub(crate) enum IndexCache {
    Half(Spot),
    Int8(Spot),
}

impl IndexCache {
    fn draft(lay: &mut Lay, count: u64, pitch: u64) -> Self {
        // Up to 2,048 causal positions every key is selected. Keep that
        // direct walk. Longer proposal tables use two signed groups of 64.
        if pitch <= 2048 {
            Self::Half(lay.take(count * pitch * ROW_BYTES))
        } else {
            Self::Int8(lay.take(count * pitch * (512 * 2 + 128 + 2 * 4)))
        }
    }

    fn spot(self) -> Spot {
        match self {
            Self::Half(at) | Self::Int8(at) => at,
        }
    }
}

pub(crate) struct Draft {
    /// How many words it offers when so many chats write.
    pub pass: Pass,
    pub head: Proposal,
    pub pitch: i32,
    pub history: Spot,
    pub cache: IndexCache,
    pub table: Spot,
    pub target: Spot,
    pub previous: Spot,
    pub places: Spot,
    pub ranges: Spot,
    pub positions: Spot,
    pub word: Spot,
    pub order: Spot,
    pub residual: Spot,
    pub predictions: Vec<Spot>,
}

pub struct Share {
    pub(crate) draft: Option<Draft>,
    pub(crate) words: Words,
    pub(crate) plan: Plan,
    pub(crate) sizes: Sizes,
    pub(crate) weights: Arc<HashMap<String, Spot>>,
    pub(crate) read_weights: ReadWeights,
    /// The attention of a long pass by rows, on four cards whose packs have the row matrices.
    pub(crate) by_rows: Option<ByRows>,
    pub(crate) rank: Rank,
    pub(crate) stride: i32,
    pub(crate) mailbox: Spot,
    pub(crate) wide_mail: Spot,
    pub(crate) latent_mail: Spot,
    pub(crate) rows: u32,
    pub(crate) read: u32,
    pub(crate) pages: u32,
    pub(crate) columns: u32,
    pub(crate) slots: Vec<Slot>,
    pub(crate) tokens: Spot,
    pub(crate) places: Spot,
    pub(crate) positions: Spot,
    pub(crate) spans: Spot,
    pub(crate) asks: Spot,
    pub(crate) table: Spot,
    pub(crate) zero: Spot,
    pub(crate) tapes: Vec<Tape>,
    pub(crate) cache: Vec<Spot>,
    pub(crate) wide: Spot,
    pub(crate) input: Spot,
    pub(crate) shortcut: Spot,
    pub(crate) update: Spot,
    pub(crate) routed: Spot,
    pub(crate) projected: Spot,
    pub(crate) conv: Spot,
    pub(crate) gated: Spot,
    pub(crate) mixed: Spot,
    pub(crate) kv: Spot,
    pub(crate) raw: Spot,
    pub(crate) iq: Spot,
    pub(crate) mixer_work: Spot,
    pub(crate) picked: Spot,
    pub(crate) scores: Spot,
    pub(crate) ids: Spot,
    pub(crate) gains: Spot,
    pub(crate) latent: Spot,
    pub(crate) totals: Spot,
    pub(crate) normed: Spot,
    pub(crate) mid: Spot,
    pub(crate) offers: Spot,
    pub(crate) joined: Spot,
    pub(crate) best: Spot,
    pub(crate) drawing: Drawing,
    pub(crate) logs: Spot,
}

impl Share {
    pub(crate) fn peer(&self, i: usize) -> Spot {
        let on = if i == self.rank.index() { On::Here } else { On::Peer(i as u8) };
        Spot { on, ..self.mailbox }
    }

    fn new(model: &Nano, rank: Rank, chats: u8, read: u32, columns: u32, pages: u32, drafter: Option<(u32, &Pass)>) -> Self {
        let mut lay = Lay::default();
        let weights = lay.take(model.bytes);
        let cards = rank.count() as u64;
        let heads = 24 / cards;
        let count = u64::from(chats);
        let rows = read.max(u32::from(chats) * 8);
        let n = u64::from(rows);
        let row = n * D as u64 * 2;
        let tokens = lay.take(n * 4);
        let places = lay.take(n * 4);
        let positions = lay.take(n * 8);
        // A single prompt can have a saved prefix and a final page.
        let spans = lay.take(count.max(2) * 16);
        let asks = lay.take(count * 8 * 4);
        let table = lay.take(count * u64::from(columns) * 4);
        let letter = table.end() - tokens.at + 256 + count * 8;
        let mut kept = vec![tokens, places, positions, spans, asks, table];
        let tail_bytes = heads * 704 * 3 * 2;
        let state_bytes = heads * 128 * 64 * 4;
        let zero = lay.take(state_bytes.max(tail_bytes));
        kept.push(zero);
        let tapes = model
            .sizes
            .blocks
            .iter()
            .filter(|b| b.mixer == Mixer::Gdp)
            .map(|_| {
                let tail = lay.take(count * 10 * tail_bytes);
                let state = lay.take(count * 10 * state_bytes);
                kept.extend([tail, state]);
                Tape { tail, state }
            })
            .collect();
        let wide = lay.take(row * 3);
        let input = lay.take(row);
        let shortcut = lay.take(row);
        let update = lay.take(row);
        let routed = lay.take(row);
        // These names describe disjoint lifetimes. A launch uses only one view.
        let projected = lay.take(n * heads * 772 * 2);
        let conv = lay.take(n * heads * 704 * 2);
        let gated = lay.take(n * heads * 64 * 4);
        // A long pass cuts its rows in four, and the first cards have one more.
        let quartered = n.next_multiple_of(4);
        let mixed = lay.take(quartered * (4096 / cards) * 2);
        let kv = lay.take(n * 512 * 2);
        let raw = lay.take(n * 132 * 2);
        let iq = lay.take(n * 512 * 2);
        // Once the router's join has consumed both local lists, GDP
        // can use their space while experts occupy the usual intermediate.
        let list_bytes = n * 2048 * 4;
        // A walk has more of a row than the single launches, but of few rows.
        let walked = |each: u64| doors::NANO_ROWS as u64 * each;
        let whole = cards == 4 && matches!(model.read_weights, ReadWeights::Whole(_));
        let score_bytes = list_bytes.max(walked(doors::NANO_SCORES)).max(if whole { ByRows::LISTS } else { 0 });
        let mixer_work = lay.take(list_bytes + score_bytes);
        let picked = mixer_work.part(0, list_bytes);
        let scores = mixer_work.part(list_bytes, score_bytes);
        let ids = lay.take(n * 10 * 4);
        let gains = lay.take(n * 10 * 4);
        let latent = lay.take(n * 768 * 2);
        let totals = lay.take(quartered * 768 * 2);
        let normed = lay.take(n * 768 * 2);
        let expert = n * 10 * (4096 / cards) * 2;
        let search = if cards == 4 {
            crate::read::search_bytes(read as i32, columns as i32, whole)
        } else {
            0
        };
        let mid = lay.take(expert.max(search).max(walked(doors::NANO_MID)));
        let local = (count * 8).min(128) * (VOCAB as u64 / cards / 64) * 8;
        let offers = lay.take(local);
        let joined = lay.take(local * cards);
        let words = if cards == 4 { Words::Planned(Coded::new(&mut lay)) } else { Words::Full };
        let drawing = Drawing::new(&mut lay, count, cards);
        kept.extend(drawing.inputs());
        let letter = letter + drawing.inputs().iter().map(|s| s.bytes).sum::<u64>() + count * 5 * 16;
        let stride = row.max(local).max(drawing.scores.bytes) as i32;
        let mut fixed = Vec::new();
        let mut draft = drafter.map(|(_, pass)| {
            let per_chat = u64::from(columns + 1);
            let pitch = per_chat * u64::from(PAGE);
            let table = lay.take(count * per_chat * 4);
            let indices = (0..(count * per_chat) as i32).flat_map(i32::to_le_bytes).collect::<Vec<_>>();
            fixed.push((table, indices));
            let ranges = lay.take(count * 8);
            let cache = IndexCache::draft(&mut lay, count, pitch);
            let history = lay.take(count * 10 * D as u64 * 2);
            kept.extend([ranges, cache.spot(), history]);
            Draft {
                pass: pass.clone(),
                head: if cards == 4 { Proposal::Planned(Reduced::new(&mut lay)) } else { Proposal::Full },
                pitch: pitch as i32,
                history,
                cache,
                table,
                target: lay.take(row),
                previous: lay.take(row),
                places: lay.take(n * 4),
                ranges,
                positions: lay.take(count * 8),
                word: lay.take(count * 4),
                order: lay.take(count * 4),
                residual: lay.take(row),
                predictions: Vec::new(),
            }
        });
        let by_rows = whole.then(|| ByRows::new(&mut lay, model));
        kept.extend(by_rows.iter().flat_map(ByRows::made));
        let best = lay.take(count * 8 * 4);
        if let Some(m) = &mut draft {
            m.predictions = (0..drafter.expect("a drafter").0).map(|_| lay.take(count * 4)).collect();
        }
        let logs = lay.take(Drawing::log_bytes(count));
        let mailbox = lay.take(256 + 2 * (cards - 1) * stride as u64);
        let answer = Spot {
            bytes: mailbox.at - best.at + 16,
            ..best
        };
        let wide_mail = lay.fit(doors::links::NanoWide::mail0_bytes(rows as i32, cards as i32, D));
        let latent_mail = lay.fit(doors::links::NanoLatent::mail0_bytes(rows as i32, cards as i32, 768));
        let cache = model
            .sizes
            .blocks
            .iter()
            .filter(|b| b.mixer == Mixer::Dsa)
            .map(|_| lay.take(u64::from(pages) * LAYER_PAGE))
            .collect::<Vec<_>>();
        kept.extend(cache.iter().copied());
        let plan = Plan {
            here: lay.used(),
            weights,
            fixed,
            kept,
            letter,
            answer,
        };
        let mut part = Self {
            draft,
            words,
            plan,
            rank,
            sizes: model.sizes.clone(),
            weights: model.weights.clone(),
            read_weights: model.read_weights.clone(),
            by_rows,
            stride,
            mailbox,
            wide_mail,
            latent_mail,
            rows,
            read,
            pages,
            columns,
            slots: vec![Slot::default(); chats.into()],
            tokens,
            places,
            positions,
            spans,
            asks,
            table,
            zero,
            tapes,
            cache,
            wide,
            input,
            shortcut,
            update,
            routed,
            projected,
            conv,
            gated,
            mixed,
            kv,
            raw,
            iq,
            mixer_work,
            picked,
            scores,
            ids,
            gains,
            latent,
            totals,
            normed,
            mid,
            offers,
            joined,
            best,
            drawing,
            logs,
        };
        let boxes = (0..rank.count()).map(|i| part.peer(i)).collect::<Vec<_>>();
        part.plan.kept.extend(boxes);
        let post = if let Words::Planned(coded) = &part.words { Some(coded.post) } else { None };
        // What a card finds in its own memory from the others in a long pass.
        let from_others = if part.by_rows.is_some() { [part.cache.clone(), vec![input, latent, ids, gains, kv, mixed, totals]].concat() } else { vec![] };
        for i in 0..rank.count() {
            for plane in [wide_mail, latent_mail].into_iter().chain(post).chain(from_others.iter().copied()) {
                part.plan.kept.push(Spot {
                    on: part.peer(i).on,
                    ..plane
                });
            }
        }
        part
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 32 rows go through all layers in one launch on four cards; two cards have no such launch.
    #[test]
    fn no_round_has_more_rows_than_the_launch() {
        assert_eq!([1, 3, 4, 24].map(|chats| round_rows(4, chats)), [8, 24, 32, 32]);
        assert_eq!(round_rows(2, 24), 192);
    }
}
