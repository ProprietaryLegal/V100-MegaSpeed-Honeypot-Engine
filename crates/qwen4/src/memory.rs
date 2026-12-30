// SPDX-License-Identifier: Apache-2.0
use crate::sift::Sift;
use crate::slot::Track;
use crate::weights::{Experts, Lexical, Mix, Projection, Weights};
use crate::{Sizes, mesh::Mesh};
use doors::{attention::Indexed, draw, experts, head::GreedyHalf, state};
use model::{Lay, Plan, Spot};
use pack::{Head, qwen4::Mixer};

pub const ROWS: i32 = 8;
pub const PASS: u32 = 4096;

/// One live or saved state of the state layers.
fn deltas(layers: usize, cards: usize) -> u64 {
    layers as u64 / 4 * 3 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) / cards as u64
}

/// One live or saved state. The trial has the same lexical layer as the full pack.
fn state(layers: usize, cards: usize) -> u64 {
    deltas(layers, cards) + layers as u64 / 4 * 3 * 128 * 2 + 9 * 8192 * 2
}

fn kv_heads(cards: usize) -> i32 {
    if cards == 1 { 2 } else { 1 }
}

pub fn local_page_bytes(layers: usize, pass: u32, cards: usize) -> u64 {
    let attention = layers / 4;
    // Each extra query scores four groups per page. The first eight fit in the reserve.
    layers::Pool::page_bytes_with(attention, kv_heads(cards), 256) + attention as u64 * 4 * 128 * 2 + u64::from(pass - 8) * 16
}

/// ESTIMATE. Eight candidate states, live input and saved prompt; of the
/// state layers one candidate if written rounds go by letters. The
/// 512 MiB reserve includes 384 MiB for driver and graphs. Each extra row
/// takes 201,496 bytes before alignment, rounded up to 200 KiB.
pub fn fixed(head: &Head, layers: usize, pass: u32, chats: u8, drafts: u32) -> u64 {
    let peers = if head.rank.count() == 1 { 0 } else { Mesh::bytes(head, pass).unwrap() };
    let (spared, sift) = if Mesh::by_letters(head) { (7 * deltas(layers, 4), Sift::bytes()) } else { (0, 0) };
    head.data_bytes as u64
        + if head.drafter.is_some() && drafts > 0 { crate::draft::reserve(head, pass, chats) } else { 0 }
        + peers
        + sift
        + (10 * state(layers, head.rank.count()) - spared) * u64::from(chats)
        + u64::from(chats - 1) * (32 << 20)
        + (512 << 20)
        + u64::from(pass - 8) * (200 << 10)
}

/// Of so many places one behind the other, all of them.
fn repeated(first: Spot, places: usize) -> Spot {
    Spot { bytes: first.bytes * places as u64, ..first }
}

/// Three of four.
fn delta_layers(layers: usize) -> usize {
    layers / 4 * 3
}

pub struct Layer {
    pub read: Mix,
    pub projection: Projection,
    pub mixer: Operator,
    pub out: Projection,
    pub feed: Mix,
    pub experts: Experts,
}

pub enum Operator {
    Delta { conv: Spot, decay: Spot, bias: Spot, norm: Spot, tail: Track, matrices: Track },
    Indexed { qnorm: Spot, knorm: Spot, iqnorm: Spot, iknorm: Spot, tail: Track, pages: Cache },
}

#[derive(Clone, Copy)]
pub struct Cache {
    pub keys: Spot,
    pub values: Spot,
    pub index: Spot,
}

pub struct Sheet {
    pub words: Spot,
    pub places: Spot,
    pub first: Spot,
    pub angles: Spot,
    pub table: Spot,
    pub features: Spot,
    pub dice: Spot,
    pub changes: Spot,
    pub which: Spot,
    pub allowed: Spot,
    pub requests: Spot,
    /// How many rows of the last written round stay, see `Boundary::pending`. All slots' lie one behind the other.
    pub pending: Spot,
}

pub struct Work {
    pub words: Spot,
    pub wide: Spot,
    pub hidden: Spot,
    pub gains: Spot,
    pub scratch: Spot,
    pub projected: Spot,
    pub seen: Spot,
    pub result: Spot,
    pub scores: Spot,
    pub chosen: Spot,
    pub sums: Spot,
    pub probabilities: Spot,
    pub perm: Spot,
    pub ids: Spot,
    pub offsets: Spot,
    pub middle: Spot,
    pub partial: Spot,
    pub routed: Spot,
    pub logits: Spot,
    pub tiles: Spot,
}

pub struct Memory {
    pub plan: Plan,
    pub pool: layers::Pool,
    pub slots: i32,
    pub pass: u32,
    pub sheets: Vec<Sheet>,
    /// All sheets, one behind the other, each of the same size.
    pub letters: Spot,
    pub work: Work,
    pub tracks: Vec<Track>,
    /// Whether written rounds leave what their rows do to the state layers in tapes: over four cards. A chat's two tapes of a layer lie where
    /// a pass that reads puts out its states: it takes what stayed out of them before that, and a written round has its states in place
    /// before it writes a tape.
    pub taped: bool,
    pub zero: Spot,
    pub embed: Spot,
    pub lexical: Lexical,
    pub lexical_tail: Track,
    pub layers: Vec<Layer>,
    pub last: Mix,
    pub head: Spot,
    pub shard: Option<Spot>,
    /// Greedy rows find their words by these.
    pub sift: Option<Sift>,
    pub scan: Option<crate::panels::Scan>,
    pub rank: pack::Rank,
    pub mesh: Option<Mesh>,
    pub draft: Option<crate::draft::Draft>,
    pub reply_bytes: u64,
}

impl Memory {
    pub const LOG_OFFSET: u64 = 256;
    pub fn reply(&self, slot: usize) -> Spot {
        self.plan.answer.part(slot as u64 * self.reply_bytes, self.reply_bytes)
    }

    /// One layer's place of all slots, of which `first` is slot 0's.
    pub fn of_slots(&self, first: Spot) -> Spot {
        repeated(first, self.sheets.len())
    }

    /// Of all state layers and all slots: the states, the rows before them, and the places of the tapes.
    pub fn states(&self) -> [Spot; 3] {
        let mut deltas = self.layers.iter().filter_map(|layer| match layer.mixer {
            Operator::Delta { tail, matrices, .. } => Some([matrices.before, tail.before, matrices.after].map(|first| self.of_slots(first))),
            Operator::Indexed { .. } => None,
        });
        let first = deltas.next().expect("a state layer");
        deltas.fold(first, |whole, next| {
            std::array::from_fn(|i| {
                assert_eq!(next[i].at, whole[i].end(), "the state layers lie one behind the other");
                Spot { bytes: whole[i].bytes + next[i].bytes, ..whole[i] }
            })
        })
    }

    pub fn new(head: &Head, sizes: &Sizes, pages: u32, pass: u32, count: usize, chats: u8, drafts: u32) -> Result<Self, String> {
        let mut lay = Lay::default();
        let all = lay.take(head.data_bytes as u64);
        let mut w = Weights::new(head, all)?;
        let mut tracks = Vec::new();
        let slots = (pages * 16) as i32;
        let capacity = pass as i32;
        let mut kept = Vec::new();
        let letter_from = lay.used();
        let pending = lay.fit(state::QwenDelta::pending_bytes(i32::from(chats)));
        let sheets: Vec<_> = (0..chats)
            .map(|slot| {
                let sheet = Sheet {
                    words: lay.fit(state::Expand::words_bytes(capacity)),
                    places: lay.fit(Indexed::places_bytes(capacity)),
                    first: lay.fit(Indexed::first_bytes()),
                    angles: lay.fit(Indexed::angles_bytes(capacity)),
                    table: lay.fit(Indexed::table_bytes(pages as i32)),
                    dice: lay.take(layers::dice::bytes(ROWS as u64)),
                    changes: lay.fit(draw::Adjust::changes_bytes(desk::Batching::CHANGES as i32)),
                    which: lay.fit(draw::Mask::which_bytes(ROWS)),
                    allowed: lay.fit(draw::Mask::allowed_bytes(ROWS, sizes.vocab as i32)),
                    requests: lay.fit(draw::Logprobs::requests_bytes(ROWS)),
                    pending: pending.part(u64::from(slot) * 16, 16),
                    features: lay.fit(state::Lexical::features_bytes(capacity)),
                };
                kept.extend([sheet.words, sheet.places, sheet.first, sheet.angles, sheet.table, sheet.dice, sheet.features]);
                kept.extend([sheet.changes, sheet.which, sheet.allowed, sheet.requests, sheet.pending]);
                sheet
            })
            .collect();
        let words = lay.fit(state::Expand::words_bytes(capacity));
        kept.push(words);
        let letters = Spot { bytes: words.at - sheets[0].words.at, ..sheets[0].words };
        assert!(sheets.iter().zip(0..).all(|(sheet, slot)| sheet.words.at == letters.at + slot * (letters.bytes / u64::from(chats))));
        kept.push(letters);
        let mut letter = lay.used() - letter_from;
        let cards = head.rank.count() as i32;
        let zero = lay.fit(state::DeltaPart::before_bytes(cards));
        kept.push(zero);
        // These three workspaces have disjoint lifetimes within a layer.
        let scratch = lay.fit(state::Lexical::scratch_bytes(capacity));
        let work = Work {
            words,
            wide: lay.fit(state::Expand::wide_bytes(capacity)),
            hidden: lay.fit(state::Mix::hidden_bytes(capacity)),
            gains: lay.fit(state::Mix::gains_bytes(capacity)),
            scratch,
            projected: lay.take(match cards {
                1 => state::Delta::projected_bytes(capacity).unwrap(),
                _ => state::DeltaPart::projected_bytes(capacity, cards)
                    .unwrap()
                    .max(doors::attention::IndexedPart::projected_bytes(capacity, cards).unwrap()),
            }),
            seen: lay.fit(state::DeltaPart::output_bytes(capacity, cards)),
            result: lay.fit(experts::Shared::result_bytes(capacity)),
            scores: lay.fit(Indexed::scores_bytes(capacity, slots)),
            chosen: lay.fit(Indexed::chosen_bytes(capacity)),
            sums: scratch,
            probabilities: lay.fit(experts::Route::weights_bytes(capacity)),
            perm: lay.fit(experts::Route::perm_bytes(capacity)),
            ids: lay.fit(experts::Route::ids_bytes(capacity)),
            offsets: lay.fit(experts::Route::offsets_bytes(capacity)),
            middle: lay.fit(experts::Skinny::middle_bytes(capacity, 512)),
            partial: scratch,
            routed: lay.fit(experts::Skinny::routed_bytes(capacity)),
            tiles: lay.fit(draw::Tiles::best_bytes(ROWS, sizes.vocab as i32)),
            // Reuse the FP32 greedy scratch for all local half scores, then
            // gather up to eight rows of full vocabulary behind those scores.
            logits: lay.take(GreedyHalf::scores_bytes(ROWS, sizes.vocab as i32).unwrap().max(
                2 * sizes.vocab as u64 * (8 * u64::from(chats) / head.rank.count() as u64 + if head.rank.count() > 1 { 8 } else { 0 }),
            )),
        };
        let reply_bytes = (Self::LOG_OFFSET + draw::Logprobs::logs_bytes(ROWS).unwrap()).next_multiple_of(256);
        let mut answer = lay.take(reply_bytes * u64::from(chats));
        let mesh = Mesh::new(&mut lay, head, pass, work.routed, &mut kept, &mut answer);
        if Mesh::by_letters(head) {
            // A written round's first mixer has the gains of sums among its places, but takes none: nothing comes from before it.
            kept.push(work.gains);
        }
        let embed = w.half("embed_tokens.weight", &[sizes.vocab as usize, 2048])?;
        let mut lexical = None;
        let lexical_tail = Track::new(&mut lay, &mut tracks, chats, state::Lexical::past_bytes().unwrap());
        let mut layers = Vec::new();
        let by_letters = Mesh::by_letters(head);
        let mut deltas = |bytes: Option<u64>| {
            Track::layers(&mut lay, &mut tracks, chats, bytes.expect("a small state"), delta_layers(count) as u64, by_letters)
        };
        let mut tails = deltas(state::DeltaPart::past_bytes(cards)).into_iter();
        let matrices = deltas(state::DeltaPart::before_bytes(cards));
        if by_letters {
            kept.push(repeated(matrices[0].after, delta_layers(count) * usize::from(chats)));
            kept.push(repeated(lexical_tail.after, usize::from(chats)));
        }
        let mut matrices = matrices.into_iter();
        let pool = layers::Pool::with_head_width(&mut lay, count / 4, kv_heads(cards as usize), pages, 256);
        for (i, kind) in sizes.layers[..count].iter().enumerate() {
            let name = format!("layers.{i}");
            if i == 1 {
                lexical = Some(w.lexical(&format!("{name}.ple"))?);
            }
            let read = w.mix(&format!("{name}.attn_hyper_connection"), true)?;
            let (projection, mixer, out) = match kind {
                Mixer::Delta => {
                    let p = format!("{name}.linear_attn");
                    let projection = w.input(&p, *kind)?;
                    let mixer = Operator::Delta {
                        conv: w.half(&format!("{p}.conv1d.weight"), &[8192, 1, 4])?,
                        decay: w.half(&format!("{p}.A_log"), &[32])?,
                        bias: w.half(&format!("{p}.dt_bias"), &[32])?,
                        norm: w.half(&format!("{p}.norm.weight"), &[128])?,
                        tail: tails.next().ok_or("more than three of four layers have a state")?,
                        matrices: matrices.next().ok_or("more than three of four layers have a state")?,
                    };
                    (projection, mixer, w.output(&format!("{p}.out_proj"))?)
                }
                Mixer::Indexed => {
                    let p = format!("{name}.self_attn");
                    let projection = w.input(&p, *kind)?;
                    let pages = Cache { keys: pool.keys[i / 4], values: pool.values[i / 4], index: lay.fit(Indexed::index_bytes(slots)) };
                    kept.extend([pages.keys, pages.values, pages.index]);
                    let tail = Track::new(&mut lay, &mut tracks, chats, Indexed::past_bytes().unwrap());
                    if by_letters {
                        kept.push(repeated(tail.after, usize::from(chats)));
                    }
                    let mixer = Operator::Indexed {
                        qnorm: w.half(&format!("{p}.q_norm.weight"), &[256])?,
                        iqnorm: w.half(&format!("{p}.indexer.q_layernorm.weight"), &[128])?,
                        knorm: w.half(&format!("{p}.k_norm.weight"), &[256])?,
                        iknorm: w.half(&format!("{p}.indexer.k_layernorm.weight"), &[128])?,
                        tail,
                        pages,
                    };
                    (projection, mixer, w.output(&format!("{p}.o_proj"))?)
                }
            };
            let feed = w.mix(&format!("{name}.mlp_hyper_connection"), true)?;
            let experts = w.experts(&mut lay, &format!("{name}.mlp"), 512 / head.rank.count())?;
            layers.push(Layer { read, projection, mixer, out, feed, experts });
        }
        let last = w.mix("hyper_connection_mixer", false)?;
        let panel = w.panels.map(|profile| {
            w.native("lm_head.qpn4", 248320 / head.rank.count() * 2048 * 17 / 32).map(|data| (profile.doors, data))
        }).transpose()?;
        let output = w.half("lm_head.weight", &[sizes.vocab as usize / head.rank.count(), 2048])?;
        // Draft lists still need the scores of every peer. Greedy ranks
        // exchange a single rescored winner apiece.
        let shard = panel.filter(|_| mesh.is_some()).map(|(_, data)| data);
        let scan = panel.filter(|_| mesh.is_none()).map(|(doors, panel)| crate::panels::Scan {
            door: doors.scan, panel, matrix: output,
        });
        let sift = mesh.as_ref().filter(|_| by_letters).map(|mesh| Sift::new(&mut lay, mesh, &mut kept, &mut w.fixed));
        let draft = crate::draft::Draft::read(head, &mut w, &mut lay, &mut kept, pass, chats, drafts, pages * 16)?;
        if draft.is_some() {
            letter += u64::from(chats) * (u64::from(pass.min(2048)) * 516 + 16384);
        }
        if draft.as_ref().is_some_and(crate::draft::Draft::together) {
            // One launch for all chats gets all answers, and finds in them the word of those that had no guesses. A round writes no more of them than it has to say.
            kept.push(answer);
        }
        w.finish()?;
        for slot in 0..usize::from(chats) {
            kept.extend(tracks.iter().map(|track| track.at(slot).before));
        }
        let plan = Plan { here: lay.used(), weights: all, fixed: w.fixed, kept, letter, answer };
        if tracks.iter().map(|t| t.before.bytes).sum::<u64>() != state(count, cards as usize)
            || plan.here + (384 << 20)
                > fixed(head, count, pass, chats, drafts) + u64::from(pages) * local_page_bytes(count, pass, cards as usize)
        {
            return Err("Qwen4 scratch or state exceeds budget".into());
        }
        Ok(Self {
            plan,
            pool,
            slots,
            pass,
            sheets,
            letters,
            work,
            tracks,
            taped: by_letters,
            zero,
            embed,
            lexical: lexical.ok_or("missing PLE")?,
            lexical_tail,
            layers,
            last,
            head: output,
            shard,
            sift,
            scan,
            rank: head.rank,
            mesh,
            draft,
            reply_bytes,
        })
    }
}
