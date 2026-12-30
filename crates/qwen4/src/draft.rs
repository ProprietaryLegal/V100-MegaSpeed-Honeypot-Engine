// SPDX-License-Identifier: Apache-2.0
//! Causal IncoAI DFlash 2. One confirmed ring and one prompt snapshot
//! per slot. A fork always takes its parent's saved ring, never its tail.
use crate::memory::Memory;
use crate::mesh::Mesh;
use crate::round::{Batch, End, Shape};
use crate::weights::Weights;
use doors::draft as d;
use model::{Lay, Letter, Spot, Step, numbers};
use pack::{
    Head,
    qwen4::draft::{self, TAPS, WINDOW},
};
use std::collections::BTreeMap;
use units::{Pos, Word};

// A cancelled verification can return to its incoming boundary. Keep
// eight slots beyond the visible window until the next order commits.
const SLOTS: u32 = WINDOW + 8;
const RING: u64 = SLOTS as u64 * 5120;
const TAP_BYTES: u64 = 5 * 2048 * 2;
const OFFSET: u64 = 32;
// The largest reply is two header words, seven IDs, seven parents and
// seven cumulative probabilities. Peer status follows on a 16-byte boundary.
const STATUS: u64 = OFFSET + 96;
pub const REPLY: u64 = STATUS + 16;

type Planes = BTreeMap<String, Spot>;

#[path = "draft_block.rs"]
mod together;

#[path = "draft_round.rs"]
mod round;
use round::block;

#[path = "draft_screen.rs"]
mod screen;

#[path = "draft_pick.rs"]
mod pick;

/// What is made at the start out of the pack's planes.
pub(crate) fn bind(m: &mut Memory, folder: &std::path::Path) -> Result<(), String> {
    screen::bind(m, folder)?;
    together::bind(m, folder)
}

#[cfg(all(test, feature = "registered-draft"))]
#[path = "draft_test.rs"]
mod real;

pub struct Sheet {
    pub places: Spot,
    pub angles: Spot,
    pub family: Spot,
    pub request: Spot,
    pub first: Spot,
    pub root: Spot,
    pub turns: Spot,
    pub ring: Spot,
    saved: Spot,
    anchor: Spot,
    extra: Spot,
    path: Spot,
}

impl Sheet {
    /// The same places, so many bytes further on.
    fn behind(&self, by: u64) -> Self {
        let on = |spot: Spot| Spot { at: spot.at + by, ..spot };
        Self {
            places: on(self.places),
            angles: on(self.angles),
            family: on(self.family),
            request: on(self.request),
            first: on(self.first),
            root: on(self.root),
            turns: on(self.turns),
            ring: on(self.ring),
            saved: on(self.saved),
            anchor: on(self.anchor),
            extra: on(self.extra),
            path: on(self.path),
        }
    }
}

pub struct Draft {
    panels: Option<crate::panels::Doors>,
    taps: Spot,
    screen: Option<screen::Screen>,
    /// All sheets, one as large as the other.
    all: Spot,
    pub sheets: Vec<Sheet>,
    pub steps: i32,
    pub angles: layers::Angles,
    peers: bool,
    program: round::Work,
}

// A single prompt can drop its prefix while taking the taps. A shared
// pass needs the original offsets until each prompt takes its own suffix.
fn tap_rows(pass: u32, chats: u8) -> u32 {
    if chats == 1 { pass.min(WINDOW) } else { pass }
}

pub fn reserve(head: &Head, pass: u32, chats: u8) -> u64 {
    // Taps, per-slot angle letters and two rings.
    let rows = u64::from(pass.min(WINDOW));
    let beside = u64::from(tap_rows(pass, chats)) * TAP_BYTES
        + u64::from(chats) * (2 * RING + rows * 516 + 16384);
    if Mesh::by_letters(head) {
        // A single set of posts serves successive groups of writers.
        beside + together::Together::bytes() + pick::Pick::bytes()
    } else {
        // A reserve for the block, peer boxes and alignment. Each extra writer needs two
        // banks of three gate/up stripes and local rows for all five layers.
        // Without letters the first group also holds one set of softmax sums
        // per writer.
        let screen = if head.rank.count() == 4 { screen::Screen::bytes() } else { 0 };
        beside + screen + (8 << 20) + u64::from(chats - 1) * (2 << 20) + u64::from(chats.min(round::RINGS) - 1) * d::Causal::sums_bytes(8).unwrap()
    }
}

impl Draft {
    #[allow(clippy::too_many_arguments)]
    pub fn read(
        head: &Head,
        w: &mut Weights,
        lay: &mut Lay,
        kept: &mut Vec<Spot>,
        pass: u32,
        chats: u8,
        steps: u32,
        longest: u32,
    ) -> Result<Option<Self>, String> {
        let Some(config) = &head.drafter else { return Ok(None) };
        draft::validate(config).map_err(|e| e.to_string())?;
        let mut planes = Planes::new();
        draft::planes(|name, shape, split| {
            let mut local = shape.to_vec();
            if split {
                local[0] /= head.rank.count();
            }
            let spot = if w.panels.is_some() && local.len() == 2 && !name.starts_with("candidate_selector.") {
                let key = name.strip_suffix(".weight").ok_or_else(|| format!("invalid draft matrix {name}"))?;
                w.eight(&format!("dflash2.{key}"), local[0], local[1])?
            } else {
                w.half(&format!("dflash2.{name}"), &local)?
            };
            planes.insert(name.to_owned(), spot);
            Ok::<_, String>(())
        })?;
        if steps == 0 {
            return Ok(None);
        }
        // In FP16 these groups are consecutive rows of equal width. A
        // QPN8 plane ends in its own scales and cannot be joined this way.
        if head.rank.count() > 1 && w.panels.is_none() {
            for i in 0..5 {
                let mut join = |part, name, parts: &[&str]| {
                    let get = |key: &str| planes[&format!("layers.{i}.{part}.{key}_proj.weight")];
                    let mut group = get(parts[0]);
                    for &key in &parts[1..] {
                        let next = get(key);
                        if group.end() != next.at {
                            return Err(format!("gap before layers.{i}.{part}.{key}_proj"));
                        }
                        group.bytes += next.bytes;
                    }
                    planes.insert(format!("layers.{i}.{part}.{name}.weight"), group);
                    Ok::<_, String>(())
                };
                join("mlp", "gate_up", &["gate", "up"])?;
                join("self_attn", "kvq", &["k", "v", "q"])?;
            }
        }
        let program = block(planes, lay, kept, head, steps as i32, chats, &mut w.fixed)?;
        let rows = pass.min(WINDOW);
        let taps = lay.fit(d::SizedTap::taps_bytes(tap_rows(pass, chats) as i32, 2048));
        // A launch for several chats finds each one's sheet by its slot.
        let mut one = Lay::default();
        let sheet = Sheet {
            places: one.take(4 * u64::from(rows)),
            angles: one.take(512 * u64::from(rows)),
            family: one.take(32),
            request: one.take(20),
            first: one.take(4),
            root: one.take(4),
            turns: one.take(15 * 512),
            ring: one.take(RING),
            saved: one.take(RING),
            anchor: one.take(4),
            extra: one.take(4),
            path: one.take(32),
        };
        let one = one.used().next_multiple_of(256);
        let all = lay.take(u64::from(chats) * one);
        let sheets: Vec<_> = (0..u64::from(chats)).map(|slot| sheet.behind(all.at + slot * one)).collect();
        kept.push(all);
        Ok(Some(Self {
            panels: w.panels.map(|p| p.doors),
            taps,
            all,
            screen: (head.rank.count() == 4 && program.pick().is_none()).then(|| screen::Screen::new(lay, &mut w.fixed)),
            sheets,
            peers: head.rank.count() > 1,
            program,
            steps: steps as i32,
            angles: layers::Angles::new(10_000_000., Pos(longest.max(pass) + 16)),
        }))
    }

    /// Whether one launch goes through the five layers for all chats.
    pub fn together(&self) -> bool {
        self.program.together().is_some()
    }

    /// What the drafter keeps of these rows of the pass in front of this layer.
    pub fn tap(&self, list: &mut Vec<Step>, layer: usize, first: u64, rows: i32, hidden: Spot) {
        // IncoAI's causal taps are the mixed inputs of the following
        // attention blocks. The unweighted mean is for noncausal drafts.
        if let Some(tap) = TAPS.iter().position(|id| id + 1 == layer) {
            let skip = rows - tap_rows(rows as u32, self.sheets.len() as u8) as i32;
            list.push(
                d::SizedTap { rows: rows - skip, hidden: 2048, tap: tap as i32, input: hidden.from((first + skip as u64) * 4096), taps: self.taps.from(first * TAP_BYTES) }
                    .into(),
            );
        }
    }

    fn window(&self, shape: Shape, first: u64) -> Spot {
        let rows = shape.rows() as u32;
        let kept = rows.min(WINDOW);
        let start = first + u64::from(tap_rows(rows, self.sheets.len() as u8) - kept);
        self.taps.part(start * TAP_BYTES, u64::from(kept) * TAP_BYTES)
    }

    pub fn finish(&self, list: &mut Vec<Step>, m: &Memory, batch: &Batch) {
        self.program.run(list, m, self, batch);
    }

    pub fn put(&self, letter: &mut Letter, shape: Shape, from: u32, saved: Option<usize>) {
        let s = &self.sheets[shape.slot];
        if let Some(slot) = saved {
            letter.copy(s.ring, self.sheets[slot].saved);
        }
        let n = shape.rows() as u32;
        let end = from + n;
        let first = from + n.saturating_sub(WINDOW);
        let rows = u64::from(end - first);
        letter.numbers(s.first, [first as i32]);
        letter.numbers(s.places.part(0, 4 * rows), (first..end).map(|p| (p % SLOTS) as i32));
        self.angles.put(letter, s.angles.part(0, 512 * rows), (first..end).map(Pos));
        if shape.asking() == 0 {
            return;
        }
        let root = if shape.end == End::Verify { from + 1 } else { end };
        letter.numbers(s.root, [root as i32]);
        let count = self.steps as u32 + 8;
        self.angles.put(letter, s.turns.part(0, u64::from(count) * 512), (root..root + count).map(Pos));
        letter.numbers(s.request, [0, shape.asking() as i32, 0, root as i32, 0]);
        if shape.end == End::Verify {
            letter.numbers(s.family.part(0, u64::from(n) * 4), (1..=n).map(|i| (1 << i) - 1));
        }
    }

    pub fn reply(&self, data: &[u8], root: Word) -> Result<desk::Drafts, String> {
        if self.peers {
            let header = data.get(STATUS as usize..REPLY as usize).ok_or("missing IncoAI exchange status")?;
            let fault = numbers(header).next().unwrap();
            if fault != 0 {
                return Err(format!("IncoAI exchange failed with code {fault}"));
            }
        }
        decode(data, root, self.steps as usize)
    }
}

fn decode(data: &[u8], root: Word, steps: usize) -> Result<desk::Drafts, String> {
    let at = OFFSET as usize;
    let bytes = data.get(at..at + 4 * (2 + 3 * steps)).ok_or("short IncoAI answer")?;
    let mut values = numbers(bytes);
    if values.next() != Some(steps as i32) || values.next() != Some(root.0 as i32) {
        return Err(format!("IncoAI proposal disagrees with the target root {root:?} or width {steps}"));
    }
    let mut drafts = desk::Drafts::default();
    for id in values.by_ref().take(steps) {
        if !(0..crate::WORDS as i32).contains(&id) {
            return Err(format!("invalid IncoAI word {id}"));
        }
        drafts.words.push(Word(id as u32));
    }
    if values.by_ref().take(steps).ne(0..steps as i32) {
        return Err("IncoAI proposal is not a chain".into());
    }
    for bits in values {
        let p = f32::from_bits(bits as u32);
        let chance = desk::Chance::of(p)
            .filter(|c| drafts.chances.last().is_none_or(|last| c <= last))
            .ok_or_else(|| format!("invalid or increasing IncoAI chain probability {p}"))?;
        drafts.chances.push(chance);
    }
    Ok(drafts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_chain_behind_the_target_draw_can_enter_the_next_round() {
        // First four IDs of the Transformers answer. The header
        // and parent convention come from the draft proposal contract.
        let mut reply = vec![0; OFFSET as usize];
        reply.extend([3_i32, 3833, 1957, 11, 1510, 0, 1, 2].into_iter().flat_map(i32::to_le_bytes));
        let probabilities = [1.0_f32, 0.5, 0.25];
        reply.extend(probabilities.into_iter().flat_map(f32::to_le_bytes));
        let root = Word(3833);
        let chain = decode(&reply, root, 3).unwrap();
        assert_eq!(chain.words, [Word(1957), Word(11), Word(1510)]);
        assert!(chain.parents.is_empty());
        assert_eq!(chain.chances, probabilities.map(|p| desk::Chance::of(p).unwrap()));
        for invalid in [f32::NAN, f32::INFINITY, -1., 0.75] {
            let mut damaged = reply.clone();
            let at = damaged.len() - 4;
            damaged[at..].copy_from_slice(&invalid.to_le_bytes());
            assert!(decode(&damaged, root, 3).is_err());
        }
        assert!(decode(&reply, Word(1957), 3).is_err());
        assert!(decode(&reply, root, 2).is_err());
        assert!(decode(&reply[..reply.len() - 1], root, 3).is_err());
        for (field, invalid) in [(2, -1), (3, draft::MASK), (7, 0)] {
            let mut damaged = reply.clone();
            let at = OFFSET as usize + 4 * field;
            damaged[at..at + 4].copy_from_slice(&invalid.to_le_bytes());
            assert!(decode(&damaged, root, 3).is_err());
        }
    }
}
