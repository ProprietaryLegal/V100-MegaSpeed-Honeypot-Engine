// SPDX-License-Identifier: Apache-2.0
//! Shared prompt reads. The four lanes send disjoint rows of a question. P reconstructs
//! the whole question, reduces its answer and returns each lane's rows.
use super::*;
use crate::family::{Memory, PASS, RING, Slot};
use desk::{Order, Overlap, OverlapTwo};
use model::{Lay, On};

struct Layout {
    last_layer: usize,
    sources: &'static [usize],
    rings_tag: i32,
    min_read: u32,
    min_tail: u32,
    pieces: u8,
    asks: fn(u8) -> bool,
    two: bool,
}

const THREE: Layout = Layout {
    last_layer: 13,
    sources: &[2, 8],
    rings_tag: 16,
    min_read: Overlap::MIN_READ.0,
    min_tail: Overlap::MIN_TAIL.0,
    pieces: Overlap::PIECES,
    asks: Overlap::asks,
    two: false,
};

const TWO: Layout = Layout {
    last_layer: 19,
    sources: &[2, 8, 14],
    rings_tag: 24,
    min_read: OverlapTwo::MIN_READ.0,
    min_tail: OverlapTwo::MIN_TAIL.0,
    pieces: OverlapTwo::PIECES,
    asks: OverlapTwo::asks,
    two: true,
};

impl Layout {
    fn of(stage: Stage) -> &'static Self {
        match stage {
            Stage::X | Stage::P => &THREE,
            Stage::First | Stage::Last => &TWO,
            _ => unreachable!("stage {stage:?} does not assist"),
        }
    }
}

fn is_helper(stage: Stage) -> bool {
    matches!(stage, Stage::P | Stage::Last)
}

const QUARTER: u64 = PASS / 4;
const LOW: u64 = QUARTER * 2560;
const WINDOW: u64 = QUARTER * 1024;
const SCALE: u64 = PASS * 16;
const UPDATE: u64 = PASS / 2 * 356;
const REPLY: u64 = QUARTER * 10240;
const BANK: u64 = REPLY + 256;
pub(crate) const HOST: u64 = BANK * 4 * 3 * 2;

pub(crate) struct Space {
    pub meta: [Spot; 3],
    saved: Spot,
    pub rows: [Live; 3],
    mix: [Spot; 3],
    checks: Spot,
}

impl Space {
    pub fn new(
        stage: Stage,
        cap: u32,
        read: Live,
        slots: &mut [Slot],
        lay: &mut Lay,
        kept: &mut Vec<Spot>,
    ) -> Self {
        // P serves only one reader at a time. This mirror never enters a
        // chat snapshot. Every opening imports the prefix from X again.
        if is_helper(stage) {
            let layout = Layout::of(stage);
            for i in 1..=layout.last_layer {
                let ring = lay.take(RING);
                kept.push(ring);
                for slot in &mut *slots {
                    assert!(slot.rings.insert(i, ring).is_none());
                }
            }
            for &i in layout.sources {
                let cache = lay.take(u64::from(cap.div_ceil(2)) * 356);
                kept.push(cache);
                for slot in &mut *slots {
                    assert!(slot.cache.insert(i, cache).is_none());
                }
            }
        }
        let mut reserve = |n| {
            let spot = lay.take(n);
            kept.push(spot);
            spot
        };
        let meta = std::array::from_fn(|_| reserve(32));
        let rows = std::array::from_fn(|bank| match stage {
            Stage::P | Stage::Last => Live {
                chosen: read.taps[bank].part(0, PASS * 2048),
                ..read
            },
            Stage::X | Stage::First if bank == 0 => read,
            Stage::X | Stage::First => Live {
                wide: reserve(PASS * 81920),
                pre: reserve(PASS * 16),
                kinds: reserve(read.kinds.bytes),
                ..read
            },
            _ => unreachable!(),
        });
        let mix = std::array::from_fn(|_| reserve(QUARTER * 80));
        Self {
            meta,
            rows,
            mix,
            saved: lay.take(32),
            checks: lay.take((REPLY.div_ceil(4096) + 256) * 4),
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Chunk {
    at: u32,
    slot: usize,
    bank: usize,
    /// Some of its rows are a picture's.
    seen: bool,
}
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Tick {
    /// The run begins with this chunk: board X sends board P what it knows of the rows before it.
    open: Option<Chunk>,
    pieces: Vec<(Chunk, u8)>,
}
impl Tick {
    /// Exercise every piece on each bank, including all the prefix strips.
    /// A real step repeats these operations on disjoint live streams. Then
    /// each piece in an order of its own: between two of them a writer may
    /// have used everything that is not kept. Board P has nothing to do in
    /// an order whose piece asks nothing, but for the opening of a run.
    pub fn check(cap: u32, stage: Stage, slot: usize, seen: bool) -> impl Iterator<Item = Self> {
        let layout = Layout::of(stage);
        (0..3)
            .filter(move |_| cap >= layout.min_read)
            .flat_map(move |bank| {
                let chunk = Chunk {
                    at: (cap - PASS as u32 - layout.min_tail) & !3,
                    slot,
                    bank,
                    seen,
                };
                let of = move |pieces: std::ops::Range<u8>| Self {
                    open: (pieces.start == 0).then_some(chunk),
                    pieces: pieces.filter(|&piece| !is_helper(stage) || (layout.asks)(piece)).map(|piece| (chunk, piece)).collect(),
                };
                std::iter::once(of(0..layout.pieces)).chain((0..layout.pieces).map(move |piece| of(piece..piece + 1)))
            })
    }

    /// What board X does in this order, or what board P answers in it.
    pub(crate) fn of(order: &Order, stage: Stage) -> Option<Self> {
        let layout = Layout::of(stage);
        let piece = |(p, piece): (&desk::Prompt, u8)| {
            let chunk = Chunk {
                at: p.from.0,
                slot: p.slot.0 as usize,
                bank: p.no.0 as usize % 3,
                seen: crate::sight::any(crate::share::chunk(p)),
            };
            (chunk, piece)
        };
        if layout.two {
            let step = OverlapTwo::of(order)?;
            let alone = step.0[1].is_none() && step.0[2].is_none();
            let open = step.turns().map(piece).next().filter(|&(_, piece)| alone && piece == 0).map(|(chunk, _)| chunk);
            let pieces = if is_helper(stage) { step.replies().map(piece).collect() } else { step.turns().map(piece).collect() };
            return Some(Self { open, pieces });
        }
        let step = Overlap::of(order)?;
        // The run begins with the first piece of a chunk that is alone. Before that board P knows nothing of the rows before it. It takes them in this order, also when
        // it has no question to answer in it yet: board X cannot put its first question where they lie, and the next order comes only when this one is under way.
        let alone = step.0[1].is_none() && step.0[2].is_none();
        let open = step.turns().map(piece).next().filter(|&(_, piece)| alone && piece == 0).map(|(chunk, _)| chunk);
        Some(Self { open, pieces: if is_helper(stage) { step.replies().map(piece).collect() } else { step.turns().map(piece).collect() } })
    }

    pub fn steps(&self, m: &Memory, out: &mut Vec<Step>) {
        if self.open.is_none() && self.pieces.is_empty() {
            return;
        }
        let space = m.assist.as_ref().unwrap();
        out.push(Step::Copy {
            from: m.meta,
            to: space.saved,
        });
        let mut each = |chunk: Chunk, piece: Option<u8>| {
            let run = Run {
                rows: PASS as i32,
                slot: chunk.slot,
                bank: 1 + chunk.bank,
                job: Job::Short,
                after: Overlap::MIN_TAIL.0 as i32,
                layers: 0..1,
                begin: false,
                finish: false,
                seen: chunk.seen,
                alone: false,
            };
            let pass = Pass {
                m,
                r: &run,
                v: &space.rows[chunk.bank],
            };
            out.push(Step::Copy {
                from: space.meta[chunk.bank],
                to: m.meta,
            });
            let layout = Layout::of(m.stage);
            match piece {
                None => pass.open_prefix(chunk, out),
                Some(piece) if !is_helper(m.stage) => {
                    if layout.two {
                        pass.piece_two(chunk, piece as usize, out);
                    } else {
                        pass.piece(chunk, piece as usize, out);
                    }
                }
                // The question of piece k is that of layer k.
                Some(piece) => {
                    assert!((layout.asks)(piece), "an answer for piece {piece}");
                    pass.answer(chunk, piece as usize, out);
                }
            }
        };
        if let Some(chunk) = self.open {
            each(chunk, None);
        }
        for &(chunk, piece) in &self.pieces {
            each(chunk, Some(piece));
        }
        out.push(Step::Copy {
            from: space.saved,
            to: m.meta,
        });
    }
}

#[derive(Clone, Copy)]
pub(super) enum Where {
    Here(Spot),
    Ask(Chunk, Spot),
    Answer(Chunk),
}

pub(super) fn source(i: usize) -> bool {
    matches!(i, 2 | 8 | 14)
}

fn copy(out: &mut Vec<Step>, to: Spot, from: Spot) {
    assert_eq!(to.bytes, from.bytes);
    out.push(Step::Copy { to, from });
}

impl Pass<'_> {
    fn shuttle(&self, chunk: Chunk, tag: i32, reply: bool, data: Spot, out: &mut Vec<Step>) {
        let m = self.m;
        let lane = m.rank.index() % 4;
        let offset = ((lane * 3 + chunk.bank) * 2 + usize::from(reply)) as u64 * BANK;
        let send = is_helper(m.stage) == reply;
        let peer = units::shuttle_peer(m.rank.count(), m.rank.index()).expect("shuttle partner") as i32;
        assert!(data.bytes <= REPLY);
        out.push(
            links::Shuttle {
                send,
                rank: m.rank.index() as i32,
                peer,
                tag,
                length: bytes(data),
                meta: m.meta,
                status: m.boxes[lane].part(0, 16),
                rail: Spot {
                    on: On::Host,
                    at: crate::family::SHUTTLES + offset,
                    bytes: data.bytes + 64,
                },
                checks: m.assist.as_ref().unwrap().checks,
                input: send.then_some(data),
                output: (!send).then_some(data),
            }
            .into(),
        );
    }

    fn open_prefix(&self, c: Chunk, out: &mut Vec<Step>) {
        let slot = &self.m.slots[c.slot];
        let layout = Layout::of(self.m.stage);
        let rings = Spot {
            bytes: layout.last_layer as u64 * RING,
            ..slot.rings[&1]
        };
        assert_eq!(rings.end(), slot.rings[&layout.last_layer].end());
        self.shuttle(c, layout.rings_tag, false, rings, out);
        for &i in layout.sources {
            let bytes = u64::from(c.at / 2) * 356;
            for start in (0..bytes).step_by(REPLY as usize) {
                let part = slot.cache[&i].part(start, (bytes - start).min(REPLY));
                self.shuttle(c, 32 * i as i32 + (start / REPLY) as i32, false, part, out);
            }
        }
    }

    /// Two-board pieces (`OverlapTwo::PIECES = 21`): layer 0 local on X, Engram 1 before L1,
    /// Engram 14 before L14, P answers L1..=19, piece 20 finishes L19 experts and folds L20's quarter on X.
    fn piece_two(&self, c: Chunk, piece: usize, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let mix = m.assist.as_ref().unwrap().mix[c.bank];
        let question = match piece {
            0 => {
                self.seed(out);
                self.pictures(out);
                return self.read_layers([false; 2], out);
            }
            1 => {
                self.read_engram(1, out);
                Mix::FirstQuestion(mix)
            }
            2..=20 => {
                let i = piece - 1;
                self.shuttle(c, i as i32, true, m.result.part(0, REPLY), out);
                let write = state::FlashReadWrite {
                    rows: QUARTER as i32,
                    mix,
                    result: m.result,
                    wide: v.wide.from(rank as u64 * QUARTER * 81920),
                };
                let hidden = self.read_mix(i, Mix::Experts(Some(write)), out);
                self.read_bank(i, hidden, out);
                let write = self.read_sum(m.hidden, m.mix, out).expect("full 4092-row pass");
                if piece == 14 {
                    out.push(write.into());
                    self.read_engram(14, out);
                    Mix::FirstQuestion(mix)
                } else if piece == 20 {
                    out.push(write.into());
                    // Fold layer 20's owned quarter on X (~0.3 ms) and shuttle 10.48 MB instead of 83.82 MB `links_stage`.
                    let hidden = self.read_mix(20, Mix::Layer20Quarter, out);
                    self.shuttle(c, 20, false, hidden.part(rank as u64 * REPLY, REPLY), out);
                    return;
                } else {
                    Mix::NextQuestion(write, mix)
                }
            }
            _ => unreachable!("invalid two-board piece {piece}"),
        };
        let hidden = self.read_mix(piece, question, out);
        self.attention_at(piece, r.rows, Where::Ask(c, hidden), out);
    }

    // `Overlap::PIECES` says what each one is. The first computes layer zero
    // locally. Those from 2 on take the previous answer before reusing that
    // bank for another question. Between two pieces only the streams of the
    // chunk and its mixing coefficients live on.
    fn piece(&self, c: Chunk, piece: usize, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let mix = m.assist.as_ref().unwrap().mix[c.bank];
        let question = match piece {
            0 => {
                self.seed(out);
                self.pictures(out);
                return self.read_layers([false; 2], out);
            }
            1 => {
                self.read_engram(1, out);
                Mix::FirstQuestion(mix)
            }
            2..=14 => {
                let i = piece - 1;
                self.shuttle(c, i as i32, true, m.result.part(0, REPLY), out);
                let write = state::FlashReadWrite {
                    rows: QUARTER as i32,
                    mix,
                    result: m.result,
                    wide: v.wide.from(rank as u64 * QUARTER * 81920),
                };
                let hidden = self.read_mix(i, Mix::Experts(Some(write)), out);
                self.read_bank(i, hidden, out);
                let write = self.read_sum(m.hidden, m.mix, out).expect("full 4092-row pass");
                if piece == 14 {
                    return out.push(write.into());
                }
                Mix::NextQuestion(write, mix)
            }
            _ => {
                self.read_engram(14, out);
                let [box0, box1, box2, box3] = m.boxes;
                out.push(
                    links::Stage {
                        rank: rank as i32,
                        stride: STRIDE as i32,
                        box0,
                        box1,
                        box2,
                        box3,
                        rows: r.rows,
                        send: 1,
                        groups: m.cap as i32,
                        peer: (rank + 4) as i32,
                        turn: false,
                        checks: m.temp,
                        meta: m.meta,
                        rail: Memory::rail(m.rank, 0, r.bank),
                        wide: Some(v.wide),
                        pre: Some(v.pre),
                        mirror: None,
                        blocks: None,
                        chosen: None,
                    }
                    .into(),
                );
                return;
            }
        };
        let hidden = self.read_mix(piece, question, out);
        self.attention_at(piece, r.rows, Where::Ask(c, hidden), out);
    }

    /// Two-board assist: receive layer 20's folded 1,023-row quarter hidden (10.48 MB) via
    /// `links_shuttle` tag 20, gather all four quarters over NVLink, and run layer 20 attention.
    pub(crate) fn receive_layer20(&self, out: &mut Vec<Step>) {
        let Self { m, r, .. } = *self;
        assert!(r.begin && r.finish && r.job == Job::Short && r.layers == (20..21) && r.rows == PASS as i32);
        let c = Chunk { at: 0, slot: r.slot, bank: r.bank - 1, seen: r.seen };
        let part = m.result.part(0, REPLY);
        self.shuttle(c, 20, false, part, out);
        let rank = (m.rank.index() % 4) as u64;
        let (mut fence, spread) = self.read_board(20);
        out.push(fence());
        out.push(spread(part, 256 + rank * REPLY));
        out.push(fence());
        let local = m.boxes[rank as usize];
        copy(out, m.hidden, local.part(256, 4 * REPLY));
        out.push(fence());
        self.attention_at(20, 0, Where::Here(m.hidden), out);
    }

    fn answer(&self, c: Chunk, i: usize, out: &mut Vec<Step>) {
        let m = self.m;
        self.attention_at(i, self.r.rows, Where::Answer(c), out);
        let sum = self.posted(m.result, self.r.rows);
        let reply = sum.hidden;
        out.push(sum.into());
        self.shuttle(c, i as i32, true, reply, out);
    }

    // QKV_ROWS. Project only this rank's quarter and normalize straight
    // into the outgoing buffer. Neither compressed keys nor the projector
    // of the eight index scales depends on those two outputs.
    pub(super) fn projection(&self) -> (i32, i32, Spot, Spot) {
        let lane = self.m.rank.index() % 4;
        let q = self.m.q;
        ((lane as u64 * QUARTER) as i32, QUARTER as i32, q.part(0, LOW), q.part(LOW, WINDOW))
    }

    // The final 256 positions all belong to rank three. X still needs
    // these rings for a writer interruption and for the ordinary tail.
    pub(super) fn retain_window(&self, i: usize, positions: Spot, ring: Spot, out: &mut Vec<Step>) {
        let (mut fence, spread) = self.read_board(i);
        let lane = self.m.rank.index() % 4;
        if lane == 3 {
            let (_, rows, _, window) = self.projection();
            out.push(attention::LatentPublish { rows, positions, window, ring }.into());
            out.push(spread(ring, RETAINED));
        }
        out.push(fence());
        if lane != 3 {
            copy(out, ring, self.m.boxes[lane].part(RETAINED, RING));
        }
        out.push(fence());
    }

    // The quarter of Q and the window are replicated by a local exchange
    // on P. The two source layers also carry all eight per-lane scales and
    // the newly committed 2046 rows of the interleaved hot and index cache.
    pub(super) fn question(&self, c: Chunk, i: usize, hidden: Spot, out: &mut Vec<Step>) {
        let m = self.m;
        let source = source(i);
        let size = LOW + WINDOW + if source { SCALE + UPDATE } else { 0 };
        let data = m.q.part(0, size);
        let rank = (m.rank.index() % 4) as u64;
        let low = data.part(0, LOW);
        let window = data.part(LOW, WINDOW);
        if is_helper(m.stage) {
            self.shuttle(c, i as i32, false, data, out);
            let (mut fence, spread) = self.read_board(i);
            out.push(fence());
            out.push(spread(low, 256 + rank * LOW));
            out.push(spread(window, 256 + 4 * LOW + rank * WINDOW));
            out.push(fence());
            let local = m.boxes[rank as usize];
            copy(out, m.low, local.part(256, 4 * LOW));
            copy(out, m.window, local.part(256 + 4 * LOW, 4 * WINDOW));
            out.push(fence());
        }
        if source {
            let weights = data.part(LOW + WINDOW, SCALE);
            let update = data.part(LOW + WINDOW + SCALE, UPDATE);
            let rows = m.slots[c.slot].cache[&i].part(u64::from(c.at / 2) * 356, UPDATE);
            if is_helper(m.stage) {
                copy(out, hidden.part(0, SCALE), weights);
                copy(out, rows, update);
            } else {
                out.push(
                    attention::LatentPromptWeights {
                        rows: PASS as i32,
                        hidden,
                        project: m.span(&format!("{i}.six.index")).from(1024 * 1280 * 2),
                        weights,
                    }
                    .into(),
                );
                copy(out, update, rows);
            }
        }
        if !is_helper(m.stage) {
            self.shuttle(c, i as i32, false, data, out);
        }
    }
}

#[test]
fn final_passes_keep_their_own_slots_on_all_twelve_ranks() {
    use desk::{Ask, ChatNo, Command, Desk, Draw, Pos, Question, Rows, Time, Word};
    use model::{Family, Part, Wishes};

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
    let wishes = Wishes {
        longest: Some(Pos(270336)),
        chats: Some(8),
        ..Wishes::default()
    };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    let mut desk = Desk::new(fit.batching, fit.settings);
    for _ in 0..3 {
        let prompt = [Word(2581), Word(270), Word(9637)].into_iter().cycle().take(32768).collect();
        let question = Question { prompt, most: Rows(1024), ends: [].into(), draw: Draw::Greedy, more: None };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    }
    let mut opens = Vec::new();
    let last = loop {
        let Some(Command::Pass(o)) = desk.next_pipeline(Time(0)) else { panic!("missing first answer") };
        if let Some(age) = Overlap::of(&o) && age.opens() {
            let p = &age.0[0].as_ref().unwrap().chunk;
            opens.push((p.slot.0, p.from.0));
        }
        if !o.answers().is_empty() { break o; }
        desk.done(o.piece(), vec![]);
    };
    // Each finds the boards free, so its run begins with its first chunk.
    assert_eq!(opens, [(0, 0), (1, 0), (2, 0)]);
    assert_eq!(last.answers(), [ChatNo(1)]);
    // Each read has 7 full passes then 1564, 1216 and 896 before
    // the final 448. The last three global chunk numbers are 31..33.
    // P samples the first chat while Y and X finish the other two.
    for (i, part) in fit.parts.iter().enumerate() {
        let board = i / 4;
        let slot = 2 - board;
        let shape = part.shape(&last);
        assert_eq!(shape.run, Some(Run {
            slot,
            rows: 448,
            after: 0,
            layers: [0..14, 14..28, 28..40][board].clone(),
            begin: true,
            finish: true,
            job: Job::Last { save: true },
            bank: 1 + (31 + slot) % 3,
            seen: false,
            alone: false,
        }));
        assert_eq!(shape.receipt, Some(crate::family::Mailbox::Pass(last.piece().0 as usize % 2)));
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let mut stages = 0;
        for step in &steps {
            if let Step::Run(doors::Launch::LinksStage(d)) = step {
                stages += 1;
                assert_eq!(d.rows, 448);
                if let Some(keys) = d.mirror {
                    assert_eq!(keys, part.m.slots[slot].cache[&20]);
                }
            }
        }
        assert_eq!(stages, [1, 2, 1][board]);
    }
}
