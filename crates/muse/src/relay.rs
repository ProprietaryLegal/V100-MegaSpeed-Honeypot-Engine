// SPDX-License-Identifier: Apache-2.0
//! A lender has one private line. Its keys are consecutive, its window
//! wraps, and neither its ordinary slots nor its drafter see the guest.
use super::{Note, Share, read};
use crate::{Look, Muse, Reach, Shape, Sizes, memory, mesh::Mesh, sizes::WINDOW};
use desk::{Prompt, Work, relay::{PREFIX, Port, prefix}};
use doors::{On, Spot};
use layers::{Held, Pool, Tables, dice::Route};
use model::{Fit, Lay, Letter, Step, Wishes};
use units::{PAGE, Pos, Rows};

// RowTile in links/rows.cuh. Own and Tap assign the same tile to the
// same rank. Only the normalized input has to be spread to other ranks.
const TILE: u64 = 128;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Slice {
    cut: usize,
    side: Side,
    opening: Option<(Side, i32)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Side {
    Home { common: Vec<Run>, window: Vec<Run> },
    Guest { from: Pos },
}

/// Adjacent physical rows on one plane can travel together, even across
/// pages. A discontinuity starts a new copy, never a larger covering copy.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Run {
    first: u32,
    rows: u32,
}

fn runs(places: impl Iterator<Item = u32>) -> Vec<Run> {
    let mut out: Vec<Run> = vec![];
    for place in places {
        if let Some(run) = out.last_mut() && run.first + run.rows == place {
            run.rows += 1;
        } else {
            out.push(Run { first: place, rows: 1 });
        }
    }
    out
}

pub(crate) struct Space {
    cut: usize,
    common: Pool,
    window: Pool,
    all: Tables,
    recent: Tables,
    rail: Spot,
    pad: Option<Spot>,
    buffers: Spot,
}

impl Space {
    fn new(lay: &mut Lay, sizes: &Sizes, longest: Pos, pass: u32, cut: usize, cards: usize, drafting: bool) -> Self {
        let count = |reach| sizes.layers[cut..].iter().filter(|&&r| r == reach).count();
        let common = Pool::new(lay, count(Reach::All), sizes.kv_heads, longest.0.div_ceil(PAGE));
        let window = Pool::new(lay, count(Reach::Window), sizes.kv_heads, (WINDOW + pass).div_ceil(PAGE) + 1);
        let all = Tables::new(lay, longest, 1);
        let recent = Tables::new(lay, longest, 1);
        // Residual and normalized rows, at most five taps, a last
        // normalized row and the new keys and values of the suffix.
        let width = u64::from(pass.min(4096));
        let owned = width.div_ceil(TILE * cards as u64) * TILE;
        let taps = if drafting { crate::assistant::TAPS.iter().filter(|&&k| k >= cut).count() as u64 } else { 0 };
        // Include the sender's 16-byte exchange report under the CRC.
        let bytes = 16 + ((2 + taps) * owned + 1) * 2 * sizes.width as u64
            + (width + u64::from(PREFIX.0)) * 4 * sizes.kv() as u64 * (sizes.layers.len() - cut) as u64;
        let pad = (cards > 1).then(|| lay.take(TILE * 2 * sizes.width as u64));
        // Two independent directions. Each has a flat row array, a
        // packet with one 64-byte header per shuttle frame, and room
        // for the 32-byte metadata, status and per-tile checksums.
        let span = bytes.next_multiple_of(4096);
        let packet = (span + span.div_ceil(10_475_520) * 64).next_multiple_of(4096);
        let buffers = lay.take(2 * (span + packet + 16384));
        Self { cut, common, window, all, recent, rail: Spot { on: On::Host, at: 0, bytes }, pad, buffers }
    }

    pub(crate) fn pool(&self, reach: Reach) -> (&Pool, &Tables) {
        match reach {
            Reach::All => (&self.common, &self.all),
            Reach::Window => (&self.window, &self.recent),
        }
    }

    fn keep(&self, plan: &mut model::Plan) {
        plan.kept.push(self.rail);
        plan.kept.extend(self.pad);
        for (pool, tables) in [(&self.common, &self.all), (&self.window, &self.recent)] {
            plan.kept.extend(pool.keys.iter().chain(&pool.values).copied());
            let pages = (0..tables.entries() as u32).flat_map(|p| (p % pool.pages).to_le_bytes());
            plan.fixed.push((tables.all, pages.collect()));
        }
        plan.kept.push(self.buffers);
    }
}

impl Muse {
    /// The ordinary fit never reserves another team's keys or hand-offs.
    pub fn lending(&self, room: u64, wishes: &Wishes) -> Result<Fit<crate::Share>, String> {
        let layers = self.sizes.layers.len();
        let cut = match layers {
            12 => 6,
            52 => 27,
            _ => return Err(format!("no lending split for {layers} Muse layers")),
        };
        let pass = wishes.pass.map_or(memory::usual_pass(self.others.len() + 1), |r| r.0);
        if !(81..=memory::PASS).contains(&pass) { return Err(format!("relay pass of {pass} rows")) }
        let longest = wishes.longest.unwrap_or(self.sizes.longest);
        if longest > self.sizes.longest || longest.0 == 0 { return Err("invalid relay context".into()) }
        let mut extra = Lay::default();
        let cards = self.others.len() + 1;
        let drafting = self.drafting(wishes);
        Space::new(&mut extra, &self.sizes, longest, pass, cut, cards, drafting);
        let left = room.checked_sub(extra.used() + model::ALIGNED).ok_or("no room for the lender's pages")?;
        let mut fit = self.local_fit(left, wishes)?;
        let port = Port::new(cut as u8, layers as u8, Rows(if layers == 12 { 81 } else { 4096 }));
        let read = fit.batching.read.last_mut().expect("a read pass");
        *read = port.with(read.clone());
        for part in &mut fit.parts {
            let plan = &mut part.inner.memory.plan;
            let mut lay = Lay::default();
            lay.take(plan.here);
            let space = Space::new(&mut lay, &self.sizes, fit.settings.longest, pass, cut, cards, drafting);
            space.keep(plan);
            plan.here = lay.used();
            part.inner.loan = Some(space);
        }
        Ok(fit)
    }
}

impl Share {
    pub(super) fn lending(&mut self, work: &Work, letter: &mut Letter) -> Shape {
        let p = &work.chunk;
        let space = self.loan.as_ref().expect("a loan must be planned");
        let cut = space.cut;
        let layers = self.sizes.layers.len();
        assert_eq!(work.of as usize, layers);
        assert!((81..=self.memory.pass.min(4096)).contains(&p.rows.0));
        let seed = prefix(p).0;
        let (base, side, opening) = if work.first == 0 {
            assert_eq!(work.end as usize, cut);
            let base = self.write(&[read(p)], letter);
            let chat = self.chats[usize::from(p.slot.0)].as_ref().unwrap();
            let home = |from, rows| {
                let landing = |held: &Held| runs((from..from + rows).map(|n| held.place(Pos(n)) as u32));
                Side::Home { common: landing(&chat.common), window: landing(&chat.window) }
            };
            (base, home(p.from.0, p.rows.0), (seed > 0).then(|| home(0, seed)))
        } else {
            assert_eq!((work.first as usize, work.end as usize), (cut, layers));
            (self.guest(p, space, letter), Side::Guest { from: p.from }, (seed > 0).then_some(Side::Guest { from: Pos::ZERO }))
        };
        let opening = opening.map(|side| (side, seed as i32));
        Shape::Relay { base: Box::new(base), slice: Box::new(Slice { cut, side, opening }) }
    }

    fn guest(&self, p: &Prompt, space: &Space, letter: &mut Letter) -> Shape {
        let end = p.from.plus(p.rows);
        assert!(end.0 <= space.common.slots() as u32);
        let places = p.from.0..end.0;
        let note = Note {
            common: places.clone().map(|n| n as i32).collect(),
            window: places.clone().map(|n| n as i32 % space.window.slots()).collect(),
            places: places.map(Pos).collect(),
            length: vec![end.0 as i32],
            ..Note::default()
        };
        note.send(&self.memory.sheet, &self.angles, false, letter);
        let rows = p.rows.0 as i32;
        let gone = (p.words.len() as u32).saturating_sub(WINDOW).saturating_sub(p.from.0).min(p.rows.0);
        Shape::Pass {
            chats: vec![Look { line: 0, rows, length: end.0 as i32, gone: gone as i32 }],
            asks: if p.last.is_some() { vec![rows - 1] } else { vec![] },
            route: Route::Greedy, drafts: crate::Proposal::None,
        }
    }
}

/// Both ranks describe exactly the same byte stream. Only the physical
/// location of each run on the card differs.
pub(crate) struct Transfer<'a> {
    slice: &'a Slice,
    space: &'a Space,
    at: u64,
    rows: i32,
    stride: u64,
    mesh: Option<&'a Mesh>,
}

impl<'a> Transfer<'a> {
    pub fn new(slice: &'a Slice, space: &'a Space, rows: i32, width: i32, mesh: Option<&'a Mesh>) -> Self {
        Self { slice, space, at: 0, rows, stride: 2 * width as u64, mesh }
    }

    pub fn guest(&self) -> bool { matches!(self.slice.side, Side::Guest { .. }) }

    pub fn layers(&self, total: usize) -> std::ops::Range<usize> {
        if self.guest() { self.slice.cut..total } else { 0..self.slice.cut }
    }

    pub fn source(&self) -> Option<&Space> { self.guest().then_some(self.space) }

    fn move_rows(&mut self, out: &mut Vec<Step>, local: Spot, send: bool) {
        let host = self.space.rail.part(self.at, local.bytes);
        self.at += local.bytes;
        out.push(if send { Step::Copy { to: host, from: local } } else { Step::Copy { to: local, from: host } });
    }

    fn owned(&mut self, out: &mut Vec<Step>, local: Spot, send: bool) {
        let rows = self.rows as u64;
        let Some(mesh) = self.mesh else {
            self.move_rows(out, local.part(0, rows * self.stride), send);
            return;
        };
        let rank = mesh.rank();
        for at in (rank.index() as u64 * TILE..rows).step_by(rank.count() * TILE as usize) {
            let n = (rows - at).min(TILE);
            self.move_rows(out, local.part(at * self.stride, n * self.stride), send);
        }
    }

    pub fn across(&mut self, out: &mut Vec<Step>, m: &memory::Memory, sizes: &Sizes) {
        // Spread and Own take complete inout matrices. Fill the holes
        // from one permanent zero tile on the card. Spread replaces
        // these zeros with the other ranks' normalized rows.
        if self.guest() && let (Some(mesh), Some(pad)) = (self.mesh, self.space.pad) {
            let rank = mesh.rank();
            for (i, at) in (0..self.rows as u64).step_by(TILE as usize).enumerate() {
                if i % rank.count() == rank.index() { continue }
                let bytes = (self.rows as u64 - at).min(TILE) * self.stride;
                for spot in [m.work.past, m.work.hidden] {
                    out.push(Step::Copy { to: spot.part(at * self.stride, bytes), from: pad.part(0, bytes) });
                }
            }
        }
        for spot in [m.work.past, m.work.hidden] {
            self.owned(out, spot, !self.guest());
        }
        // The letter has already copied the tail of a fork into the
        // new page. Only the opening needs to travel, exactly once.
        if let Some((side, rows)) = &self.slice.opening {
            self.kv(out, m, sizes, side, *rows, !self.guest());
        }
        if self.guest() && let Some(mesh) = self.mesh {
            out.push(mesh.spread(m.work.hidden, 0, self.rows));
        }
    }

    // The lending card never launches a drafter. It sends the residual at
    // a tap; home runs the usual rank-local tap on precisely those rows.
    pub fn tap(&mut self, out: &mut Vec<Step>, past: Spot) {
        self.owned(out, past, self.guest());
    }

    fn kv(&mut self, out: &mut Vec<Step>, m: &memory::Memory, sizes: &Sizes, side: &Side, rows: i32, send: bool) {
        for reach in [Reach::All, Reach::Window] {
            let private = self.space.pool(reach).0;
            let home = match reach { Reach::All => &m.common, Reach::Window => &m.window };
            let (pool, landing) = match side {
                Side::Guest { from } => (private, runs((from.0..from.0 + rows as u32).map(|n| n % private.slots() as u32))),
                Side::Home { common, window } => (home, if reach == Reach::All { common } else { window }.clone()),
            };
            let skip = pool.keys.len() - private.keys.len();
            let bytes = 2 * sizes.kv() as u64;
            for &plane in pool.keys[skip..].iter().chain(&pool.values[skip..]) {
                for run in &landing {
                    self.move_rows(out, plane.part(u64::from(run.first) * bytes, u64::from(run.rows) * bytes), send);
                }
            }
        }
    }

    pub fn back(&mut self, out: &mut Vec<Step>, m: &memory::Memory, sizes: &Sizes, rows: i32, pick: Option<i32>) {
        self.kv(out, m, sizes, &self.slice.side, rows, self.guest());
        if let Some(row) = pick {
            let bytes = 2 * sizes.width as u64;
            self.move_rows(out, m.work.hidden.part(row as u64 * bytes, bytes), self.guest());
        }
    }
}
