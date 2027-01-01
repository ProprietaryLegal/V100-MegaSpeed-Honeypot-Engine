// SPDX-License-Identifier: Apache-2.0
//! A pinned image of each layer's key and value planes, with its own
//! page numbers. Copy the smallest complete storage units covering the committed prefix.
use super::*;
use desk::{PageCopy, Pool, StorePlan, Transfer};
use doors::On;
use units::PAGE;
use units::Rows;

/// Broadcast the same order and watch to every rank. Each rank reports
/// its own transfer receipt, even when only one reports drawn words.
#[derive(Clone)]
pub enum PageErrand {
    Pass(Arc<Order>, watch::Round),
    Probe(watch::Round),
    Save(Arc<Transfer>, watch::Round),
    Load(Arc<Transfer>, watch::Round),
}

impl PageErrand {
    pub fn new(command: desk::Command, watch: watch::Round) -> Self {
        match command {
            desk::Command::Pass(p) => Self::Pass(Arc::new(p), watch),
            desk::Command::SavePages(t) => Self::Save(Arc::new(t), watch),
            desk::Command::LoadPages(t) => Self::Load(Arc::new(t), watch),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Save,
    Load,
}

#[derive(Default, Clone)]
struct Block {
    valid: Option<(PieceNo, Rows)>,
    busy: bool,
}

struct Reservations {
    host: [Vec<Block>; 2],
    card: [Vec<bool>; 2],
}

impl Reservations {
    fn new(layout: &PageLayout) -> Self {
        Self {
            host: [layout.plan.common, layout.plan.window].map(|p| vec![Block::default(); p.pages as usize]),
            card: layout.pages.map(|n| vec![false; n as usize]),
        }
    }

    /// Refusal is terminal. Check even the last page before issuing
    /// the first copy. The flags also reject duplicates within a group.
    fn begin(&mut self, t: &Transfer, direction: Direction) -> Done {
        for p in &t.pages {
            let k = pool(p);
            let Some(host) = self.host[k].get_mut(p.host.0 as usize) else { return Err(Fault::refused("unknown pinned page")) };
            let Some(card) = self.card[k].get_mut(p.card.0 as usize) else { return Err(Fault::refused("unknown device page")) };
            let current = match direction {
                Direction::Save => p.generation == t.piece && host.valid.is_none_or(|(g, _)| g < p.generation),
                Direction::Load => p.generation < t.piece && host.valid == Some((p.generation, p.rows)),
            };
            if host.busy || *card || !current {
                return Err(Fault::refused(format!("busy or stale transfer {p:?}")));
            }
            host.busy = true;
            *card = true;
        }
        Ok(())
    }

    fn end(&mut self, t: &Transfer, direction: Direction) {
        for p in &t.pages {
            let k = pool(p);
            let host = &mut self.host[k][p.host.0 as usize];
            if direction == Direction::Save {
                host.valid = Some((p.generation, p.rows));
            }
            host.busy = false;
            self.card[k][p.card.0 as usize] = false;
        }
    }
}

struct Pending {
    order: Arc<Transfer>,
    runs: VecDeque<Run>,
    tick: Option<u64>,
    watch: watch::Round,
}

struct Run {
    pool: usize,
    card: usize,
    host: usize,
    count: usize,
    plane: usize,
}

impl Run {
    fn next(&mut self, layout: &PageLayout) -> Option<(Spot, usize)> {
        let p = layout.planes[self.pool].get(self.plane)?;
        self.plane += 1;
        let page = PAGE as usize * p.row;
        Some((p.device.part((self.card * page) as u64, p.bytes(self.count) as u64), p.host + self.host * page))
    }
}

struct Lane<'id> {
    queue: Queue<'id>,
    direction: Direction,
    pending: Option<Pending>,
}

/// A pass or probe under way, and the copies that ran beside it for some time: 1 for a save, 2 for a load.
struct Beside {
    what: What,
    since: Instant,
    copies: usize,
}

enum What {
    /// One row of one chat: these are timed, for they are all alike.
    Row,
    Write { wide: bool },
    Read,
    /// Probes, guesses and picture work keep their place but read and write no text.
    Other,
}

impl From<&Order> for What {
    fn from(order: &Order) -> Self {
        match order {
            Order::Write { rounds, .. } if rounds.len() == 1 && rounds[0].rows == Rows(1) => Self::Row,
            Order::Write { rounds, .. } => Self::Write { wide: rounds.iter().any(|r| r.rows.0 > 8) },
            Order::Read { .. } | Order::Part { .. } => Self::Read,
            Order::Guess { .. } | Order::See { .. } => Self::Other,
        }
    }
}

/// What the program says of its copies when it ends.
#[derive(Default)]
struct Told {
    /// Saves and loads.
    copies: [u64; 2],
    /// Rounds beside a save and beside a load, and passes that read.
    writes: [u64; 2],
    reads: [u64; 2],
    wide: u64,
    /// By the copies beside them.
    rows: [(u64, Duration); 4],
}

impl Told {
    fn count(&mut self, one: &Beside) {
        let beside = [one.copies & 1, one.copies >> 1].map(|n| n as u64);
        let add = |to: &mut [u64; 2]| to.iter_mut().zip(beside).for_each(|(n, more)| *n += more);
        match one.what {
            What::Other => (),
            What::Read => add(&mut self.reads),
            What::Write { wide } => {
                self.wide += u64::from(wide);
                add(&mut self.writes);
            }
            What::Row => {
                add(&mut self.writes);
                let (n, time) = &mut self.rows[one.copies];
                *n += 1;
                *time += one.since.elapsed();
            }
        }
    }

    fn say(&self, me: CardNo) {
        let Self { copies: [saves, loads], writes, reads, wide, rows } = self;
        eprintln!("rank {}: {saves} saves, {loads} loads, {} writes during saves, {} during loads, {} reads during saves, {} during loads, {wide} wide writes", me.0, writes[0], writes[1], reads[0], reads[1]);
        for (label, (n, total)) in ["alone", "saving", "loading", "both"].into_iter().zip(rows) {
            if *n != 0 {
                eprintln!("rank {}: {n} one-row writes {label}, mean {} us", me.0, total.as_micros() / u128::from(*n));
            }
        }
    }
}

pub struct StoredRunner<'c, 'id, P: Part> {
    runner: Runner<'c, 'id, P>,
    layout: PageLayout,
    pinned: HostBlock<'id>,
    archive: Option<Arc<Archive>>,
    held: Reservations,
    lanes: [Lane<'id>; 2],
}

impl<'c, 'id, P: Part> Runner<'c, 'id, P> {
    /// With the store of `Bare::with_store`. Call before announcing readiness. No driver allocation on the
    /// serving path. Both queues and their completion words live here.
    pub fn stored(mut self) -> Done<StoredRunner<'c, 'id, P>> {
        let (layout, pinned) = self.store.take().ok_or_else(|| Fault::refused("no store was asked for"))?;
        if self.me.0 >= layout.plan.cards || layout.bytes.checked_next_multiple_of(4096).is_none() {
            return Err(Fault::refused("invalid pinned store size or rank"));
        }
        for plane in layout.planes.iter().flatten() {
            self.ground.place(plane.device)?;
        }
        let held = Reservations::new(&layout);
        let lane = |direction| -> Done<_> { Ok(Lane { queue: self.card.queue(0, 0)?, direction, pending: None }) };
        let lanes = [lane(Direction::Save)?, lane(Direction::Load)?];
        Ok(StoredRunner { archive: None, runner: self, layout, pinned, held, lanes })
    }
}

impl<P: Part> StoredRunner<'_, '_, P> {
    fn start(&mut self, errand: PageErrand) -> Done {
        let (lane, order, watch) = match errand {
            PageErrand::Pass(p, w) => return self.runner.start(Errand::Order(p, w)),
            PageErrand::Probe(w) => return self.runner.start(Errand::Probe(w)),
            PageErrand::Save(t, w) => (&mut self.lanes[0], t, w),
            PageErrand::Load(t, w) => (&mut self.lanes[1], t, w),
        };
        if lane.pending.is_some() {
            return Err(Fault::refused("second transfer in one direction"));
        }
        self.held.begin(&order, lane.direction)?;
        let runs = self.layout.runs(&order)?;
        lane.pending = Some(Pending { order, runs, tick: None, watch });
        Ok(())
    }

    /// A pass and opposite transfers may finish in any order. Continue
    /// draining all three queues after the sender leaves.
    pub fn work(
        mut self,
        errands: &Receiver<PageErrand>,
        mut tell: impl FnMut(Receipt),
        mut copied: impl FnMut(PieceNo, CardNo),
    ) -> Done {
        let mut last = Instant::now();
        self.runner.beat.again();
        let mut told = Told::default();
        // One for each pass and probe under way.
        let mut started: VecDeque<Beside> = VecDeque::with_capacity(AHEAD);
        loop {
            let me = self.runner.me;
            for (i, lane) in self.lanes.iter_mut().enumerate() {
                let Some(p) = &mut lane.pending else { continue };
                if p.tick.is_some_and(|t| lane.queue.passed() < t) { continue; }
                if p.runs.is_empty() {
                    let p = lane.pending.take().unwrap();
                    told.copies[i] += 1;
                    self.held.end(&p.order, lane.direction);
                    p.watch.done(me, p.watch.number())?;
                    copied(p.order.piece, me);
                    last = Instant::now();
                    continue;
                }
                // Bound driver work between checks of the compute queue.
                // Never fill a driver's command buffer with an entire chat.
                let mut issued = 0;
                while issued < 16 && let Some(run) = p.runs.front_mut() {
                    let Some((spot, offset)) = run.next(&self.layout) else {
                        p.runs.pop_front();
                        continue;
                    };
                    let here = self.runner.ground.place(spot)?;
                    let host = self.pinned.place().part(offset as u64, spot.bytes).expect("checked pinned plane");
                    match lane.direction {
                        Direction::Save => lane.queue.copy(host, here)?,
                        Direction::Load => lane.queue.copy(here, host)?,
                    }
                    issued += 1;
                }
                p.tick = Some(lane.queue.tick()?);
            }
            if let Some(receipt) = self.runner.look(&mut tell)? {
                told.count(&started.pop_front().expect("one for each pass or probe"));
                if let Some(receipt) = receipt {
                    tell(receipt);
                }
                last = Instant::now();
            }
            let copies = self.lanes.iter().any(|l| l.pending.is_some());
            match self.runner.next(errands, last, if copies { Rest::Never } else { Rest::Long }) {
                Ok(errand) => {
                    let copies = |lanes: &[Lane; 2]| usize::from(lanes[0].pending.is_some()) + 2 * usize::from(lanes[1].pending.is_some());
                    match &errand {
                        PageErrand::Pass(order, _) => started.push_back(Beside { what: order.as_ref().into(), since: Instant::now(), copies: copies(&self.lanes) }),
                        PageErrand::Probe(_) => started.push_back(Beside { what: What::Other, since: Instant::now(), copies: 0 }),
                        PageErrand::Save(..) => started.iter_mut().for_each(|one| one.copies |= 1),
                        PageErrand::Load(..) => started.iter_mut().for_each(|one| one.copies |= 2),
                    }
                    self.start(errand)?;
                    last = Instant::now();
                }
                Err(TryRecvError::Disconnected) if !copies && self.runner.line.is_empty() => {
                    told.say(me);
                    return self.end();
                }
                Err(_) => (),
            }
            self.runner.card.go_on()?;
            std::hint::spin_loop();
        }
    }
}

pub use model::PagePool;

#[path = "archive.rs"]
mod archive;
pub use archive::Archive;

struct Plane {
    device: Spot,
    host: usize,
    row: usize,
    unit: model::PageUnit,
}

impl Plane {
    fn bytes(&self, rows: usize) -> usize { self.unit.covering(rows) * self.row }
}

pub struct PageLayout {
    plan: StorePlan,
    pages: [u32; 2],
    planes: [Vec<Plane>; 2],
    bytes: usize,
}

fn pool(p: &PageCopy) -> usize {
    usize::from(p.pool == Pool::Window)
}

impl PageLayout {
    /// Include every array the model restores, including any draft layers
    /// with this addressing. One independent allocation per rank.
    pub fn new(plan: StorePlan, common: PagePool, window: PagePool) -> Done<Self> {
        let mut layout = Self { plan, pages: [common.pages, window.pages], planes: Default::default(), bytes: 0 };
        let mut taken = vec![];
        for (k, input) in [common, window].into_iter().enumerate() {
            let n = [plan.common, plan.window][k].pages;
            if (n == 0) != input.planes.is_empty() || (n == 0) != (input.pages == 0) {
                return Err(Fault::refused("page pools disagree"));
            }
            let rows = u64::from(input.pages) * u64::from(PAGE);
            for device in input.planes {
                if device.on != On::Here
                    || device.bytes == 0
                    || !device.bytes.is_multiple_of(rows)
                    || device.at.checked_add(device.bytes).is_none()
                    || taken.iter().any(|&other| device.meets(other))
                {
                    return Err(Fault::refused(format!("invalid or overlapping page plane {device:?}")));
                }
                taken.push(device);
                let row = usize::try_from(device.bytes / rows).map_err(|_| Fault::refused("page row too large"))?;
                layout.planes[k].push(Plane { device, host: layout.bytes, row, unit: input.unit });
                layout.bytes = row
                    .checked_mul(PAGE as usize)
                    .and_then(|b| b.checked_mul(n as usize))
                    .and_then(|b| b.checked_add(layout.bytes))
                    .ok_or_else(|| Fault::refused("pinned store too large"))?;
            }
        }
        if layout.bytes == 0 || plan.cards == 0 {
            return Err(Fault::refused("empty pinned store"));
        }
        Ok(layout)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Validate both pools before visiting any range. Coalesce logical
    /// runs once for all layers. A partial page always ends its run.
    pub fn spans(&self, t: &Transfer, mut visit: impl FnMut(Spot, usize) -> Done) -> Done {
        for mut run in self.runs(t)? {
            while let Some((spot, host)) = run.next(self) { visit(spot, host)?; }
        }
        Ok(())
    }

    fn runs(&self, t: &Transfer) -> Done<VecDeque<Run>> {
        let mut runs = VecDeque::new();
        if t.pages.is_empty() {
            return Err(Fault::refused("empty transfer"));
        }
        for p in &t.pages {
            let k = pool(p);
            let n = [self.plan.common, self.plan.window][k].pages;
            if p.card.0 >= self.pages[k] || p.host.0 >= n || !(1..=PAGE).contains(&p.rows.0) {
                return Err(Fault::refused(format!("invalid page transfer {p:?}")));
            }
        }
        for k in 0..2 {
            let mut pages = t.pages.iter().filter(|p| pool(p) == k).peekable();
            while let Some(first) = pages.next() {
                let mut last = first;
                let mut count = first.rows.0 as usize;
                while count < 64 * PAGE as usize && last.rows.0 == PAGE
                    && let Some(next) = pages.next_if(|p| p.card.0 == last.card.0 + 1 && p.host.0 == last.host.0 + 1)
                {
                    count += next.rows.0 as usize;
                    last = next;
                }
                runs.push_back(Run { pool:k, card:first.card.0 as usize, host:first.host.0 as usize, count, plane:0 });
            }
        }
        Ok(runs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::{HostPage, HostPool, PageNo, Rows, Time};

    #[test]
    fn partial_ink_rows_include_their_group_scales() {
        let plan = StorePlan {
            cards: 2, common: HostPool { pages: 2, copy: Time(1) },
            window: HostPool { pages: 0, copy: Time(0) }, setup: Time(0),
        };
        let layout = PageLayout::new(
            plan,
            PagePool { pages: 2, unit: model::PageUnit::Eight, planes: vec![Spot { on: On::Here, at: 0, bytes: 4608 }] },
            PagePool { pages: 0, unit: model::PageUnit::Row, planes: vec![] },
        ).unwrap();
        for rows in 1..=16 {
            let transfer = Transfer { piece: PieceNo(2), pages: vec![PageCopy {
                pool: Pool::Common, card: PageNo(1), host: HostPage(1), generation: PieceNo(1), rows: Rows(rows),
            }] };
            let mut seen = vec![];
            layout.spans(&transfer, |spot, host| { seen.push((spot.at, spot.bytes, host)); Ok(()) }).unwrap();
            assert_eq!(seen, [(2304, if rows <= 8 { 1152 } else { 2304 }, 2304)]);
        }
    }

    #[test]
    fn only_completed_current_generations_can_move() {
        let common = HostPool { pages: 2, copy: Time(1) };
        let plan = StorePlan { cards: 1, common, window: HostPool { pages: 0, copy: Time(0) }, setup: Time(0) };
        let layout = PageLayout::new(
            plan,
            PagePool { pages: 2, unit: model::PageUnit::Row, planes: vec![Spot { on: On::Here, at: 0, bytes: 32 }] },
            PagePool { pages: 0, unit: model::PageUnit::Row, planes: vec![] },
        )
        .unwrap();
        let transfer = |piece, generation, card, rows| Transfer {
            piece: PieceNo(piece),
            pages: vec![PageCopy {
                pool: Pool::Common,
                card: PageNo(card),
                host: HostPage(0),
                generation: PieceNo(generation),
                rows: Rows(rows),
            }],
        };
        let mut held = Reservations::new(&layout);
        let save = transfer(1, 1, 0, 12);
        let load = transfer(2, 1, 1, 12);
        assert!(held.begin(&load, Direction::Load).is_err());
        held.begin(&save, Direction::Save).unwrap();
        assert!(held.begin(&load, Direction::Load).is_err());
        held.end(&save, Direction::Save);
        assert!(held.begin(&transfer(2, 1, 1, 13), Direction::Load).is_err());
        held.begin(&load, Direction::Load).unwrap();
        let replace = transfer(3, 3, 0, 16);
        assert!(held.begin(&replace, Direction::Save).is_err());
        held.end(&load, Direction::Load);
        held.begin(&replace, Direction::Save).unwrap();
        held.end(&replace, Direction::Save);
        assert!(held.begin(&transfer(4, 1, 1, 12), Direction::Load).is_err());
        assert!(held.begin(&save, Direction::Save).is_err());
    }
}
