// SPDX-License-Identifier: Apache-2.0
//! A pinned image of each layer's key and value planes, with its own
//! page numbers. Only committed leading rows cross the link.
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
    tick: Option<u32>,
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
        Some((p.device.part((self.card * page) as u64, (self.count * p.row) as u64), p.host + self.host * page))
    }
}

struct Lane<'id> {
    queue: Queue<'id>,
    direction: Direction,
    pending: Option<Pending>,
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
    /// Call before announcing readiness. No driver allocation on the
    /// serving path. Both queues and their completion words live here.
    pub fn with_store(self, layout: PageLayout) -> Done<StoredRunner<'c, 'id, P>> {
        if self.me.0 >= layout.plan.cards || layout.bytes.checked_next_multiple_of(4096).is_none() {
            return Err(Fault::refused("invalid pinned store size or rank"));
        }
        for plane in layout.planes.iter().flatten() {
            self.ground.place(plane.device)?;
        }
        let held = Reservations::new(&layout);
        let pinned = self.card.host_block(layout.bytes)?;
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
        let mut transfers = [0u64; 2];
        let mut writes = [0u64; 2];
        let mut wide = 0u64;
        // Only compare single-row writes. Keep probes and reads in the
        // same completion order without charging them to a writer.
        let mut started: VecDeque<Option<(usize, Instant)>> = VecDeque::with_capacity(AHEAD);
        let mut samples = [(0u64, Duration::ZERO); 4];
        loop {
            let me = self.runner.me;
            for (i, lane) in self.lanes.iter_mut().enumerate() {
                let Some(p) = &mut lane.pending else { continue };
                if p.tick.is_some_and(|t| lane.queue.passed() < t) { continue; }
                if p.runs.is_empty() {
                    let p = lane.pending.take().unwrap();
                    transfers[i] += 1;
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
            if let Some(told) = self.runner.end()? {
                if let Some((kind, since)) = started.pop_front().expect("one clock entry per pass or probe") {
                    samples[kind].0 += 1;
                    samples[kind].1 += since.elapsed();
                }
                if let Some(receipt) = told {
                    tell(receipt);
                }
                last = Instant::now();
            }
            if self.runner.line.len() < AHEAD {
                let idle = self.runner.line.is_empty() && self.lanes.iter().all(|l| l.pending.is_none());
                let next = if idle && last.elapsed() > AWAKE {
                    errands.recv().map_err(|_| TryRecvError::Disconnected)
                } else {
                    errands.try_recv()
                };
                match next {
                    Ok(errand) => {
                        let mut clock = None;
                        if let PageErrand::Pass(order, _) = &errand && let Order::Write { rounds, .. } = &**order {
                            if rounds.len() == 1 && rounds[0].rows == Rows(1) {
                                let kind = usize::from(self.lanes[0].pending.is_some()) + 2 * usize::from(self.lanes[1].pending.is_some());
                                clock = Some((kind, Instant::now()));
                            }
                            wide += u64::from(rounds.iter().any(|r| r.rows.0 > 8));
                            for (n, lane) in writes.iter_mut().zip(&self.lanes) { *n += u64::from(lane.pending.is_some()); }
                        }
                        if matches!(errand, PageErrand::Pass(..) | PageErrand::Probe(_)) {
                            started.push_back(clock);
                        }
                        self.start(errand)?;
                        last = Instant::now();
                    }
                    Err(TryRecvError::Disconnected) if idle => {
                        eprintln!("rank {}: {} saves, {} loads, {} writes during saves, {} during loads, {wide} wide writes", me.0, transfers[0], transfers[1], writes[0], writes[1]);
                        for (label, (n, total)) in ["alone", "saving", "loading", "both"].into_iter().zip(samples) {
                            if n != 0 {
                                eprintln!("rank {}: {n} one-row writes {label}, mean {} us", me.0, total.as_micros() / u128::from(n));
                            }
                        }
                        return self.checkpoint();
                    }
                    Err(_) => (),
                }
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
                layout.planes[k].push(Plane { device, host: layout.bytes, row });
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
    fn only_completed_current_generations_can_move() {
        let common = HostPool { pages: 2, copy: Time(1) };
        let plan = StorePlan { cards: 1, common, window: HostPool { pages: 0, copy: Time(0) }, setup: Time(0) };
        let layout = PageLayout::new(
            plan,
            PagePool { pages: 2, planes: vec![Spot { on: On::Here, at: 0, bytes: 32 }] },
            PagePool { pages: 0, planes: vec![] },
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
