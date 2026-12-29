// SPDX-License-Identifier: Apache-2.0
//! One round on a small card. Every weight keeps its virtual address. The leading GiB of physical pages
//! repeats until the last partial GiB, and only one step's weights have to be present at a time.
//! Whole recordings are for correctness. Only individual steps are timed, after their weights arrive.

use card::{Card, Done, Fault, Fill, HostBlock, Orders, Queue};
use desk::Order;
use doors::{Ground, Kernels, Spot, Use};
use model::{Letter, Part, Plan, Step};
use pack::{BLOCK, BadBlock, Crc32c, Pack};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::{Duration, Instant};

const BASE: u64 = 0x1000_0000_0000;
const SLAB: u64 = 1 << 30;
const WAIT: Duration = Duration::from_secs(5);
pub type Times = Vec<(&'static str, Duration)>;

pub fn room(bytes: u64) -> u64 {
    bytes / SLAB * SLAB + 2 * SLAB
}

/// Read and check the whole pack before taking a card.
pub fn read(pack: &Pack, path: &Path) -> std::io::Result<Vec<u8>> {
    // These short experiments repeatedly use the same file. Let the host cache its pages.
    let file = File::open(path)?;
    let crc = Crc32c::new()?;
    let mut weights = vec![0; pack.head().data_bytes];
    file.read_exact_at(&mut weights, pack.data_offset() as u64)?;
    for (block, data) in weights.chunks(BLOCK).enumerate() {
        let expected = pack.head().crc32c[block];
        let actual = crc.checksum(data);
        if expected != actual {
            let bad = BadBlock { rank: pack.head().rank.index(), block, expected, actual };
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, bad));
        }
    }
    Ok(weights)
}

/// Refuse simultaneous reads from two virtual ranges that would overwrite one another.
fn inputs(step: &Step, weights: Spot) -> Done<Vec<Spot>> {
    let uses = match step {
        Step::Run(launch) => launch.touches(),
        Step::Copy { to, from } => vec![(Use::In, "from", *from), (Use::Out, "to", *to)],
    };
    let mut used = vec![];
    let mut inputs = vec![];
    for (role, name, spot) in uses {
        if !spot.meets(weights) {
            continue;
        }
        if role != Use::In || spot.bytes > SLAB || spot.end() > weights.end() {
            return Err(Fault::refused(format!("cannot stream weight {name} at {spot:?}")));
        }
        let first = spot.at % SLAB;
        let end = first + spot.bytes;
        for range in [first..end.min(SLAB), 0..end.saturating_sub(SLAB)] {
            if !range.is_empty() {
                if used.iter().any(|&(lo, hi)| range.start < hi && lo < range.end) {
                    return Err(Fault::refused(format!("weight {name} would overwrite another input of this step")));
                }
                used.push((range.start, range.end));
            }
        }
        inputs.push(spot);
    }
    Ok(inputs)
}

pub struct Stream<'a, 'id> {
    card: &'a Card<'id>,
    kernels: &'a Kernels,
    queue: Queue<'id>,
    ground: Ground<'id>,
    letter: HostBlock<'id>,
    weights: HostBlock<'id>,
    plan: Plan,
    answer_bytes: u64,
}

impl<'a, 'id> Stream<'a, 'id> {
    pub fn new(card: &'a Card<'id>, kernels: &'a Kernels, plan: &Plan, data: &[u8]) -> Done<Self> {
        let queue = card.queue(0, 0)?;
        kernels.prepare(&queue)?;
        let bytes = plan.here.next_multiple_of(card::Sort::Card.page());
        let prefix = plan.weights.end() / SLAB * SLAB;
        if plan.weights.at != 0 || plan.weights.bytes != data.len() as u64 || prefix == 0 || bytes > room(plan.weights.bytes) {
            return Err(Fault::refused("streaming needs a pack at offset zero and at most 3 GiB of physical pages"));
        }
        let physical = SLAB + bytes - prefix;
        if physical > card.room()?.0 {
            return Err(Fault::refused(format!("no room for {physical} bytes of physical pages")));
        }
        println!("streaming {} weight bytes through {physical} bytes of physical pages including work and KV", data.len());
        let mut space = card.space(std::slice::from_ref(&(BASE..BASE + bytes)))?;
        let slab = card.pages(SLAB)?;
        let suffix = card.pages(bytes - prefix)?;
        let mut pages = vec![&slab; (prefix / SLAB) as usize];
        pages.push(&suffix);
        space.lay(BASE, &pages)?;
        let here = space.place(BASE, bytes).expect("just laid");
        let letter = card.host_block(plan.letter as usize)?;
        let host = card.host_block(plan.answer.bytes as usize)?.place().part(0, plan.answer.bytes).unwrap();
        let ground = Ground { here, host, peers: vec![] };
        let weights = card.host_block(data.len())?;
        // SAFETY: this fresh host block is filled before any transfer is queued.
        (unsafe { weights.bytes() })[..data.len()].copy_from_slice(data);
        queue.fill(here.part(plan.weights.end(), bytes - plan.weights.end()).unwrap(), Fill::Bytes(0))?;
        for (spot, fixed) in &plan.fixed {
            queue.write(ground.place(*spot)?, fixed.clone().leak())?;
        }
        queue.finish(WAIT)?;
        Ok(Self { card, kernels, queue, ground, letter, weights, plan: plan.clone(), answer_bytes: 0 })
    }

    pub fn prepare<P: Part>(&mut self, part: &mut P, order: &Order) -> Done<Vec<Step>> {
        self.queue.finish(WAIT)?;
        // SAFETY: no outstanding reader of this host block, and we have the stream exclusively.
        let mut letter = Letter::new(unsafe { self.letter.bytes() });
        let shape = part.letter(order, &mut letter);
        self.answer_bytes = part.answer_bytes(&shape);
        let steps = part.steps(&shape);
        self.plan.audit(&steps).map_err(Fault::refused)?;
        for &(spot, offset) in letter.parts() {
            self.queue.copy(self.ground.place(spot)?, self.letter.place().part(offset as u64, spot.bytes).unwrap())?;
        }
        for &(to, from) in letter.copies() {
            self.queue.copy(self.ground.place(to)?, self.ground.place(from)?)?;
        }
        Ok(steps)
    }

    fn load(&self, on: &impl Orders<'id>, step: &Step) -> Done {
        for spot in inputs(step, self.plan.weights)? {
            on.copy(self.ground.place(spot)?, self.weights.place().part(spot.at, spot.bytes).unwrap())?;
        }
        Ok(())
    }

    fn put(&self, on: &impl Orders<'id>, step: &Step) -> Done {
        match step {
            Step::Run(launch) => self.kernels.launch(on, &self.ground, launch),
            Step::Copy { to, from } => on.copy(self.ground.place(*to)?, self.ground.place(*from)?),
        }
    }

    pub fn run(&mut self, steps: &[Step], time: bool) -> Done<(Vec<u8>, Times)> {
        let answer = self.ground.place(self.plan.answer.part(0, self.answer_bytes))?;
        self.queue.fill(answer, Fill::Bytes(0xff))?;
        let mut times = vec![];
        if time {
            for step in steps {
                self.load(&self.queue, step)?;
                self.put(&self.queue, step)?;
                self.queue.finish(WAIT)?;
                let start = Instant::now();
                for _ in 0..8 {
                    self.put(&self.queue, step)?;
                }
                self.queue.finish(WAIT)?;
                let name = match step {
                    Step::Run(launch) => launch.name(),
                    Step::Copy { .. } => "copy",
                };
                times.push((name, start.elapsed() / 8));
            }
            // In-place operations were repeated. Their answer is meaningless.
            return Ok((vec![], times));
        }
        let round = self.card.record(0, |lane| {
            for step in steps {
                self.load(&lane, step)?;
                self.put(&lane, step)?;
            }
            Ok(())
        })?;
        self.queue.run(&round)?;
        let host = self.ground.host.part(0, self.answer_bytes).expect("the answer fits the plan");
        self.queue.copy(host, answer)?;
        self.queue.finish(WAIT)?;
        // SAFETY: the preceding finish completed the only writer. Copy out before reusing this answer.
        let bytes = unsafe { host.on_host() }.expect("host answer").to_vec();
        Ok((bytes, times))
    }
}
