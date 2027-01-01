// SPDX-License-Identifier: Apache-2.0
//! Single owner of the two queues that write into the expert bank (`beside` and `carrier`), and the card-side event ordering between them.
//!
//! Neither copy queue is reachable outside this module, so both single-board (`Graphs::run`) and multi-board (`Rails::pass`) passes go through
//! the same handoff. Every transition uses `cuStreamWaitEvent` (`Queue::after`); the host thread waits for nothing except on clean server stop.
use super::*;
use std::cell::Cell;
use std::ops::Range;

#[path = "beside.rs"]
mod beside;
#[path = "carrier.rs"]
mod carrier;

pub(crate) use carrier::NAP;

/// Codes and scales of gate and up, then of down: a quarter of one expert in each of the four planes.
/// Twenty scales are a word (`kernels/experts/placed.cuh`).
pub const PLANES: [u64; 4] = [1152 * 2560, 1152 * 8 * 8, 5120 * 288, 5120 * 8];
pub const QUARTER: u64 = PLANES[0] + PLANES[1] + PLANES[2] + PLANES[3];

/// Exact byte ranges of the bank pool's two halves: `[gate+up, down]`.
pub fn pool_halves(pool: Spot, width: u64) -> [Spot; 2] {
    assert_eq!(pool.bytes, width * QUARTER, "bank pool size does not match width");
    let up = (PLANES[0] + PLANES[1]) * width;
    [pool.part(0, up), pool.from(up)]
}

/// Who last wrote into one half of the bank's pool (`0` = gate and up, `1` = down),
/// and whether the other copy queue has yet to wait for that write on the card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Writer {
    /// No un-ordered write from the other queue is pending in this half.
    #[default]
    Neither,
    /// The beside queue copied into this half and recorded `come[half]`; the carrier
    /// must wait on `come[half]` before copying into any byte that meets it.
    Beside,
    /// The carrier copied into this half; the beside queue (and `main` on `Part::clears`)
    /// must wait on `cleared` before writing here again.
    Carrier,
}

/// Pure state machine for who may write into each half of `bank.pool`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BankOrder {
    pool: Option<[Spot; 2]>,
    writer: [Writer; 2],
    /// Whether the carrier has written anywhere since the last `cleared` (guards a first `BankBring`
    /// that arrives before `pool` has ever been named).
    carrier_since_clear: bool,
}

impl BankOrder {
    /// Current writer state of half `half` (`0` = gate and up, `1` = down).
    pub fn writer(&self, half: usize) -> Writer {
        self.writer[half]
    }

    /// The beside queue is about to copy into `halves` of `pool`. Returns whether it must
    /// wait on the carrier's `cleared` event first.
    pub fn beside_bring(&mut self, pool: Spot, width: u64, halves: Range<usize>) -> bool {
        let spots = pool_halves(pool, width);
        let first_or_moved = self.pool != Some(spots);
        let wait_carrier = halves.clone().any(|h| self.writer[h] == Writer::Carrier)
            || (first_or_moved && (self.carrier_since_clear || self.writer.contains(&Writer::Carrier)));
        self.pool = Some(spots);
        if wait_carrier {
            for w in &mut self.writer {
                if *w == Writer::Carrier {
                    *w = Writer::Neither;
                }
            }
            self.carrier_since_clear = false;
        }
        for h in halves {
            self.writer[h] = Writer::Beside;
        }
        wait_carrier
    }

    /// The carrier is about to copy into `to`. Returns `[wait_up, wait_down]`: for each half `h`
    /// that is true, the carrier's queue must wait on `beside.come[h]` before issuing the copy.
    pub fn carrier_copy(&mut self, to: Spot) -> [bool; 2] {
        self.carrier_since_clear = true;
        let Some(spots) = self.pool else {
            return [false, false];
        };
        let mut wait = [false; 2];
        for h in 0..2 {
            if to.meets(spots[h]) {
                if self.writer[h] == Writer::Beside {
                    wait[h] = true;
                }
                self.writer[h] = Writer::Carrier;
            }
        }
        wait
    }

    /// `Part::clears()` ordered `main` and `beside` after all carrier copies submitted so far.
    /// Any `Writer::Beside` half stays `Writer::Beside`: clearing the carrier does not order
    /// the carrier after the beside queue.
    pub fn cleared(&mut self) {
        for w in &mut self.writer {
            if *w == Writer::Carrier {
                *w = Writer::Neither;
            }
        }
        self.carrier_since_clear = false;
    }
}

/// Sole owner of `Beside` and `Carrier` for one card.
pub(crate) struct Bank<'id> {
    beside: beside::Beside<'id>,
    carrier: carrier::Carrier<'id>,
    cleared: card::Event<'id>,
    order: Cell<BankOrder>,
}

impl<'id> Bank<'id> {
    pub(crate) fn new(card: &Card<'id>) -> Done<Self> {
        Ok(Self {
            beside: beside::Beside::new(card)?,
            carrier: carrier::Carrier::new(),
            cleared: card.event()?,
            order: Cell::new(BankOrder::default()),
        })
    }

    /// `graphs::put` for a step of a pass over a prompt, routing `BankBring`/`BankGate`/`BankDown`/`BankChoose`/`BankRest`
    /// through the beside queue and enforcing `Carrier -> Beside` ordering before any non-empty bank copy.
    pub(crate) fn put(&self, kernels: &Kernels, ground: &Ground<'id>, main: &Queue<'id>, step: &Step) -> Done {
        self.beside.put(kernels, ground, main, step, |pool, width, halves| {
            let mut state = self.order.get();
            let wait_carrier = state.beside_bring(pool, width, halves);
            if wait_carrier && self.carrier.record(&self.cleared)? {
                self.beside.after(&self.cleared)?;
            }
            self.order.set(state);
            Ok(())
        })
    }

    /// Enqueues host-to-card expert copies from `Part::carry`, ordering the carrier queue after
    /// `beside.come[h]` on the card (`cuStreamWaitEvent`) whenever a copy meets a half written by `Beside`.
    pub(crate) fn carry(&mut self, card: &Card<'id>, ground: &Ground<'id>, part: &mut impl Part, between: bool) -> Done<bool> {
        let beside = &self.beside;
        let order = &self.order;
        self.carrier.go(card, ground, part, between, |queue, to| {
            let mut state = order.get();
            let waits = state.carrier_copy(to);
            for (half, wait) in waits.into_iter().enumerate() {
                if wait {
                    queue.after(beside.come(half))?;
                }
            }
            order.set(state);
            Ok(())
        })
    }

    /// Orders `main` and `beside` after every carrier copy already in line, on the card (no host wait).
    pub(crate) fn clear(&mut self, main: &Queue<'id>) -> Done {
        if self.carrier.record(&self.cleared)? {
            main.after(&self.cleared)?;
            self.beside.after(&self.cleared)?;
        }
        let mut state = self.order.get();
        state.cleared();
        self.order.set(state);
        Ok(())
    }

    /// Drains both copy queues on clean server stop (respecting `stopped`).
    pub(crate) fn drain(&self) -> Done {
        self.beside.finish(START)?;
        self.carrier.finish(START)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doors::On;

    fn spot(at: u64, bytes: u64) -> Spot {
        Spot { on: On::Here, at, bytes }
    }

    #[test]
    fn carrier_waits_only_when_meeting_a_half_written_by_beside_and_once_per_handoff() {
        let width = 8u64;
        let pool = spot(1 << 24, width * QUARTER);
        let [up, down] = pool_halves(pool, width);
        let mut order = BankOrder::default();

        // Layer-0 head start writes both halves.
        assert!(!order.beside_bring(pool, width, 0..1));
        assert!(!order.beside_bring(pool, width, 1..2));
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);

        // Copies outside bank.pool (e.g. own or keys while parked on 8 cards) never wait and preserve Beside state.
        let own = spot(pool.end() + 4096, 256 << 10);
        assert_eq!(order.carrier_copy(own), [false, false]);
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);

        // A non-bank `Part::clears()` (e.g. writer key border) must NOT erase Beside's pending waits.
        order.cleared();
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);

        // First copy to Up waits on come[0] only; second copy to Up does not repeat the wait.
        assert_eq!(order.carrier_copy(up.part(0, 256 << 10)), [true, false]);
        assert_eq!(order.carrier_copy(up.part(256 << 10, 256 << 10)), [false, false]);
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Carrier, Writer::Beside]);

        // A partial clear (e.g. short prompt) clears Carrier on Up but keeps Beside pending on Down.
        order.cleared();
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Neither, Writer::Beside]);

        // First copy to Down still waits on come[1].
        assert_eq!(order.carrier_copy(down.part(0, 256 << 10)), [false, true]);
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Neither, Writer::Carrier]);

        // Next group opens after `Part::clears()`: Carrier cleared, beside needs no extra wait.
        order.cleared();
        assert!(!order.beside_bring(pool, width, 0..2));
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);
    }

    #[test]
    fn straddling_copy_waits_on_both_halves_and_missed_clear_is_still_ordered() {
        let width = 5u64;
        let pool = spot(1 << 24, width * QUARTER);
        let [up, _down] = pool_halves(pool, width);
        let mut order = BankOrder::default();

        // Carrier copies before any Beside ever ran: even if `Part::clears()` were forgotten, first BankBring waits.
        assert_eq!(order.carrier_copy(up.part(0, 256 << 10)), [false, false]);
        assert!(order.beside_bring(pool, width, 0..2));
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);

        // A single 256 KiB copy straddling the Up/Down plane boundary waits on BOTH come[0] and come[1].
        let straddle = spot(up.end() - (128 << 10), 256 << 10);
        assert_eq!(order.carrier_copy(straddle), [true, true]);
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Carrier, Writer::Carrier]);

        // Even if `Part::clears()` were omitted before the next BankBring, Beside waits on Carrier.
        assert!(order.beside_bring(pool, width, 0..1));
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Neither]);
        assert!(!order.beside_bring(pool, width, 1..2));
        assert_eq!([order.writer(0), order.writer(1)], [Writer::Beside, Writer::Beside]);
    }
}
