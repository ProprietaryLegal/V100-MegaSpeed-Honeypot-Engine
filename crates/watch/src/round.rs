// SPDX-License-Identifier: Apache-2.0
use super::*;
use card::{Card, Queue};

/// Result flag shared by all cards. Counts probes too, independently of PieceNo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Number(pub u64);

#[derive(Debug, Clone, Copy)]
pub(super) enum Order {
    Work(PieceNo),
    Probe,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Ticks {
    pub issued: u32,
    pub passed: u32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Step {
    name: &'static str,
    since: Instant,
    until: Instant,
    ticks: Option<Ticks>,
}

impl Step {
    /// Its limit counts from its start, or from the last row that came after it.
    fn due(&self, row: Instant) -> Instant {
        self.until + row.saturating_duration_since(self.since)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Reply {
    Waiting(Step),
    Done(Step),
}

#[derive(Debug)]
pub(super) struct Flight {
    number: Number,
    order: Order,
    replies: Vec<Reply>,
}

#[derive(Debug, Default, Clone)]
pub(super) struct CardState {
    room: Option<(u64, u64)>,
    last: Option<(Number, Order, Step)>,
    ticks: Option<(Number, &'static str, Ticks)>,
}

impl Board {
    pub(super) fn inventory(&self) -> String {
        use std::fmt::Write;
        let mut lines = String::new();
        for (id, card) in self.cards.iter().enumerate() {
            write!(lines, "card {id}: ").unwrap();
            match card.room {
                Some((free, total)) => writeln!(lines, "{free} of {total} bytes free at last sample"),
                None => writeln!(lines, "memory unknown"),
            }
            .unwrap();
            if let Some((n, step, ticks)) = card.ticks {
                writeln!(lines, "  round {} {step:?} tick {} issued, {} passed", n.0, ticks.issued, ticks.passed).unwrap();
            }
            if let Some((n, order, step)) = card.last {
                writeln!(lines, "  last complete round {} {order:?} step {:?}", n.0, step.name).unwrap();
            }
            for f in &self.flights {
                let (state, s) = match f.replies[id] {
                    Reply::Waiting(s) => ("waiting", s),
                    Reply::Done(s) => ("done", s),
                };
                writeln!(lines, "  {state} round {} {:?} step {:?} limit {:?} ticks {:?}", f.number.0, f.order, s.name, s.until - s.since, s.ticks)
                    .unwrap();
            }
        }
        lines
    }
}

impl Flight {
    pub fn next(&self, row: Instant) -> Option<Instant> {
        self.replies
            .iter()
            .filter_map(|reply| match reply {
                Reply::Waiting(step) => Some(step.due(row)),
                Reply::Done(_) => None,
            })
            .min()
    }

    pub fn late(&self, deadline: Instant, row: Instant) -> Option<Cause> {
        self.replies.iter().enumerate().find_map(|(i, reply)| {
            if let Reply::Waiting(s) = reply
                && s.due(row) <= deadline
            {
                return Some(Cause::Late {
                    card: CardNo(i as u8),
                    order: self.order,
                    number: self.number,
                    step: s.name,
                    after: s.until - s.since,
                    ticks: s.ticks,
                });
            }
            None
        })
    }
}

#[derive(Clone)]
pub struct Round {
    pub(super) watch: Watch,
    number: Number,
}

pub enum Idle {
    Busy,
    Sleep(Duration),
    Probe(Round),
}

impl Watch {
    fn arm(&self, b: &mut Board, now: Instant, order: Order, name: &'static str, limit: Duration) -> Done<Round> {
        let deadline = b.deadline(b.row.at()).ok_or_else(|| Fault::refused("an order after the end"))?;
        let until = now.checked_add(limit).ok_or_else(|| Fault::refused("deadline out of range"))?.min(deadline);
        if now >= until {
            return Err(Fault::new(What::Late { after: limit }));
        }
        b.serial += 1;
        let number = Number(b.serial);
        let step = Step { name, since: now, until, ticks: None };
        let mut replies = b.spare.pop().ok_or_else(|| Fault::refused("watch order capacity exceeded"))?;
        replies.resize(b.cards.len(), Reply::Waiting(step));
        b.flights.push(Flight { number, order, replies });
        Ok(Round { watch: self.clone(), number })
    }

    /// A clock for every recipient, including one that never picks up its order.
    pub fn order(&self, piece: PieceNo, step: &'static str, limit: Duration) -> Done<Round> {
        self.edit(|b, now| self.arm(b, now, Order::Work(piece), step, limit))
    }

    /// Called only by the desk after checking for real work. Wake on new work
    /// or after Sleep, whichever is first. First probe immediately after loading.
    pub fn idle(&self, limit: Duration) -> Done<Idle> {
        self.edit(|b, now| {
            if !b.flights.is_empty() {
                return Ok(Idle::Busy);
            }
            if let Phase::Well { last } = b.phase()
                && now < last + b.fresh / 2
            {
                return Ok(Idle::Sleep(last + b.fresh / 2 - now));
            }
            self.arm(b, now, Order::Probe, "idle probe", limit).map(Idle::Probe)
        })
    }

    /// Sample at startup after allocating. No driver query on the fault path.
    pub fn memory(&self, id: CardNo, card: &Card<'_>) -> Done {
        let room = self.checked(card.room())?;
        self.edit(|b, _| {
            b.cards.get_mut(id.0 as usize).ok_or_else(|| Fault::refused("unknown card"))?.room = Some(room);
            Ok(())
        })
    }

    fn checked<T>(&self, result: Done<T>) -> Done<T> {
        result.inspect_err(|e| self.trip(Cause::Card(e.clone())))
    }
}

impl Round {
    pub fn number(&self) -> Number {
        self.number
    }

    fn update<T>(&self, id: CardNo, edit: impl FnOnce(&mut Step, Instant) -> Done<T>) -> Done<T> {
        self.watch.edit(|b, now| {
            let (_, step) = self.pending(b, id)?;
            edit(step, now)
        })
    }

    fn pending<'a>(&self, b: &'a mut Board, id: CardNo) -> Done<(usize, &'a mut Step)> {
        let index = b
            .flights
            .iter()
            .position(|f| f.number == self.number)
            .ok_or_else(|| Fault::refused(format!("unknown or finished round {}", self.number.0)))?;
        match b.flights[index].replies.get_mut(id.0 as usize) {
            Some(Reply::Waiting(s)) => Ok((index, s)),
            _ => Err(Fault::refused(format!("unexpected reply from card {} for round {}", id.0, self.number.0))),
        }
    }

    /// A step has its own limit inside the original order deadline.
    pub fn step(&self, id: CardNo, name: &'static str, limit: Duration) -> Done {
        self.watch.edit(|b, now| {
            let row = b.row.at();
            let (_, step) = self.pending(b, id)?;
            let until = now.checked_add(limit).ok_or_else(|| Fault::refused("deadline out of range"))?;
            *step = Step { name, since: now, until: until.min(step.due(row)), ticks: None };
            Ok(())
        })
    }

    pub(super) fn ticks(&self, id: CardNo, issued: u32, passed: u32) -> Done<Duration> {
        self.watch.edit(|b, now| {
            let row = b.row.at();
            let (_, s) = self.pending(b, id)?;
            let ticks = Ticks { issued, passed };
            s.ticks = Some(ticks);
            let left = s.due(row) - now;
            b.cards[id.0 as usize].ticks = Some((self.number, s.name, ticks));
            Ok(left)
        })
    }

    /// Put a tick after the work. Only the owning thread can read the queue.
    /// Publish snapshots on either side of the driver's stop-aware wait.
    pub fn fence(&self, id: CardNo, queue: &Queue<'_>) -> Done {
        self.update(id, |_, _| Ok(()))?;
        let issued = self.watch.checked(queue.tick())?;
        let seen = queue.passed();
        let left = self.ticks(id, issued, seen)?;
        self.watch.checked(queue.finish(left))?;
        let passed = queue.passed();
        if seen != passed {
            self.ticks(id, issued, passed)?;
        }
        if passed != issued {
            return self.watch.checked(Err(Fault::refused(format!("queue finished at tick {passed}, expected {issued}"))));
        }
        Ok(())
    }

    /// Run a recorded, scratch-only round on this card's normal work queue.
    pub fn probe<'id>(&self, id: CardNo, queue: &Queue<'id>, small: &card::Round<'id>) -> Done {
        self.watch.edit(|b, _| {
            let (index, _) = self.pending(b, id)?;
            if !matches!(b.flights[index].order, Order::Probe) {
                return Err(Fault::refused("a probe cannot answer a desk order"));
            }
            Ok(())
        })?;
        self.watch.checked(queue.run(small))?;
        self.fence(id, queue)?;
        self.done(id, self.number)
    }

    /// For work, supply the tag actually read back after the result.
    pub fn done(&self, id: CardNo, returned: Number) -> Done {
        self.watch.edit(|b, now| {
            let (index, step) = self.pending(b, id)?;
            if returned != self.number {
                return Err(Fault::refused(format!("card {} returned round {}, expected {}", id.0, returned.0, self.number.0)));
            }
            let step = *step;
            let f = &mut b.flights[index];
            f.replies[id.0 as usize] = Reply::Done(step);
            b.cards[id.0 as usize].last = Some((self.number, f.order, step));
            if f.next(now).is_none() {
                let mut replies = b.flights.remove(index).replies;
                replies.clear();
                b.spare.push(replies);
                if !matches!(b.phase(), Phase::Ending) {
                    b.state = State::Live(Phase::Well { last: now });
                }
            }
            Ok(())
        })
    }
}
