// SPDX-License-Identifier: Apache-2.0
//! A writing receipt has one producer on the last board and one host
//! consumer. Two parities can hold three live turns only if the oldest
//! consumer alone takes the mail. Each turn's clock starts independently.
use card::{Done, Fault, Place, Sort};
use pack::Crc32c;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use units::PieceNo;

const EMPTY: u32 = 0;
const READY: u32 = 1;
const BROKEN: u32 = 2;
/// A millisecond less than a card waits for another one (kernels/common/patience.cuh).
const LIMIT: Duration = Duration::from_millis(4_999);
pub(super) const REPORT: usize = 56;

// kernels/links/stage.cu, reply. The card owns the data while Empty.
#[repr(C)]
struct Mail {
    state: AtomicU32,
    body: UnsafeCell<[u8; 4 + REPORT]>,
}
const _: () = assert!(size_of::<Mail>() == 64);

#[derive(Clone, Copy)]
pub(super) struct Inbox<'id> {
    mail: &'id Mail,
    rank: usize,
    peer: usize,
    crc: Crc32c,
}

enum Rejected {
    Broken(u32),
    Late,
    Piece(PieceNo),
    Checksum { sent: u32, actual: u32 },
}

impl<'id> Inbox<'id> {
    /// SAFETY: the mapped slot is kept for the life of the context.
    /// Its one writer and the FIFO consumer obey the system-scope protocol.
    pub(super) unsafe fn mapped(at: Place<'id>, rank: usize, peer: usize, crc: Crc32c) -> Done<Self> {
        if at.sort() != Sort::Host || at.bytes() != size_of::<Mail>() as u64 || !at.address().is_multiple_of(align_of::<Mail>() as u64) {
            return Err(Fault::refused(format!("card {rank} and card {peer}: invalid receipt mailbox")));
        }
        // SAFETY: the checks above establish the size and alignment. Only
        // the state is accessed until the producer releases the payload.
        let mail = unsafe { &*(at.address() as *const Mail) };
        Ok(Self { mail, rank, peer, crc })
    }

    fn take(self, piece: PieceNo, since: Instant, put: impl FnOnce(&[u8; REPORT])) -> Result<bool, Rejected> {
        // The clock before the box: what is empty now was empty when the time was up. A receipt that lies there counts, whenever this thread comes to look. It may have been
        // away since its own part was done: it puts whole passes in line, and there it waits for the threads of other cards.
        let late = since.elapsed() >= LIMIT;
        match self.mail.state.load(Ordering::Acquire) {
            READY => (),
            EMPTY if late => return Err(Rejected::Late),
            EMPTY => return Ok(false),
            bad => return Err(Rejected::Broken(bad)),
        }
        // SAFETY: the acquire paired with P's st.release.sys. P cannot
        // reuse this parity before our release below. No other reader
        // takes this slot, including the turn two places behind us.
        let body = unsafe { &*self.mail.body.get() };
        let sent = u32::from_le_bytes(body[..4].try_into().unwrap());
        let report: &[u8; REPORT] = body[4..].try_into().unwrap();
        let got = PieceNo(u64::from_le_bytes(report[..8].try_into().unwrap()));
        let actual = self.crc.checksum(report);
        if got != piece {
            self.mail.state.store(BROKEN, Ordering::Release);
            return Err(Rejected::Piece(got));
        }
        if actual != sent {
            self.mail.state.store(BROKEN, Ordering::Release);
            return Err(Rejected::Checksum { sent, actual });
        }
        put(report);
        self.mail.state.store(EMPTY, Ordering::Release);
        Ok(true)
    }

    fn fault(self, piece: PieceNo, why: Rejected) -> Fault {
        let cause = match why {
            Rejected::Broken(state) => format!("broken receipt (state {state})"),
            Rejected::Late => format!("receipt timed out after {} ms", LIMIT.as_millis()),
            Rejected::Piece(got) => format!("wrong receipt piece {}", got.0),
            Rejected::Checksum { sent, actual } => format!("receipt CRC32C mismatch {actual:08x}, expected {sent:08x}"),
        };
        Fault::refused(format!("card {} and card {}: {cause}, expected piece {}", self.rank, self.peer, piece.0))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Tick<'id> {
    Main(u32),
    Back(u32),
    Write(u32, Inbox<'id>),
}

pub(super) enum State<'id> {
    OnCard(Tick<'id>),
    Waiting { inbox: Inbox<'id>, since: Instant },
    Answered,
}

impl State<'_> {
    /// Observe every local tick, even when an older receipt is missing.
    /// Check the immutable pocket before looking at the partner's mail.
    pub(super) fn observe(&mut self, main: u32, back: u32, check: impl FnOnce() -> Done) -> Done {
        let Self::OnCard(tick) = *self else { return Ok(()) };
        *self = match tick {
            Tick::Main(t) if t <= main => Self::Answered,
            Tick::Back(t) if t <= back => {
                check()?;
                Self::Answered
            }
            Tick::Write(t, inbox) if t <= main => {
                let since = Instant::now();
                check()?;
                Self::Waiting { inbox, since }
            }
            _ => return Ok(()),
        };
        Ok(())
    }

    /// Only for the front of the line. Empty leaves the runner free
    /// to take another order or notice a stop.
    pub(super) fn ready(&mut self, piece: PieceNo, put: impl FnOnce(&[u8; REPORT])) -> Done<bool> {
        match *self {
            Self::OnCard(_) => Ok(false),
            Self::Answered => Ok(true),
            Self::Waiting { inbox, since } => {
                let taken = inbox.take(piece, since, put).map_err(|why| inbox.fault(piece, why))?;
                if taken {
                    *self = Self::Answered;
                }
                Ok(taken)
            }
        }
    }
}

#[cfg(test)]
mod tests;
