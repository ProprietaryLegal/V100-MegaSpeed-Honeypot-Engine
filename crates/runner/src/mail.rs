// SPDX-License-Identifier: Apache-2.0
//! A writing receipt has one producer on the last board and one host
//! consumer. Two parities can hold several live turns only if the oldest
//! consumer alone takes the mail. Each turn's clock starts independently.
//! A pass of a prompt has mailboxes of its own: there the card takes the
//! report, and it would not wait for a turn whose report still lies here.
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
pub(super) const MAX_CHATS: usize = 4;
pub(super) const MAX_REPORT: usize = REPORT * MAX_CHATS;

// kernels/links/stage.cu, reply. The card owns the data while Empty.
#[repr(C)]
struct Mail {
    state: AtomicU32,
    body: UnsafeCell<[u8; 4 + REPORT]>,
}
const _: () = assert!(size_of::<Mail>() == 64);

// kernels/links/eight_stage.cu, reply_multi.
#[repr(C)]
struct MultiMail {
    state: AtomicU32,
    crc: UnsafeCell<u32>,
    chats: UnsafeCell<u32>,
    metas_crc: UnsafeCell<u32>,
    body: UnsafeCell<[u8; MAX_REPORT]>,
    _tail: [u8; 16],
}
const _: () = assert!(size_of::<MultiMail>() == 256);

#[derive(Clone, Copy)]
enum BoxKind<'id> {
    Single(&'id Mail),
    Multi(&'id MultiMail, usize, u32),
}

#[derive(Clone, Copy)]
pub(super) struct Inbox<'id> {
    kind: BoxKind<'id>,
    rank: usize,
    peer: usize,
    crc: Crc32c,
}

enum Rejected {
    Broken(u32),
    Late,
    Piece(PieceNo),
    Checksum { sent: u32, actual: u32 },
    Chats { got: u32, expected: usize },
    Metas { sent: u32, expected: u32 },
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
        Ok(Self { kind: BoxKind::Single(mail), rank, peer, crc })
    }

    /// SAFETY: same invariants as `mapped`, for a 256-byte multi-chat receipt mailbox (`chats` in `2..=4`).
    pub(super) unsafe fn mapped_multi(
        at: Place<'id>,
        chats: usize,
        metas_crc: u32,
        rank: usize,
        peer: usize,
        crc: Crc32c,
    ) -> Done<Self> {
        if !(2..=MAX_CHATS).contains(&chats)
            || at.sort() != Sort::Host
            || at.bytes() != size_of::<MultiMail>() as u64
            || !at.address().is_multiple_of(align_of::<MultiMail>() as u64)
        {
            return Err(Fault::refused(format!("card {rank} and card {peer}: invalid multi-chat receipt mailbox")));
        }
        // SAFETY: the checks above establish size and alignment; only `state` is accessed until the producer releases the payload.
        let mail = unsafe { &*(at.address() as *const MultiMail) };
        Ok(Self { kind: BoxKind::Multi(mail, chats, metas_crc), rank, peer, crc })
    }

    fn take(self, piece: PieceNo, since: Instant, put: impl FnOnce(&[u8])) -> Result<bool, Rejected> {
        // The clock before the box: what is empty now was empty when the time was up. A receipt that lies there counts, whenever this thread comes to look. It may have been
        // away since its own part was done: it puts whole passes in line, and there it waits for the threads of other cards.
        let late = since.elapsed() >= LIMIT;
        match self.kind {
            BoxKind::Single(mail) => {
                match mail.state.load(Ordering::Acquire) {
                    READY => (),
                    EMPTY if late => return Err(Rejected::Late),
                    EMPTY => return Ok(false),
                    bad => return Err(Rejected::Broken(bad)),
                }
                // SAFETY: the acquire paired with P's st.release.sys. P cannot
                // reuse this parity before our release below. No other reader
                // takes this slot, including the turn two places behind us.
                let body = unsafe { &*mail.body.get() };
                let sent = u32::from_le_bytes(body[..4].try_into().unwrap());
                let report: &[u8; REPORT] = body[4..].try_into().unwrap();
                let got = PieceNo(u64::from_le_bytes(report[..8].try_into().unwrap()));
                let actual = self.crc.checksum(report);
                if got != piece {
                    mail.state.store(BROKEN, Ordering::Release);
                    return Err(Rejected::Piece(got));
                }
                if actual != sent {
                    mail.state.store(BROKEN, Ordering::Release);
                    return Err(Rejected::Checksum { sent, actual });
                }
                put(report);
                mail.state.store(EMPTY, Ordering::Release);
                Ok(true)
            }
            BoxKind::Multi(mail, chats, expected_metas) => {
                match mail.state.load(Ordering::Acquire) {
                    READY => (),
                    EMPTY if late => return Err(Rejected::Late),
                    EMPTY => return Ok(false),
                    bad => return Err(Rejected::Broken(bad)),
                }
                // SAFETY: the acquire above paired with P's st.release.sys; P cannot reuse this parity before our release below.
                let got_chats = unsafe { *mail.chats.get() };
                if got_chats as usize != chats {
                    mail.state.store(BROKEN, Ordering::Release);
                    return Err(Rejected::Chats { got: got_chats, expected: chats });
                }
                // SAFETY: same acquire/release pairing protects `metas_crc` until `state` is stored back to `EMPTY`.
                let got_metas = unsafe { *mail.metas_crc.get() };
                if got_metas != expected_metas {
                    mail.state.store(BROKEN, Ordering::Release);
                    return Err(Rejected::Metas { sent: got_metas, expected: expected_metas });
                }
                // SAFETY: same acquire/release pairing protects `crc` and `body` until `state` is stored back to `EMPTY`.
                let sent = unsafe { *mail.crc.get() };
                // SAFETY: same acquire/release pairing protects `body` until `state` is stored back to `EMPTY`.
                let body = unsafe { &*mail.body.get() };
                let report = &body[..chats * REPORT];
                for c in 0..chats {
                    let chunk = &report[c * REPORT..(c + 1) * REPORT];
                    let got = PieceNo(u64::from_le_bytes(chunk[..8].try_into().unwrap()));
                    if got != piece {
                        mail.state.store(BROKEN, Ordering::Release);
                        return Err(Rejected::Piece(got));
                    }
                }
                let actual = self.crc.checksum(report);
                if actual != sent {
                    mail.state.store(BROKEN, Ordering::Release);
                    return Err(Rejected::Checksum { sent, actual });
                }
                put(report);
                mail.state.store(EMPTY, Ordering::Release);
                Ok(true)
            }
        }
    }

    fn fault(self, piece: PieceNo, why: Rejected) -> Fault {
        let cause = match why {
            Rejected::Broken(state) => format!("broken receipt (state {state})"),
            Rejected::Late => format!("receipt timed out after {} ms", LIMIT.as_millis()),
            Rejected::Piece(got) => format!("wrong receipt piece {}", got.0),
            Rejected::Checksum { sent, actual } => format!("receipt CRC32C mismatch {actual:08x}, expected {sent:08x}"),
            Rejected::Chats { got, expected } => format!("wrong receipt chat count {got}, expected {expected}"),
            Rejected::Metas { sent, expected } => format!("wrong receipt chat metas {sent:08x}, expected {expected:08x}"),
        };
        Fault::refused(format!("card {} and card {}: {cause}, expected piece {}", self.rank, self.peer, piece.0))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Tick<'id> {
    Main(u64),
    Back(u64),
    Write(u64, Inbox<'id>),
}

pub(super) enum State<'id> {
    OnCard(Tick<'id>),
    Waiting { inbox: Inbox<'id>, since: Instant },
    Answered,
}

impl State<'_> {
    /// Where the report lies that this thread has to take, or will lie.
    pub(super) fn mailbox(&self) -> Option<usize> {
        let (Self::OnCard(Tick::Write(_, inbox)) | Self::Waiting { inbox, .. }) = self else { return None };
        Some(match inbox.kind {
            BoxKind::Single(mail) => std::ptr::from_ref(mail).addr(),
            BoxKind::Multi(mail, ..) => std::ptr::from_ref(mail).addr(),
        })
    }

    /// Observe every local tick, even when an older receipt is missing.
    /// Check the immutable pocket before looking at the partner's mail.
    pub(super) fn observe(&mut self, main: u64, back: u64, check: impl FnOnce() -> Done) -> Done {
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
    pub(super) fn ready(&mut self, piece: PieceNo, put: impl FnOnce(&[u8])) -> Done<bool> {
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

/// Whether two of the reports that a thread still has to take come into one mailbox. Then the last board's card waits with the second until the thread has taken the first, and the
/// thread of that card may stand in the driver, which takes 1,024 launches ahead of a card. In a pass of a prompt every thread waits for the one of the last board, and takes
/// nothing meanwhile. So no pass goes to the card before the first of the two is taken.
pub fn doubled<T: PartialEq>(mailboxes: impl Iterator<Item = T> + Clone) -> bool {
    mailboxes.clone().enumerate().any(|(n, one)| mailboxes.clone().skip(n + 1).any(|other| other == one))
}

/// Observe every entry in `line` (so each completed write starts its receipt clock at once),
/// and call `leave` only in line sequence once every entry before it has left the card.
pub fn walk<'a, T: 'a, E>(
    line: impl IntoIterator<Item = &'a mut T>,
    main: u64,
    back: u64,
    mut observe: impl FnMut(&mut T, u64, u64) -> Result<(), E>,
    mut on_card: impl FnMut(&T) -> bool,
    mut left: impl FnMut(&mut T) -> &mut bool,
    mut leave: impl FnMut(&T) -> Result<(), E>,
) -> Result<(), E> {
    let mut in_order = true;
    for one in line {
        observe(one, main, back)?;
        if on_card(one) {
            in_order = false;
        } else if in_order && !*left(one) {
            *left(one) = true;
            leave(one)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
