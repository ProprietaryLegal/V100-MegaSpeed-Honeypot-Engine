// SPDX-License-Identifier: Apache-2.0
//! A delta, convolution or index tail has one committed input, eight
//! candidate outputs and a saved prompt. All follow the same boundary.
//! With tapes the state layers have one output, that of a pass that reads.
use crate::Sizes;
use model::{Lay, Letter, Spot, Step};
use pack::Crc32c;
use pack::qwen4::{SHARD_BYTES, SHARDS, TABLE};
use std::{fs::File, os::unix::fs::FileExt, path::Path, sync::Mutex};
use units::{ChatNo, Pos, Word};

#[derive(Clone, Copy, Debug)]
pub struct Track {
    pub before: Spot,
    pub after: Spot,
    pub saved: Spot,
    /// Waypoint bank 0 (stride `before.bytes`, `waypoints` banks).
    waypoint: Spot,
    /// What the rows of a written round do to it stands in a tape.
    taped: bool,
}

impl Track {
    pub fn new(lay: &mut Lay, tracks: &mut Vec<Self>, chats: u8, waypoints: u8, bytes: u64) -> Self {
        Self::layers(lay, tracks, chats, waypoints, bytes, 1, false)[0]
    }

    /// Of several layers: all inputs come first, then all outputs, then all that is saved, then all waypoints;
    /// in each, a layer has all slots (or waypoint banks) one behind the other, so that one launch finds the chats it wants.
    /// The track is that of slot 0.
    pub fn layers(lay: &mut Lay, tracks: &mut Vec<Self>, chats: u8, waypoints: u8, bytes: u64, layers: u64, taped: bool) -> Vec<Self> {
        let (each, behind) = (u64::from(chats) * bytes, if taped { 1 } else { 8 });
        let wp_each = u64::from(waypoints) * bytes;
        let slot_total = (2 + behind) * layers * each;
        let all = lay.take(slot_total + layers * wp_each);
        let track = |i: u64| Self {
            before: all.part(i * each, bytes),
            after: all.part((layers + behind * i) * each, behind * bytes),
            saved: all.part(((1 + behind) * layers + i) * each, bytes),
            waypoint: all.part(slot_total + i * wp_each, if waypoints > 0 { bytes } else { 0 }),
            taped,
        };
        let layers: Vec<_> = (0..layers).map(track).collect();
        tracks.extend(&layers);
        layers
    }

    pub fn at(self, slot: usize) -> Self {
        let shift = |spot: Spot| Spot { at: spot.at + slot as u64 * spot.bytes, ..spot };
        Self { before: shift(self.before), after: shift(self.after), saved: shift(self.saved), ..self }
    }

    pub fn waypoint(self, bank: usize) -> Spot {
        assert_eq!(self.waypoint.bytes, self.before.bytes, "waypoint bank unavailable");
        Spot { at: self.waypoint.at + bank as u64 * self.before.bytes, ..self.waypoint }
    }

    fn row(self, row: usize) -> Spot {
        self.after.part(if self.taped { 0 } else { row as u64 * self.before.bytes }, self.before.bytes)
    }

    pub fn is_taped(self) -> bool {
        self.taped
    }

    pub fn save(self, rows: usize) -> Step {
        Step::Copy { to: self.saved, from: self.row(if rows > 8 { 0 } else { rows - 1 }) }
    }

    pub fn copy_before_to_saved(self) -> Step {
        Step::Copy { to: self.saved, from: self.before }
    }

    pub fn copy_saved_to_waypoint(self, bank: usize) -> Step {
        Step::Copy { to: self.waypoint(bank), from: self.saved }
    }

    pub fn save_waypoint(self, bank: usize, rows: usize) -> Step {
        Step::Copy { to: self.waypoint(bank), from: self.row(if rows > 8 { 0 } else { rows - 1 }) }
    }

    pub fn load_waypoint(self, bank: usize, letter: &mut Letter) {
        letter.copy(self.before, self.waypoint(bank));
    }

    pub fn fork(self, writer: Self, letter: &mut Letter) {
        letter.copy(self.before, writer.saved);
    }

    pub fn restore(self, source: Boundary, zero: Spot, letter: &mut Letter) {
        let from = match source {
            Boundary::Incoming => return,
            Boundary::Empty => zero.part(0, self.before.bytes),
            Boundary::Saved => self.saved,
            Boundary::Row(row) => self.row(row),
            Boundary::Taped { rows, .. } if rows == 0 || self.taped => return,
            Boundary::Taped { rows, .. } => self.row(rows - 1),
        };
        letter.copy(self.before, from);
    }
}

#[derive(Clone, Copy)]
pub enum Boundary {
    Empty,
    Incoming,
    Saved,
    Row(usize),
    /// So many rows of the last round stay. The state layers find in this tape what these do to them.
    Taped { rows: usize, tape: u8 },
}

impl Boundary {
    /// The word a state layer begins with (kernels/links/qwen_delta.cuh), and the tape for the rows of the round that comes.
    pub fn pending(self) -> (i32, u8) {
        match self {
            Self::Taped { rows, tape } => (rows as i32 + 16 * i32::from(tape), 1 - tape),
            _ => (32 + 16, 0),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Context([u32; 2]);

impl Context {
    pub fn empty(eos: u32) -> Self {
        Self([eos; 2])
    }

    pub fn indices(self, word: Word, sizes: &Sizes) -> [usize; 16] {
        let [a, b, c] = sizes.multipliers;
        let pair = (i64::from(word.0) * a) ^ (i64::from(self.0[0]) * b);
        let triple = pair ^ (i64::from(self.0[1]) * c);
        std::array::from_fn(|i| {
            let hash = if i < 8 { pair } else { triple };
            (sizes.offsets[i] + hash % sizes.moduli[i]) as usize
        })
    }

    pub fn push(self, word: Word, eos: u32) -> Self {
        if word.0 == eos { Self::empty(eos) } else { Self([word.0, self.0[0]]) }
    }
}

pub struct Lexicon(Vec<u8>);

/// So many read the table together. A drive gives one reader, who waits for every piece, a tenth of what it has: MEASURED, 2026-12-29, a file that was not in memory
/// came at 190 MB a second and held a start up for 105 s.
const READERS: usize = 16;

/// A file of equal shards, each with its own checksum, into memory. The first error ends the reading.
fn read_shards(file: &File, table: &mut [u8], checksums: &[u32]) -> Result<(), String> {
    let crc = Crc32c::new().map_err(|e| e.to_string())?;
    let bytes = table.len() / checksums.len();
    let left = Mutex::new(table.chunks_exact_mut(bytes).zip(checksums).enumerate());
    let read = || loop {
        let Some((i, (shard, &want))) = left.lock().unwrap().next() else { return Ok(()) };
        let done = match file.read_exact_at(shard, (i * bytes) as u64) {
            Ok(()) if crc.checksum(shard) == want => continue,
            Ok(()) => format!("{TABLE} shard {i} failed CRC-32C"),
            Err(e) => format!("{TABLE} shard {i}: {e}"),
        };
        left.lock().unwrap().by_ref().for_each(drop);
        return Err(done);
    };
    std::thread::scope(|s| {
        let readers: Vec<_> = (0..READERS).map(|_| s.spawn(read)).collect();
        readers.into_iter().try_for_each(|reader| reader.join().expect("a reader of the table"))
    })
}

impl Lexicon {
    #[cfg(test)]
    pub(crate) fn zero(entries: usize) -> Self {
        Self(vec![0; entries * 128])
    }

    pub fn open(folder: &Path, sizes: &Sizes) -> Result<Self, String> {
        let file = File::open(folder.join(TABLE)).map_err(|e| format!("{TABLE}: {e}"))?;
        let bytes = SHARD_BYTES * SHARDS;
        if file.metadata().map_err(|e| e.to_string())?.len() != bytes as u64 {
            return Err(format!("expected {bytes} bytes in {TABLE}"));
        }
        let mut table = vec![0; bytes];
        read_shards(&file, &mut table, &sizes.checksums)?;
        Ok(Self(table))
    }

    pub fn gather(&self, indices: [usize; 16], row: &mut [u8]) {
        for (part, index) in row.as_chunks_mut::<128>().0.iter_mut().zip(indices) {
            part.copy_from_slice(&self.0[index * 128..][..128]);
        }
    }
}

pub struct Recent {
    pub chat: ChatNo,
    pub from: Pos,
    pub incoming: Context,
    pub rows: usize,
    pub tails: [Context; 8],
    /// Where a written round left what its rows do to the state layers.
    pub tape: Option<u8>,
}

#[derive(Default)]
pub struct Slot {
    pub(crate) positions: crate::positions::Positions,
    pub recent: Option<Recent>,
    pub saved: Option<(Pos, Context)>,
    pub pages: layers::Held,
}

impl Slot {
    pub fn resume(&self, at: Pos, copy: bool) -> (Boundary, Context) {
        if copy {
            let (saved, tail) = self.saved.expect("missing Qwen4 prompt snapshot");
            assert_eq!(saved, at, "wrong Qwen4 snapshot");
            return (Boundary::Saved, tail);
        }
        let recent = self.recent.as_ref().expect("Qwen4 slot has not begun");
        // A cancelled order can finish after leave. Its input remains
        // committed and its outputs are all speculative.
        if at == recent.from {
            let boundary = recent.tape.map_or(Boundary::Incoming, |tape| Boundary::Taped { rows: 0, tape });
            return (boundary, recent.incoming);
        }
        let n = at.since(recent.from).0 as usize;
        assert!((1..=recent.rows).contains(&n), "no Qwen4 candidate at {at:?}");
        if let Some(tape) = recent.tape {
            (Boundary::Taped { rows: n, tape }, recent.tails[n - 1])
        } else if recent.rows > 8 {
            assert_eq!(n, recent.rows, "a read pass commits its final boundary");
            (Boundary::Row(0), recent.tails[0])
        } else {
            (Boundary::Row(n - 1), recent.tails[n - 1])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four shards with the checksums that RFC 3720, B.4 gives for them.
    #[test]
    fn many_readers_put_every_shard_in_its_place_and_name_a_bad_one() {
        let sums = [0x8a91_36aa, 0x62a8_ab43, 0x46dd_794e, 0x113f_db5c];
        let good: Vec<u8> = [[0; 32], [255; 32], std::array::from_fn(|i| i as u8), std::array::from_fn(|i| 31 - i as u8)].concat();
        let path = std::env::temp_dir().join(format!("table-{}", std::process::id()));
        let read = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            let mut table = vec![7; 128];
            read_shards(&File::open(&path).unwrap(), &mut table, &sums).map(|()| table)
        };
        assert_eq!(read(&good), Ok(good.clone()));
        let mut bad = good.clone();
        bad[2 * 32 + 5] ^= 1;
        assert_eq!(read(&bad), Err(format!("{TABLE} shard 2 failed CRC-32C")));
        assert!(read(&good[..127]).unwrap_err().starts_with(&format!("{TABLE} shard 3: ")));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn leave_during_write_keeps_the_input() {
        // 162 prompt tokens plus fourteen HF tokens. The next input is
        // token 3641. It is ordered, but leave precedes its completion.
        let before = Context([264, 599]);
        let after = before.push(Word(3641), 248044);
        let slot = Slot {
            recent: Some(Recent { chat: ChatNo(1), from: Pos(176), incoming: before, rows: 1, tails: [after; 8], tape: None }),
            ..Slot::default()
        };
        let (source, tail) = slot.resume(Pos(176), false);
        assert_eq!(tail.0, before.0);
        let mut tracks = Vec::new();
        let mut lay = Lay::default();
        let zero = lay.take(3 * 128 * 2);
        let track = Track::new(&mut lay, &mut tracks, 1, 1, zero.bytes);
        let mut letter = Letter::new(&mut []);
        track.restore(source, zero, &mut letter);
        assert!(letter.copies().is_empty(), "the input is already in place");
    }

    #[test]
    fn saved_short_prompt_keeps_tape_so_replay_and_continue_both_work() {
        let before = Context([264, 599]);
        let after = before.push(Word(3641), 248044);
        let slot = Slot {
            recent: Some(Recent { chat: ChatNo(1), from: Pos(176), incoming: before, rows: 4, tails: [after; 8], tape: Some(1) }),
            saved: Some((Pos(180), after)),
            ..Slot::default()
        };
        let mut tracks = Vec::new();
        let mut lay = Lay::default();
        let zero = lay.take(3 * 128 * 2);
        let taped = Track::layers(&mut lay, &mut tracks, 1, 1, zero.bytes, 1, true)[0];
        let untaped = Track::new(&mut lay, &mut tracks, 1, 1, zero.bytes);

        // Replay at `from` keeps `before` untouched and discards tape 1 (rows = 0).
        let (replay, tail) = slot.resume(Pos(176), false);
        assert_eq!(tail.0, before.0);
        assert_eq!(replay.pending(), (16, 0));
        let mut letter = Letter::new(&mut []);
        taped.restore(replay, zero, &mut letter);
        untaped.restore(replay, zero, &mut letter);
        assert!(letter.copies().is_empty());

        // Continue at `from + rows` applies tape 1 to `before` and restores untaped row 3.
        let (cont, tail) = slot.resume(Pos(180), false);
        assert_eq!(tail.0, after.0);
        assert_eq!(cont.pending(), (4 + 16, 0));
        taped.restore(cont, zero, &mut letter);
        assert!(letter.copies().is_empty());
        untaped.restore(cont, zero, &mut letter);
        assert_eq!(letter.copies(), &[(untaped.before, untaped.after.part(3 * zero.bytes, zero.bytes))]);

        // Saved snapshot resume copies `saved` into `before` with fresh pending.
        let (saved, tail) = slot.resume(Pos(180), true);
        assert_eq!(tail.0, after.0);
        assert_eq!(saved.pending(), (48, 0));
        let mut letter = Letter::new(&mut []);
        taped.restore(saved, zero, &mut letter);
        assert_eq!(letter.copies(), &[(taped.before, taped.saved)]);
    }
}
