// SPDX-License-Identifier: Apache-2.0
//! One read-only Engram table pair per process. Only requested rows enter a letter.
use crate::held::Held;
use crate::shelf::{Bell, Shelf, Wanted};
use crate::sight::{self, FILLER};
use pack::{
    Crc32c,
    deepseek::{TABLES, VOCAB},
    safetensors::{Checkpoint, Dtype, Extent, Shard},
};
use std::{
    fs::{self, File},
    io,
    path::Path,
    sync::{Arc, Mutex},
};
use units::{LastRow, Word};

#[path = "drive.rs"]
mod drive;
#[path = "room.rs"]
mod room;
pub use room::EngramChoice;

/// Verify that this host can run `--engram drive` by trying io_uring_setup and one direct read of each shard.
pub fn probe_drive(dir: Option<&Path>) -> Result<(), String> {
    crate::held::ring::Ring::new().map(drop).map_err(|e| e.to_string())?;
    if let Some(dir) = dir {
        for shard in [47, 48] {
            drive::probe_direct(&dir.join(shard_name(shard))).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Engram {
    #[default]
    Memory,
    Drive,
}

fn shard_name(shard: usize) -> String {
    format!("model-{shard:05}-of-00048.safetensors")
}

#[cfg(test)]
#[path = "drive_test.rs"]
mod drive_test;

const PRIMES: [[usize; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189, 16000207, 16000211, 16000253, 16000277,
        16000289, 16000307, 16000321, 16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667, 16000669, 16000693, 16000697, 16000711,
        16000729, 16000759, 16000769, 16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];
const MUL: [[u64; 4]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

/// Bytes of a row: its codes, then its scales.
const CODES: usize = 256;
const SCALES: usize = 8;
const ROW: usize = CODES + SCALES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Table {
    BeforeOne,
    BeforeFourteen,
}
impl Table {
    fn index(self) -> usize {
        match self {
            Self::BeforeOne => 0,
            Self::BeforeFourteen => 1,
        }
    }
    fn name(self, tail: &str) -> String {
        match self {
            Self::BeforeOne => format!("layers.1.engram.embed.{tail}"),
            Self::BeforeFourteen => format!("layers.14.engram.embed.{tail}"),
        }
    }
    /// Its codes and its scales, row by row.
    fn check(self, [codes, scales]: [&Extent; 2]) -> io::Result<()> {
        let rows = TABLES[self.index()];
        let right = codes.shape == [rows, CODES] && codes.dtype == Dtype::E4M3 && scales.shape == [rows, SCALES] && scales.dtype == Dtype::E8M0;
        if right { Ok(()) } else { Err(bad("wrong Engram matrix")) }
    }
}

pub struct Lexicon {
    map: Vec<u32>,
    rows: Rows,
    shelf: Shelf,
    /// For the helpers, once they are there.
    bell: Bell,
}

fn bad(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

/// The packer took one sum for so much of a shard.
const PIECE: usize = 64 << 20;

/// So many read at a time. Two shards are 203 GB. From an NVMe drive, MEASURED 2026-12-29 while the packer wrote to it: one reader 0.1 GB/s, 32 to 48 of them
/// 1.3 to 2.9; from the page cache one reader 2.5.
const READERS: usize = 32;

/// Both shards, in memory for good, each piece against its sum in the head, in the packer's order: piece after piece of the first shard, then of the second.
fn load(host: &Path, sums: &[u32], piece: usize, crc: Crc32c) -> io::Result<[Held; 2]> {
    let open = |shard| Held::map(&File::open(host.join(shard_name(shard)))?);
    let shards = [open(47)?, open(48)?];
    shards.iter().try_for_each(Held::stay)?;
    let pieces: Vec<_> = [47, 48].into_iter().zip(&shards).flat_map(|(shard, held)| (0..held.len()).step_by(piece).map(move |at| (shard, held, at))).collect();
    if pieces.len() != sums.len() {
        return Err(bad(format!("{} Engram CRCs for {} pieces", sums.len(), pieces.len())));
    }
    let readers = READERS.min(pieces.len());
    let work = Mutex::new(pieces.into_iter().zip(sums));
    let read = || {
        loop {
            let Some(((shard, held, at), sum)) = work.lock().expect("no reader panics").next() else { return Ok(()) };
            if crc.checksum(&held[at..held.len().min(at + piece)]) != *sum {
                // nothing is left for the others
                work.lock().expect("no reader panics").by_ref().for_each(drop);
                return Err(bad(format!("Engram shard {shard} CRC mismatch at {at}")));
            }
        }
    };
    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..readers).map(|_| scope.spawn(read)).collect();
        readers.into_iter().try_for_each(|reader| reader.join().expect("no reader panics"))
    })?;
    drop(work);
    Ok(shards)
}

/// Where a table's rows lie in its shard.
struct Place {
    shard: usize,
    codes: usize,
    scales: usize,
}

enum Rows {
    Drive(Box<drive::Drive>),
    /// A checkpoint's own files, for checks on the processor: a row takes as long as the drive likes.
    Files(Checkpoint),
    /// Both shards in the machine's memory for good. A round asks for 288 rows from anywhere in them while the next board already waits, a few seconds at most: a row
    /// that the system has pushed out waits for the drive.
    Memory { shards: [Held; 2], places: [Place; 2] },
}

/// The compressed vocabulary: every new id is the next number.
fn words(raw: &[u8]) -> io::Result<Vec<u32>> {
    let map: Vec<_> = raw.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
    if raw.len() != 4 * VOCAB || map[2] != 2 {
        return Err(bad("wrong compressed vocabulary or pad"));
    }
    let mut next = 0;
    for &n in &map {
        if n > next {
            return Err(bad("Engram map skips a new id"));
        }
        next += u32::from(n == next);
    }
    if next != 99092 {
        return Err(bad("wrong number of compressed ids"));
    }
    Ok(map)
}

impl Lexicon {
    /// Check a built pack before sharing the two tables among the first four ranks.
    pub fn open(dir: &Path, config: &json::Object) -> io::Result<Self> {
        Self::open_at(dir, config, Engram::Memory, &dir.join("engram"), LastRow::default())
    }

    /// `row` hears of the rows that come from a drive.
    pub fn open_at(dir: &Path, config: &json::Object, mode: Engram, tables: &Path, row: LastRow) -> io::Result<Self> {
        let map_path = dir.join("token-map.bin");
        let map = fs::read(&map_path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e} (keep token-map.bin in the pack folder)", map_path.display())))?;
        let crc = Crc32c::new()?;
        let cfg = json::Value::Object(config.clone());
        let field = |name| cfg.at("head").field(name).map_err(bad);
        if field("map_crc32c")?.whole::<u32>().map_err(bad)? != crc.checksum(&map) {
            return Err(bad("Engram map CRC mismatch"));
        }
        let sums = field("host_crc32c")?.list().map_err(bad)?.into_iter().map(|sum| sum.whole().map_err(bad)).collect::<io::Result<Vec<u32>>>()?;
        let map = words(&map)?;
        if mode == Engram::Drive {
            let drive = drive::Drive::open(tables, &sums, crc, row)?;
            let lexicon = Self::with(map, Rows::Drive(Box::new(drive)), HELPERS);
            lexicon.shelf.preallocate(24 * ROW, crate::family::PASS as usize);
            return Ok(lexicon);
        }
        let shards = load(tables, &sums, PIECE, crc)?;
        let headers = [Shard::parse(&shards[0])?, Shard::parse(&shards[1])?];
        let place = |table: Table| {
            let of = |tail| headers.iter().enumerate().find_map(|(i, shard)| Some((i, shard.get(&table.name(tail)).ok()?.0))).ok_or_else(|| bad("missing Engram matrix"));
            let ((shard, codes), (other, scales)) = (of("weight")?, of("scale")?);
            table.check([codes, scales])?;
            if shard != other {
                return Err(bad("an Engram table lies in two shards"));
            }
            Ok(Place { shard, codes: codes.offset, scales: scales.offset })
        };
        let places = [place(Table::BeforeOne)?, place(Table::BeforeFourteen)?];
        Ok(Self::with(map, Rows::Memory { shards, places }, HELPERS))
    }
    /// Processor check directly on a checkpoint, before the pack is written.
    pub fn from_source(raw: &[u8], weights: Checkpoint) -> io::Result<Self> {
        for table in [Table::BeforeOne, Table::BeforeFourteen] {
            table.check([weights.get(&table.name("weight"))?.extent, weights.get(&table.name("scale"))?.extent])?;
        }
        Ok(Self::with(words(raw)?, Rows::Files(weights), 0))
    }
    fn with(map: Vec<u32>, rows: Rows, helpers: usize) -> Self {
        let (shelf, bell) = Shelf::new(helpers);
        Self { map, rows, shelf, bell }
    }
    /// The threads that gather a prompt's rows. They wait for the next job for as long as anybody has these tables.
    pub(crate) fn staffed(self) -> io::Result<Arc<Self>> {
        let tables = Arc::new(self);
        for _ in 0..HELPERS {
            let (bell, tables) = (tables.bell.clone(), Arc::downgrade(&tables));
            std::thread::Builder::new().name("host rows".into()).spawn(move || {
                while let Some(job) = bell.wait()
                    && let Some(tables) = tables.upgrade()
                {
                    job.help(&|of, words, into| tables.piece(of, words, into));
                }
            })?;
        }
        Ok(tables)
    }
    /// Oldest to newest, pad missing rows with token 2.
    pub fn hashes(&self, table: Table, words: [Word; 4]) -> [usize; 24] {
        hashes(&self.map, table, words)
    }
    /// The 24 rows of each word, `past` being the three words in front of the first. A picture's row gets zeros, and the words behind it do not look back over it.
    pub fn gather(&self, table: Table, past: [Word; 3], words: &[Word], into: &mut [u8]) -> io::Result<()> {
        if into.len() != words.len() * 24 * ROW || !past.iter().chain(words).all(|&w| sight::text(w) || sight::row(w)) {
            return Err(bad("bad Engram letter length or text id"));
        }
        let mut past = past.map(said);
        match &self.rows {
            Rows::Drive(drive) => drive.gather(&self.map, table, past, words, into)?,
            Rows::Memory { shards, places } => {
                let Place { shard, codes, scales } = places[table.index()];
                let whole: &[u8] = &shards[shard];
                self.take(table, past, words, into, [&whole[codes..], &whole[scales..]]);
            }
            Rows::Files(weights) => {
                for (&word, to) in words.iter().zip(into.chunks_mut(24 * ROW)) {
                    let Some(keys) = needs(&self.map, table, &mut past, word) else {
                        to.fill(0);
                        continue;
                    };
                    for (k, to) in keys.into_iter().zip(to.chunks_mut(ROW)) {
                        let (codes, scales) = to.split_at_mut(CODES);
                        weights.get(&table.name("weight"))?.read_at(k * CODES, codes)?;
                        weights.get(&table.name("scale"))?.read_at(k * SCALES, scales)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn piece(&self, of: &Wanted, words: std::ops::Range<usize>, into: &mut [u8]) {
        self.gather(of.table, of.past(words.start), &of.words[words], into).expect("Engram read failed");
    }

    /// The rows for a prompt's pass. The four cards that ask for the same ones share the work.
    pub fn rows(&self, of: &Wanted, into: &mut [u8]) {
        self.shelf.take(of, 24 * ROW, &|of, words, into| self.piece(of, words, into), into);
    }

    /// From so many words on the four cards share the work of gathering their rows. In memory a few words' rows are there sooner than a helper is awake; a drive
    /// reads none of them twice. Its shared answer for a round of writing has up to six words.
    pub fn shared_from(&self) -> usize {
        match self.rows {
            Rows::Drive(_) => drive::WRITE + 1,
            _ => 256,
        }
    }

    /// A later order needs these rows: the helpers gather them from now on, and nobody waits.
    pub fn ahead(&self, of: &Wanted) {
        self.shelf.job(of, 24 * ROW);
    }

    /// The rows lie anywhere in 100 GB, so each is a wait for the memory, and for the page's own place before it. Asked for `TOGETHER`, the waits pass beside each other.
    fn take(&self, table: Table, mut past: [Word; 3], words: &[Word], into: &mut [u8], [codes, scales]: [&[u8]; 2]) {
        for (words, into) in words.chunks(TOGETHER).zip(into.chunks_mut(TOGETHER * 24 * ROW)) {
            let mut keys = [None; TOGETHER];
            for (&word, keys) in words.iter().zip(&mut keys) {
                *keys = needs(&self.map, table, &mut past, word);
                for &k in keys.iter().flatten() {
                    ask(&codes[k * CODES..][..CODES]);
                    ask(&scales[k * SCALES..][..SCALES]);
                }
            }
            for (to, keys) in into.chunks_mut(24 * ROW).zip(&keys) {
                let Some(keys) = keys else {
                    to.fill(0);
                    continue;
                };
                for (to, &k) in to.chunks_mut(ROW).zip(keys) {
                    let (own, scale) = to.split_at_mut(CODES);
                    own.copy_from_slice(&codes[k * CODES..][..CODES]);
                    scale.copy_from_slice(&scales[k * SCALES..][..SCALES]);
                }
            }
        }
    }
}

/// Words whose rows are asked for at once: 24 rows each, all of them in the first cache.
const TOGETHER: usize = 4;
/// Threads that gather a prompt's rows, beside those of the four cards that wait for them.
const HELPERS: usize = 8;

/// The rows of a table for the last of four words, oldest first.
fn hashes(map: &[u32], table: Table, words: [Word; 4]) -> [usize; 24] {
    let l = table.index();
    let mut hash = 0;
    let mut offset = 0;
    let mut out = [0; 24];
    for (j, w) in words.iter().rev().enumerate() {
        hash ^= u64::from(map[w.0 as usize]) * MUL[l][j];
        if j > 0 {
            for h in 0..8 {
                let k = (j - 1) * 8 + h;
                let p = PRIMES[l][k];
                out[k] = offset + (hash % p as u64) as usize;
                offset += p;
            }
        }
    }
    out
}

/// What a word is to those behind it that look back.
fn said(word: Word) -> Word {
    if sight::row(word) { FILLER } else { word }
}

/// The rows of a table that a word needs, none for a picture's row. `past`, the three words in front of it as they are said, goes on by one.
fn needs(map: &[u32], table: Table, past: &mut [Word; 3], word: Word) -> Option<[usize; 24]> {
    let [a, b, c] = *past;
    *past = [b, c, said(word)];
    (!sight::row(word)).then(|| hashes(map, table, [a, b, c, word]))
}

/// Brings bytes near the processor without waiting for them.
fn ask(bytes: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    for line in bytes.chunks(64) {
        // SAFETY: asks for an address of our own slice and reads nothing.
        unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(line.as_ptr().cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = bytes;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The check value of CRC-32C: the sum of the nine digits "123456789".
    const NINE: u32 = 0xE306_9283;

    #[test]
    fn every_piece_of_both_shards_has_its_sum() {
        let host = std::env::temp_dir().join(format!("honeypot-engram-{}", std::process::id()));
        fs::create_dir_all(&host).unwrap();
        let write = |shard: u32, bytes: &[u8]| fs::write(host.join(format!("model-{shard:05}-of-00048.safetensors")), bytes).unwrap();
        let crc = Crc32c::new().unwrap();
        let said = |sums: &[u32]| load(&host, sums, 9, crc).map(|shards| shards.map(|held| held.to_vec())).map_err(|why| why.to_string());
        // three pieces of nine and one of a single zero byte, whose sum is 0x527D5351
        write(47, b"123456789123456789");
        write(48, b"123456789\0");
        assert_eq!(said(&[NINE, NINE, NINE, 0x527D_5351]), Ok([b"123456789123456789".to_vec(), b"123456789\0".to_vec()]));
        // a sum too few, a sum too many, sums in another order
        assert_eq!(said(&[NINE; 3]), Err("3 Engram CRCs for 4 pieces".into()));
        assert_eq!(said(&[NINE; 5]), Err("5 Engram CRCs for 4 pieces".into()));
        assert_eq!(said(&[NINE, NINE, 0x527D_5351, NINE]).unwrap_err().split(" at ").next(), Some("Engram shard 48 CRC mismatch"));
        // one bit in the last piece, one in the second
        write(48, b"123456789\x01");
        assert_eq!(said(&[NINE, NINE, NINE, 0x527D_5351]), Err("Engram shard 48 CRC mismatch at 9".into()));
        write(48, b"123456789\0");
        write(47, b"123456789123456788");
        assert_eq!(said(&[NINE, NINE, NINE, 0x527D_5351]), Err("Engram shard 47 CRC mismatch at 9".into()));
        fs::remove_dir_all(&host).unwrap();
    }

    #[test]
    fn missing_token_map_names_path() {
        let empty = std::env::temp_dir().join(format!("honeypot-nomap-{}", std::process::id()));
        let _ = fs::remove_dir_all(&empty);
        fs::create_dir_all(&empty).unwrap();
        let err = Lexicon::open_at(&empty, &json::Object::default(), Engram::Drive, &empty, LastRow::default())
            .err()
            .expect("missing token-map.bin must fail")
            .to_string();
        let _ = fs::remove_dir_all(&empty);
        assert!(err.contains("token-map.bin"), "{err}");
    }

    /// What the maker's own code takes from the tables around a picture: tests/look_back.py has printed it, with the same vocabulary as here.
    #[test]
    fn no_text_looks_back_over_a_picture() {
        use desk::pictures::{Id, Saved};
        let map: Vec<u32> = (0..VOCAB as u32).map(|i| i % 99092).collect();
        // three words, a picture of four rows, five words
        let picture = (0..4).map(|row| Saved::Cell(Id([7; 32]), row).word().unwrap());
        let words: Vec<_> = [2581, 270, 9637].map(Word).into_iter().chain(picture).chain([201, 5891, 344, 270, 8].map(Word)).collect();
        // of the eight keys behind one, two and three words back the first, in both tables
        let taken = [
            (0, [[1985858, 138812037, 271185807], [9601049, 141697162, 264566028]]),
            (1, [[6221333, 130788307, 262409842], [9448872, 128172097, 268697201]]),
            (2, [[3326535, 143429287, 259380839], [5004911, 143432528, 268046275]]),
            (7, [[695683, 133423227, 264366389], [6858830, 136953476, 265501084]]),
            (8, [[12873386, 131132692, 269045991], [3417850, 137995135, 265321010]]),
            (9, [[11304102, 131113409, 269805422], [14962252, 136091966, 271891833]]),
            (10, [[5194922, 140218377, 267257596], [14790008, 141911164, 270470103]]),
            (11, [[8818993, 139719489, 258525881], [8249568, 134206090, 271125472]]),
        ];
        for (n, table) in [Table::BeforeOne, Table::BeforeFourteen].into_iter().enumerate() {
            // read in one piece, and in two: cut in the picture, right behind it and behind the first word after it
            for cut in [12, 5, 7, 8] {
                let mut found = vec![];
                for part in [0..cut, cut..12] {
                    let of = Wanted { table, words: words.clone().into(), from: part.start, rows: part.len() };
                    let mut past = of.past(part.start).map(said);
                    found.extend(words[part].iter().map(|&word| needs(&map, table, &mut past, word)));
                }
                let first: Vec<_> = found.iter().enumerate().filter_map(|(at, keys)| keys.map(|k| (at, [k[0], k[8], k[16]]))).collect();
                assert_eq!(first, taken.map(|(at, both)| (at, both[n])), "{table:?}, cut at {cut}");
            }
        }
    }

    /// On a pack's own tables (HONEYPOT_PACK) and a text that reaches all over them: the bytes are those of one row after the other, with one word, with a few, with a prompt's, and it says how
    /// long both took. The pack's sums are not looked at.
    #[test]
    #[ignore = "needs HONEYPOT_PACK, a twelve-card pack, and 203 GB of memory"]
    fn rows_taken_together_are_the_same() {
        let dir = std::path::PathBuf::from(std::env::var("HONEYPOT_PACK").expect("HONEYPOT_PACK"));
        let map = words(&fs::read(dir.join("token-map.bin")).unwrap()).unwrap();
        let open = |n: u32| Held::map(&File::open(dir.join(format!("engram/model-{n:05}-of-00048.safetensors"))).unwrap()).unwrap();
        let shards = [open(47), open(48)];
        let place = |table: Table| {
            let of = |tail| shards.iter().enumerate().find_map(|(i, held)| Some((i, Shard::parse(held).unwrap().get(&table.name(tail)).ok()?.0.offset))).unwrap();
            let ((shard, codes), (_, scales)) = (of("weight"), of("scale"));
            Place { shard, codes, scales }
        };
        let places = [place(Table::BeforeOne), place(Table::BeforeFourteen)];
        let lexicon = Lexicon::with(map, Rows::Memory { shards, places }, 0);
        let Rows::Memory { shards, places } = &lexicon.rows else { unreachable!() };
        let text = |from: u32, n: u32| (from..from + n).map(|i| Word(i.wrapping_mul(7919) % 129_000)).collect::<Vec<_>>();
        let line = |table: Table, past: [Word; 3], words: &[Word], to: &mut [u8]| {
            let (mut past, wide) = (past, &places[table.index()]);
            for (&word, to) in words.iter().zip(to.chunks_mut(24 * ROW)) {
                for (k, to) in lexicon.hashes(table, [past[0], past[1], past[2], word]).into_iter().zip(to.chunks_mut(ROW)) {
                    to[..CODES].copy_from_slice(&shards[wide.shard][wide.codes + k * CODES..][..CODES]);
                    to[CODES..].copy_from_slice(&shards[wide.shard][wide.scales + k * SCALES..][..SCALES]);
                }
                past = [past[1], past[2], word];
            }
        };
        // Texts of n words, each at a place of its own. The first lap finds their pages; the times are those of the second: a server holds its tables locked, so it never looks for a page.
        for (n, texts) in [(1, 600), (6, 300), (300, 20), (1023, 6), (4092, 4)] {
            for table in [Table::BeforeOne, Table::BeforeFourteen] {
                let (mut one, mut many) = (vec![0; n as usize * 24 * ROW], vec![1; n as usize * 24 * ROW]);
                let mut took = [std::time::Duration::ZERO; 2];
                for lap in 0..2 {
                    for i in 0..texts {
                        // the same number of rows for both ways, never the same ones: those just read lie in the caches
                        let of = |side: u32| (text(100_000 * n + (2 * i + side) * n - 3, 3).try_into().unwrap(), text(100_000 * n + (2 * i + side) * n, n));
                        let [(before, words), (apart_before, apart)]: [([Word; 3], Vec<Word>); 2] = [of(0), of(1)];
                        let mut together = || {
                            let began = std::time::Instant::now();
                            lexicon.gather(table, before, &words, &mut many).unwrap();
                            took[0] += began.elapsed() * lap;
                        };
                        if i % 2 == 0 {
                            together();
                        }
                        let began = std::time::Instant::now();
                        line(table, apart_before, &apart, &mut one);
                        let alone = began.elapsed() * lap;
                        if i % 2 == 1 {
                            together();
                        }
                        took[1] += alone;
                        line(table, before, &words, &mut one);
                        assert!(one == many, "{table:?}: text {i} of {n} words");
                    }
                }
                println!("{table:?}, {n} words: together {:?}, one after the other {:?}", took[0] / texts, took[1] / texts);
            }
        }
    }
}
