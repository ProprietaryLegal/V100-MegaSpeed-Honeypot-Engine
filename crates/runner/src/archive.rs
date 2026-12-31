// SPDX-License-Identifier: Apache-2.0
//! The last orderly checkpoint. No file reads while serving.
use super::*;
use desk::{HostPage, SavedStart, pictures};
use pack::Crc32c;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
const FILE: &str = "honeypot.pages";
const TEMP: &str = "honeypot.partial";
const MAGIC: &[u8] = b"HPKV0001";
const LIMIT: usize = 64 << 20;

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
fn put(w: &mut impl Write, b: &[u8], crc: Crc32c) -> io::Result<()> {
    w.write_all(&crc.checksum(b).to_le_bytes())?;
    w.write_all(b)
}
fn get(r: &mut impl Read, b: &mut [u8], crc: Crc32c) -> io::Result<()> {
    let mut check = [0; 4];
    r.read_exact(&mut check)?;
    r.read_exact(b)?;
    if crc.checksum(b) != u32::from_le_bytes(check) {
        return Err(bad("chat checkpoint CRC32C mismatch"));
    }
    Ok(())
}

fn encode(image: &[SavedStart]) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for s in image {
        for n in [s.words.len(), s.common.len(), s.window.len()] {
            bytes.extend((n as u32).to_le_bytes());
        }
        for word in &s.words {
            pictures::Saved::from_word(*word, s.pictures.as_slice()).map_err(bad)?.append(&mut bytes);
        }
        for page in s.common.iter().chain(&s.window) {
            bytes.extend(page.0.to_le_bytes());
        }
    }
    Ok(bytes)
}
fn decode(bytes: &[u8]) -> io::Result<Vec<SavedStart>> {
    let mut words = bytes.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    if !bytes.len().is_multiple_of(4) {
        return Err(bad("misaligned page index"));
    }
    let mut out = vec![];
    while let Some(n) = words.next() {
        let c = words.next().ok_or_else(|| bad("short common count"))? as usize;
        let w = words.next().ok_or_else(|| bad("short window count"))? as usize;
        let n = n as usize;
        if n == 0 || n + c + w > words.len() {
            return Err(bad("bad saved prefix lengths"));
        }
        let mut prefix = Vec::with_capacity(n);
        let mut pictures = pictures::Held::default();
        for _ in 0..n {
            let word = match pictures::Saved::read(&mut words).map_err(bad)? {
                pictures::Saved::Token(w) => w,
                pictures::Saved::Cell(id, i) => {
                    let word = match pictures.as_slice().iter().find(|h| h.id() == id) {
                        Some(h) => h.word(i),
                        None => {
                            let h = pictures::Number::of(id).map_err(bad)?;
                            let word = h.word(i);
                            pictures.insert(h);
                            word
                        }
                    };
                    word.map_err(bad)?
                }
            };
            prefix.push(word);
        }
        if c + w > words.len() { return Err(bad("missing pages after picture digest")); }
        out.push(SavedStart {
            words: prefix,
            pictures,
            common: words.by_ref().take(c).map(HostPage).collect(),
            window: words.by_ref().take(w).map(HostPage).collect(),
        });
    }
    Ok(out)
}

// One copy of each physical host block, even for shared prefixes.
fn live(image: &[SavedStart]) -> [std::collections::BTreeMap<HostPage, Rows>; 2] {
    let mut result = [std::collections::BTreeMap::new(), std::collections::BTreeMap::new()];
    for s in image {
        for (k, list) in [&s.common, &s.window].into_iter().enumerate() {
            for (i, &p) in list.iter().rev().enumerate() {
                let n = if i == 0 { (s.words.len() as u32 - 1) % PAGE + 1 } else { PAGE };
                result[k].insert(p, Rows(n));
            }
        }
    }
    result
}

fn spans(pool_map: &[std::collections::BTreeMap<HostPage, Rows>; 2], layout: &PageLayout, mut visit: impl FnMut(std::ops::Range<usize>) -> io::Result<()>) -> io::Result<()> {
    for (pool, planes) in pool_map.iter().zip(&layout.planes) {
        for plane in planes {
            for (page, n) in pool {
                let start = plane.host + page.0 as usize * PAGE as usize * plane.row;
                visit(start..start + plane.bytes(n.0 as usize))?;
            }
        }
    }
    Ok(())
}

struct Output {
    file: BufWriter<File>,
    seen: Vec<bool>,
}

// Each rank reads the file that supplied its index, at its own offset.
struct Payload<'a> {
    file: &'a File,
    at: u64,
}

impl Read for Payload<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read_at(buf, self.at)?;
        self.at += n as u64;
        Ok(n)
    }
}

pub struct Archive {
    dir: PathBuf,
    lock: File,
    key: Vec<u8>,
    crc: Crc32c,
    prior: Mutex<Vec<SavedStart>>,
    live: [std::collections::BTreeMap<HostPage, Rows>; 2],
    ranges: Vec<Option<(Arc<File>, u64, u64)>>,
    frozen: OnceLock<Vec<SavedStart>>,
    output: Mutex<Option<Output>>,
}

impl Archive {
    pub const INDEX_LIMIT: usize = LIMIT;

    /// Team counts may change. Report other teams' data without unlinking
    /// files belonging to a directory this team does not hold locked.
    pub fn notice_inactive(dir: &Path, teams: usize) -> io::Result<()> {
        if !dir.try_exists()? {
            return Ok(());
        }
        let notice = |path: &Path| -> io::Result<()> {
            for name in [FILE, TEMP] {
                let file = path.join(name);
                if file.try_exists()? {
                    eprintln!("honeypot: leaving unused checkpoint {} from another team layout", file.display());
                }
            }
            Ok(())
        };
        if teams > 1 {
            notice(dir)?;
        }
        for item in fs::read_dir(dir)? {
            let item = item?;
            if item.file_type()?.is_dir()
                && let Some(n) = item.file_name().to_str().and_then(|s| s.strip_prefix("team")?.parse::<usize>().ok())
                && (teams == 1 || n >= teams)
            {
                notice(&item.path())?;
            }
        }
        Ok(())
    }

    pub fn open(dir: &Path, key: Vec<u8>, cards: u8) -> io::Result<Self> {
        fs::DirBuilder::new().mode(0o700).recursive(true).create(dir)?;
        let lock = File::open(dir)?;
        lock.try_lock().map_err(|e| io::Error::other(format!("cannot lock chat directory: {e}")))?;
        let crc = Crc32c::new()?;
        let mut result = Self {
            dir: dir.into(),
            lock,
            key,
            crc,
            prior: Mutex::new(vec![]),
            live: [std::collections::BTreeMap::new(), std::collections::BTreeMap::new()],
            ranges: vec![None; cards as usize],
            frozen: OnceLock::new(),
            output: Mutex::new(None),
        };
        let file = dir.join(FILE);
        let tmp = dir.join(TEMP);
        if tmp.try_exists()? {
            eprintln!("honeypot: removing interrupted checkpoint {}", tmp.display());
            fs::remove_file(tmp)?;
        }
        if !file.try_exists()? {
            return Ok(result);
        }
        let mut f = File::open(&file)?;
        let mut magic = [0; 8];
        f.read_exact(&mut magic)?;
        let mut field = || -> io::Result<Vec<u8>> {
            let mut n = [0; 4];
            get(&mut f, &mut n, crc)?;
            let n = u32::from_le_bytes(n) as usize;
            if n > LIMIT {
                return Err(bad("oversized checkpoint header"));
            }
            let mut data = vec![0; n];
            get(&mut f, &mut data, crc)?;
            Ok(data)
        };
        if magic != MAGIC || field()? != result.key {
            eprintln!("honeypot: removing incompatible checkpoint {}", file.display());
            fs::remove_file(file)?;
            result.lock.sync_all()?;
            return Ok(result);
        }
        let prior = decode(&field()?)?;
        let count = prior.len();
        result.live = live(&prior);
        *result.prior.get_mut().unwrap() = prior;
        let size = f.metadata()?.len();
        let source = Arc::new(f.try_clone()?);
        for _ in 0..cards {
            let mut tag = [0; 9];
            get(&mut f, &mut tag, crc)?;
            let slot = result.ranges.get_mut(tag[0] as usize).ok_or_else(|| bad("unknown checkpoint rank"))?;
            let len = u64::from_le_bytes(tag[1..].try_into().unwrap());
            let at = f.stream_position()?;
            if at > size || len > size - at || slot.replace((source.clone(), at, len)).is_some() {
                return Err(bad("invalid rank extent"));
            }
            f.seek(io::SeekFrom::Start(at + len))?;
        }
        if f.stream_position()? != size {
            return Err(bad("trailing checkpoint bytes"));
        }
        eprintln!("honeypot: restoring {count} saved starts");
        Ok(result)
    }

    /// Takes the restored starts once so the archive does not pin picture numbers while serving.
    pub fn take_starts(&self) -> Vec<SavedStart> {
        std::mem::take(&mut *self.prior.lock().expect("archive starts"))
    }

    /// Keep the newest whole starts that fit the index budget.
    pub fn freeze(&self, mut starts: Vec<SavedStart>) {
        let mut left = LIMIT;
        let keep = starts
            .iter()
            .rev()
            .take_while(|s| {
                let n = 4 * (3 + s.words.len() + s.common.len() + s.window.len())
                    + 32 * s.words.iter().filter(|w| pictures::is_cell(**w)).count();
                if n > left {
                    return false;
                }
                left -= n;
                true
            })
            .count();
        starts.drain(..starts.len() - keep);
        self.frozen.set(starts).expect("checkpoint frozen twice");
    }

    fn read(&self, rank: u8, layout: &PageLayout, bytes: &mut [u8]) -> io::Result<()> {
        let Some((file, at, n)) = &self.ranges[rank as usize] else { return Ok(()) };
        let mut r = BufReader::with_capacity(1 << 20, Payload { file, at: *at }).take(*n);
        spans(&self.live, layout, |range| get(&mut r, &mut bytes[range], self.crc))?;
        if r.limit() != 0 {
            return Err(bad("wrong rank payload length"));
        }
        Ok(())
    }

    fn write(&self, rank: u8, layout: &PageLayout, bytes: &[u8]) -> io::Result<()> {
        let image = self.frozen.get().ok_or_else(|| bad("checkpoint before orderly shutdown"))?;
        let mut out = self.output.lock().unwrap();
        let tmp = self.dir.join(TEMP);
        if out.is_none() {
            let mut file = BufWriter::with_capacity(1 << 20, File::options().write(true).create_new(true).mode(0o600).open(&tmp)?);
            file.write_all(MAGIC)?;
            for field in [&self.key, &encode(image)?] {
                if field.len() > LIMIT {
                    return Err(bad("oversized checkpoint field"));
                }
                put(&mut file, &(field.len() as u32).to_le_bytes(), self.crc)?;
                put(&mut file, field, self.crc)?;
            }
            *out = Some(Output { file, seen: vec![false; self.ranges.len()] });
        }
        let Output { file, seen } = out.as_mut().unwrap();
        if seen[rank as usize] {
            return Err(bad("rank written twice"));
        }
        let pool_map = live(image);
        let mut len = 0u64;
        spans(&pool_map, layout, |r| {
            len += r.len() as u64 + 4;
            Ok(())
        })?;
        let mut tag = [rank; 9];
        tag[1..].copy_from_slice(&len.to_le_bytes());
        put(file, &tag, self.crc)?;
        spans(&pool_map, layout, |range| put(file, &bytes[range], self.crc))?;
        seen[rank as usize] = true;
        if seen.iter().all(|&done| done) {
            file.flush()?;
            file.get_ref().sync_all()?;
            fs::rename(tmp, self.dir.join(FILE))?;
            self.lock.sync_all()?;
            eprintln!("honeypot: saved {} starts", image.len());
        }
        Ok(())
    }
}

impl<P: Part> StoredRunner<'_, '_, P> {
    /// Before the first queue operation, after the desk validated the index.
    pub fn with_archive(mut self, disk: Arc<Archive>) -> Done<Self> {
        // SAFETY: consumes the runner before service starts. No DMA can be pending.
        let bytes = unsafe { self.pinned.bytes() };
        disk.read(self.runner.me.0, &self.layout, bytes).map_err(|e| Fault::refused(e.to_string()))?;
        for (blocks, valid) in self.held.host.iter_mut().zip(&disk.live) {
            for (&p, &n) in valid {
                blocks[p.0 as usize].valid = Some((PieceNo(0), n));
            }
        }
        self.archive = Some(disk);
        Ok(self)
    }

    /// The work is done: what the store holds goes to its file, if it has one, and its memory back to the system.
    pub(super) fn end(self) -> Done {
        if let Some(disk) = &self.archive {
            // SAFETY: dispatch has ended and all three queues have passed their ticks.
            let bytes = unsafe { self.pinned.bytes() };
            disk.write(self.runner.me.0, &self.layout, bytes).map_err(|e| Fault::refused(e.to_string()))?;
        }
        // SAFETY: the same, and this was the last use of it.
        unsafe { self.runner.card.give_back(self.pinned) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::{HostPool, Time};

    #[test]
    fn restart_and_refuse_damage() {
        let dir = std::env::temp_dir().join(format!("hp-starts-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let plan = StorePlan {
            cards: 2,
            common: HostPool { pages: 2, copy: Time(1) },
            window: HostPool { pages: 0, copy: Time(0) },
            setup: Time(1),
        };
        let layout = PageLayout::new(
            plan,
            PagePool { pages: 2, unit: model::PageUnit::Row, planes: vec![Spot { on: On::Here, at: 0, bytes: 32 }] },
            PagePool { pages: 0, unit: model::PageUnit::Row, planes: vec![] },
        )
        .unwrap();
        let open = |key: &str| Archive::open(&dir, key.as_bytes().to_vec(), 2);
        let image = vec![SavedStart { words: vec![desk::Word(1); 15], pictures: Default::default(), common: vec![HostPage(1)], window: vec![] }];
        let disk = open("a").unwrap();
        assert!(open("a").is_err());
        disk.freeze(image.clone());
        disk.write(1, &layout, &[41; 32]).unwrap();
        assert!(!dir.join(FILE).exists());
        disk.write(0, &layout, &[42; 32]).unwrap();
        drop(disk);
        let disk = open("a").unwrap();
        assert_eq!(disk.take_starts(), image);
        let mut bytes = [0; 32];
        disk.read(1, &layout, &mut bytes).unwrap();
        assert_eq!(bytes[16..31], [41; 15]);
        assert_eq!(bytes[31], 0);
        disk.read(0, &layout, &mut bytes).unwrap();
        assert_eq!(bytes[16..31], [42; 15]);
        drop(disk);
        // A write error on the last flush must leave the old index and rows together.
        let disk = open("a").unwrap();
        disk.freeze(image.clone());
        disk.write(0, &layout, &[99; 32]).unwrap();
        let full = File::options().write(true).open("/dev/full").unwrap();
        disk.output.lock().unwrap().as_mut().unwrap().file = BufWriter::new(full);
        assert_eq!(disk.write(1, &layout, &[98; 32]).unwrap_err().kind(), io::ErrorKind::StorageFull);
        drop(disk);
        let disk = open("a").unwrap();
        disk.read(0, &layout, &mut bytes).unwrap();
        assert_eq!(bytes[16..31], [42; 15]);
        drop(disk);
        // Lose a rank in the middle of replacing a valid image.
        let disk = open("a").unwrap();
        disk.freeze(image.clone());
        disk.write(0, &layout, &[99; 32]).unwrap();
        drop(disk);
        assert!(dir.join(TEMP).exists());
        let disk = open("a").unwrap();
        assert!(!dir.join(TEMP).exists());
        disk.read(0, &layout, &mut bytes).unwrap();
        assert_eq!(bytes[16..31], [42; 15]);
        drop(disk);
        let mut file = fs::read(dir.join(FILE)).unwrap();
        for cut in 0..file.len() {
            fs::write(dir.join(FILE), &file[..cut]).unwrap();
            assert!(open("a").is_err(), "accepted {cut} bytes");
        }
        fs::write(dir.join(FILE), [&file[..], &[0]].concat()).unwrap();
        assert!(open("a").is_err());
        fs::write(dir.join(FILE), &file).unwrap();

        // A replacement of the same size has valid checksums of its own.
        // Neither rank may read its rows under the previous chat's index.
        let disk = open("a").unwrap();
        let other = dir.join("other");
        let replacement = Archive::open(&other, b"a".to_vec(), 2).unwrap();
        replacement.freeze(vec![SavedStart { words: vec![desk::Word(2); 15], ..image[0].clone() }]);
        replacement.write(1, &layout, &[51; 32]).unwrap();
        replacement.write(0, &layout, &[52; 32]).unwrap();
        drop(replacement);
        fs::rename(other.join(FILE), dir.join(FILE)).unwrap();
        fs::remove_dir(other).unwrap();
        disk.read(0, &layout, &mut bytes).unwrap();
        assert_eq!(bytes[16..31], [42; 15]);
        drop(disk);
        *file.last_mut().unwrap() ^= 1;
        fs::write(dir.join(FILE), file).unwrap();
        let disk = open("a").unwrap();
        assert!((0..2).any(|rank| disk.read(rank, &layout, &mut bytes).is_err()));
        drop(disk);
        assert!(open("b").unwrap().take_starts().is_empty());
        assert!(!dir.join(FILE).exists());
        fs::remove_dir(&dir).unwrap();
    }

    /// Test 3b: A picture saved into an archive and restored into a fresh desk keeps its
    /// number while in the restored desk's store, and returns it once evicted even while
    /// the archive stays open for shutdown.
    #[test]
    fn archive_round_trip_holds_and_returns_picture_number() {
        use desk::{Ask, Batching, Command, Desk, Drafts, Draw, More, Pass, Pos, Question, Settings, Window, Word};
        let dir = std::env::temp_dir().join(format!("hp-pic-reuse-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let make_desk = || {
            let plan = Batching {
                company: vec![],
                common: 4,
                window: Window::None,
                drafts: vec![Rows(0)],
                read: vec![Pass::new(64, 1000)],
                write: vec![Pass::new(1, 50)],
                max_wait: Time(2000),
                mixed: false,
            };
            Desk::new(plan, Settings { slots: 1, longest: Pos(64), company_us: 0 }).with_store(StorePlan {
                cards: 1,
                common: HostPool { pages: 4, copy: Time(10) },
                window: HostPool { pages: 0, copy: Time(0) },
                setup: Time(5),
            })
        };
        let run = |desk: &mut Desk<Batching>, q: Question| -> (Pos, Rows, usize) {
            desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
            let (mut first, mut loads) = (None, 0);
            while let Some(cmd) = desk.next_command(Time(0)) {
                match cmd {
                    Command::Pass(order) => {
                        if first.is_none()
                            && let desk::Order::Read { chunks, .. } = &order
                            && let [desk::Chunk::Read(p)] = &chunks[..]
                        {
                            first = Some((p.from, p.rows));
                        }
                        let said = order.answers().iter().map(|_| desk::Said { words: vec![Word(1)], logs: None, drafts: Drafts::default() }).collect();
                        desk.done(order.piece(), said);
                    }
                    Command::SavePages(t) => desk.copied(t.piece, CardNo(0)),
                    Command::LoadPages(t) => {
                        loads += 1;
                        desk.copied(t.piece, CardNo(0));
                    }
                }
            }
            let (from, rows) = first.unwrap();
            (from, rows, loads)
        };
        let pic = |n: u8| {
            pictures::Named::new(pictures::Picture::with_rows(pictures::Id([n; 32]), 1, 1, 24, &[[n; 588]]).unwrap()).unwrap()
        };
        let num = |p: &pictures::Named| (p.words().next().unwrap().0 & !(1 << 31)) >> 12;
        let prompt = |p: &pictures::Named| {
            let mut w = vec![Word(200080)];
            w.extend(p.words());
            w.push(Word(200081));
            w
        };
        let layout = PageLayout::new(
            StorePlan {
                cards: 1,
                common: HostPool { pages: 4, copy: Time(10) },
                window: HostPool { pages: 0, copy: Time(0) },
                setup: Time(5),
            },
            PagePool { pages: 4, unit: model::PageUnit::Row, planes: vec![Spot { on: On::Here, at: 0, bytes: 64 }] },
            PagePool { pages: 0, unit: model::PageUnit::Row, planes: vec![] },
        )
        .unwrap();

        let mut desk1 = make_desk();
        let a = pic(11);
        let q = Question { prompt: prompt(&a).into(), most: Rows(1), ends: [Word(1)].into(), draw: Draw::Greedy, more: More::with_pictures(None, vec![a]) };
        run(&mut desk1, q);
        let disk = Archive::open(&dir, b"pic".to_vec(), 1).unwrap();
        disk.freeze(desk1.checkpoint().unwrap());
        drop(desk1);
        disk.write(0, &layout, &[7u8; 64]).unwrap();
        drop(disk);

        // Reopen archive, restore into a fresh desk, keep archive open (as a running server does).
        let disk = Archive::open(&dir, b"pic".to_vec(), 1).unwrap();
        let starts = disk.take_starts();
        let a_num = (starts[0].words[1].0 & !(1 << 31)) >> 12;
        let a_words = starts[0].words.clone();
        let mut desk2 = make_desk().restore(&starts).unwrap();
        drop(starts);

        // While A is in desk2's store, no other picture may receive A's number.
        for k in 100..200u8 {
            assert_ne!(num(&pic(k)), a_num, "picture {k} stole restored A's number");
        }

        // Evict A from desk2's card and host store with text-only chats.
        for k in 0..4u32 {
            let words: Vec<_> = (0..32).map(|i| Word(50_000 + k * 64 + i)).collect();
            let q = Question { prompt: words.into(), most: Rows(1), ends: [Word(1)].into(), draw: Draw::Greedy, more: None };
            run(&mut desk2, q);
        }

        // Even while `disk` stays open for the next shutdown, A's number must now be free.
        let b = pic(22);
        assert_eq!(num(&b), a_num, "B should reuse A's number once A is evicted from restored desk");
        let b_words = prompt(&b);
        assert_eq!(b_words, a_words);
        let q = Question { prompt: b_words.into(), most: Rows(1), ends: [Word(1)].into(), draw: Draw::Greedy, more: More::with_pictures(None, vec![b]) };
        assert_eq!(desk2.look(&q).known, Pos::ZERO);
        let (from, rows, loads) = run(&mut desk2, q);
        assert_eq!((from, rows, loads), (Pos(0), Rows(26), 0));

        drop(desk2);
        drop(disk);
        fs::remove_dir_all(&dir).unwrap();
    }
}
