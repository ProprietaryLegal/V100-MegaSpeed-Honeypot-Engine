// SPDX-License-Identifier: Apache-2.0
use super::*;
use desk::pictures::{Id, Saved};
use std::path::PathBuf;
use std::time::Instant;

// Use the real publisher's tensors. The reference maps them on demand so the
// comparison itself fits inside the same memory limit as the drive reader.
#[test]
#[ignore = "needs HONEYPOT_PACK, HONEYPOT_WORDS (a words JSONL with a long prompt), direct I/O and 12 GiB"]
fn drive_bytes() {
    let dir = PathBuf::from(std::env::var_os("HONEYPOT_PACK").unwrap());
    let head = pack::Pack::open(dir.join("rank0.hpk")).unwrap();
    let folder = dir.join("engram");
    // A truncated shard must name the file and the exact page. Request a
    // page beyond this real file without changing a byte of the pack.
    {
        use crate::held::ring::{Read, Ring};
        use std::os::unix::fs::OpenOptionsExt;
        let path = folder.join(shard_name(47));
        let file = File::options().read(true).custom_flags(0o40000).open(&path).unwrap();
        let offset = (file.metadata().unwrap().len() as usize).next_multiple_of(pack::PAGE);
        let mut ring = Ring::new().unwrap();
        let err = ring.read(&[Read { file: &file, path: &path, offset, bytes: pack::PAGE }]).unwrap_err();
        assert_eq!(err.to_string(), format!("{} at byte {offset} (4096 bytes): short read of 0 bytes", path.display()));
    }
    let text = fs::read_to_string(std::env::var_os("HONEYPOT_WORDS").unwrap()).unwrap();
    let mut ids = text.lines().map(|line| {
        let request = json::parse(line.as_bytes()).unwrap();
        request.at("request").field("prompt").unwrap().list().unwrap().into_iter()
            .map(|id| Word(id.whole().unwrap())).collect::<Vec<_>>()
    }).find(|words| words.len() >= 8192).unwrap();
    for (row, at) in [126, 127, 128, 129, 4090, 4091, 4092, 4093].into_iter().enumerate() {
        ids[at] = Saved::Cell(Id([7; 32]), row as _).word().unwrap();
    }
    let ids: Arc<[Word]> = ids.into();
    let shards = [47, 48].map(|n| Held::map(&File::open(folder.join(shard_name(n))).unwrap()).unwrap());
    let places = [Table::BeforeOne, Table::BeforeFourteen].map(|table| {
        let shard = table.index();
        let head = Shard::parse(&shards[shard]).unwrap();
        let offset = |name| head.get(&table.name(name)).unwrap().0.offset;
        Place { shard, codes: offset("weight"), scales: offset("scale") }
    });
    let map = words(&fs::read(dir.join("token-map.bin")).unwrap()).unwrap();
    let memory = Lexicon::with(map, Rows::Memory { shards, places }, 0);
    let start = Instant::now();
    let row = LastRow::default();
    let drive = Lexicon::open_at(&dir, &head.head().sizes, Engram::Drive, &folder, row.clone()).unwrap().staffed().unwrap();
    println!("drive opened in {:?}", start.elapsed());
    let mut times = vec![];
    for from in (0..600).step_by(6) {
        let past = if from == 0 { [FILLER; 3] } else { ids[from-3..from].try_into().unwrap() };
        let line = &ids[from..from + 6];
        let mut got = [vec![0xaa; 144 * ROW], vec![0xaa; 144 * ROW]];
        let start = Instant::now();
        for table in [Table::BeforeOne, Table::BeforeFourteen] {
            drive.gather(table, past, line, &mut got[table.index()]).unwrap();
        }
        times.push(start.elapsed());
        for table in [Table::BeforeOne, Table::BeforeFourteen] {
            let mut expected = vec![0; 144 * ROW];
            memory.gather(table, past, line, &mut expected).unwrap();
            assert!(expected == got[table.index()], "{table:?} at {from}");
        }
    }
    times.sort_unstable();
    println!("100 rounds of 288 rows p50 {:?}, p95 {:?}", times[50], times[95]);
    for (from, rows) in [(0, 4092), (4092, 4092), (8184, 8), (127, 257), (4091, 6)] {
        let passes = [Table::BeforeOne, Table::BeforeFourteen].map(|table| Wanted { table, words: ids.clone(), from, rows });
        let start = Instant::now();
        for pass in &passes { drive.ahead(pass); }
        let mut got = [(); 2].map(|_| vec![0xaa; rows * 24 * ROW]);
        for pass in &passes { drive.rows(pass, &mut got[pass.table.index()]); }
        let elapsed = start.elapsed();
        assert!(row.at() > start || rows < 256, "nobody was told of the rows of the pass at {from}");
        println!("at {from}, {} rows in {elapsed:?}, {:.0} rows/s", rows * 48, (rows * 48) as f64 / elapsed.as_secs_f64());
        for pass in passes {
            let mut expected = vec![0; rows * 24 * ROW];
            memory.gather(pass.table, pass.past(from), &ids[from..from+rows], &mut expected).unwrap();
            let bytes = &got[pass.table.index()];
            assert!(expected == *bytes, "{pass:?} first differing byte {:?}", expected.iter().zip(bytes).position(|(a,b)| a != b));
        }
    }
}
