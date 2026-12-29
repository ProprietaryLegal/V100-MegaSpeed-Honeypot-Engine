// SPDX-License-Identifier: Apache-2.0
//! External witnesses. Run with the real tokenizer, in release mode.
use grammar::{Grammar, State, Words};
use json::Value;
use std::{
    io::{self, BufRead},
    path::Path,
    time::Instant,
};
use text::Tokenizer;
use units::Word;

fn compatible(s: &str) -> bool {
    let mut yes = true;
    for item in s.split(',') {
        let n = item
            .trim_matches(|c: char| !c.is_ascii_digit())
            .parse::<usize>()
            .unwrap();
        yes = if item.starts_with("<=") {
            2020 <= n
        } else if item.starts_with('=') {
            2020 == n
        } else {
            2020 >= n
        };
        if 2020 <= n {
            break;
        }
    }
    yes
}

fn suite(tok: &Tokenizer, words: &Words, path: &Path) {
    let (mut total, mut refused, mut wrong) = (0, 0, 0);
    let mut files = vec![];
    for dir in [path.to_owned(), path.join("optional")] {
        files.extend(
            std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|x| x == "json")),
        );
    }
    files.sort();
    assert!(!files.is_empty());
    for file in files {
        let v = json::parse(&std::fs::read(&file).unwrap()).unwrap();
        let (mut pass, mut no) = (0, 0);
        for case in v.at("$").field("tests").unwrap().list().unwrap() {
            if case
                .may("compatibility")
                .unwrap()
                .is_some_and(|x| !compatible(x.text().unwrap()))
            {
                continue;
            }
            if case.may("tags").unwrap().is_some_and(|a| {
                a.list()
                    .unwrap()
                    .iter()
                    .any(|t| t.text().unwrap() == "format-annotation")
            }) {
                continue;
            }
            let schema = case.field("schema").unwrap().value;
            let rows = case.field("tests").unwrap().list().unwrap();
            let grammar = match Grammar::json_schema(schema) {
                Ok(g) => g,
                Err(e) => {
                    no += rows.len();
                    eprintln!("refused {} {} {e}", file.display(), case.way);
                    continue;
                }
            };
            let start = grammar.start(words);
            for row in rows {
                let text = row.field("data").unwrap().value.to_string();
                let good = row.field("valid").unwrap().yes().unwrap();
                let got = tok
                    .encode_ordinary(&text)
                    .into_iter()
                    .try_fold(start.clone(), |s, w| s.take(w))
                    .is_some_and(|s| s.can_end());
                if got == good {
                    pass += 1
                } else {
                    wrong += 1;
                    println!(
                        "WRONG {} {} {schema} {text} wanted {good}",
                        file.display(),
                        row.way
                    )
                }
            }
        }
        if pass + no > 0 {
            println!(
                "{} pass {pass} refused {no}",
                file.strip_prefix(path).unwrap().display()
            );
            total += pass;
            refused += no
        }
    }
    println!("draft 2020-12 format assertions: pass {total} refused {refused} wrong {wrong}");
    assert!(total > 0);
    assert_eq!(wrong, 0);
}
fn has(mask: &[u64], w: Word) -> bool {
    let i = w.0 as usize;
    mask[i / 64] & (1 << (i % 64)) != 0
}

fn bench(tok: &Tokenizer, words: &Words, path: &Path) {
    let schema=json::parse(br#"{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"},"extra":{"type":"array"}},"required":["q","n","extra"],"additionalProperties":false}"#).unwrap();
    let tool = text::Tool {
        name: "count".into(),
        description: None,
        parameters: schema.at("").object().unwrap().clone(),
    };
    let g = Grammar::muse_tool(&tool).unwrap();
    let mut mask = vec![0; words.mask_len()];
    let mut times = vec![];
    let mut answers = 0;
    let mut slow = std::collections::BTreeMap::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let v = json::parse(line.as_bytes()).unwrap();
        let cols = v.at("").list().unwrap();
        if cols[4].value == &Value::Null {
            continue;
        }
        let ids: Vec<_> = cols[0]
            .list()
            .unwrap()
            .iter()
            .map(|a| Word(a.whole().unwrap()))
            .collect();
        assert_eq!(tok.bytes(*ids.last().unwrap()).unwrap(), b"<|eot|>");
        let mut state = g.start(words);
        for (j, &w) in ids[..ids.len() - 1].iter().enumerate() {
            let start = Instant::now();
            state.may(&mut mask);
            let ns = start.elapsed().as_nanos();
            times.push(ns);
            if ns >= 100_000 {
                let entry = slow
                    .entry((j, tok.decode(&[w], false).unwrap()))
                    .or_insert((0, 0));
                entry.0 += 1;
                entry.1 += ns
            }
            assert!(
                has(&mask, w),
                "after {:?}, masked {:?}",
                tok.decode(&ids[..j], false),
                tok.decode(&[w], false)
            );
            state = state.take(w).unwrap();
        }
        assert!(state.can_end());
        answers += 1;
    }
    for (key, (n, t)) in slow {
        eprintln!("{key:?}: {n} slow, mean {} us", t / n / 1000)
    }
    times.sort_unstable();
    let count = times.len();
    let median = times[count / 2];
    let p999 = times[(count * 999).div_ceil(1000) - 1];
    println!(
        "{answers} cold Muse tool answers, {count} rows; ns p50 {median} p90 {} p999 {p999} max {}",
        times[count * 9 / 10],
        times[count - 1]
    );
    let mut props = json::Object::default();
    for i in 0..480 {
        props.set(
            format!("item_{i}"),
            json::object! {"type"=>"string","maxLength"=>80},
        );
    }
    let large = json::object! {"type"=>"object","properties"=>props,"additionalProperties"=>false}
        .to_string();
    assert!(large.len() >= 20_000);
    let t = Instant::now();
    let schema = json::parse(large.as_bytes()).unwrap();
    let large_g = Grammar::json_schema(&schema).unwrap();
    std::hint::black_box(large_g.start(words));
    let elapsed = t.elapsed();
    println!("schema {} bytes parse and start {elapsed:?}", large.len());
    assert!(elapsed.as_millis() < 50 && median < 100_000 && p999 < 1_000_000)
}
fn bounded(tok: &Tokenizer, words: &Words, path: &Path) {
    let schema=json::parse(br#"{"type":"object","properties":{"q":{"type":"string","maxLength":80},"n":{"type":"integer"},"extra":{"type":"array"}},"required":["q","n","extra"],"additionalProperties":false}"#).unwrap();
    let g = Grammar::json_schema(&schema).unwrap();
    let mut mask = vec![0; words.mask_len()];
    let mut times = vec![];
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let v = json::parse(line.as_bytes()).unwrap();
        let cols = v.at("").list().unwrap();
        if cols[4].value == &Value::Null {
            continue;
        }
        let mut s = g.start(words);
        let ids = tok.encode_ordinary(&cols[4].value.to_string());
        for (j, &w) in ids.iter().enumerate() {
            let t = Instant::now();
            s.may(&mut mask);
            let ns = t.elapsed().as_nanos();
            if ns > 800_000 {
                eprintln!("{ns}ns after {:?}", tok.decode(&ids[..j], false))
            }
            times.push(ns);
            assert!(has(&mask, w));
            s = s.take(w).unwrap();
        }
        assert!(s.can_end());
    }
    times.sort_unstable();
    let count = times.len();
    let median = times[count / 2];
    let p999 = times[(count * 999).div_ceil(1000) - 1];
    println!(
        "cold JSON {count} rows; ns p50 {median} p999 {p999} max {}",
        times[count - 1]
    );
    assert!(median < 100_000 && p999 < 1_000_000);
}
fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let tok = Tokenizer::load(&args[1]).unwrap();
    let t = Instant::now();
    let words = Words::new(&tok);
    let elapsed = t.elapsed();
    eprintln!(
        "{} words, trie {elapsed:?}, retained {} bytes",
        tok.vocab_size(),
        words.storage_bytes()
    );
    match args[2].as_str() {
        "bounded" => bounded(&tok, &words, Path::new(&args[3])),
        "suite" => suite(&tok, &words, Path::new(&args[3])),
        "bench" => {
            assert!(elapsed.as_secs() < 1 && words.storage_bytes() < 100_000_000);
            bench(&tok, &words, Path::new(&args[3]))
        }
        "walk" => walk(&tok, &words),
        _ => panic!("expected suite, bench or walk"),
    }
}

// Every segmentation is a path in a DAG on byte offsets. Check every edge
// and that all paths into an offset give exactly the same state.
fn walk(tok: &Tokenizer, words: &Words) {
    use std::collections::HashMap;
    let mut index: HashMap<&[u8], Vec<Word>> = HashMap::new();
    let mut white = vec![0u64; words.mask_len()];
    for i in 0..tok.vocab_size() {
        let w = Word(i as u32);
        let s = tok.bytes(w).unwrap();
        index.entry(s).or_default().push(w);
        if s.iter().all(|b| b.is_ascii_whitespace()) {
            white[i / 64] |= 1 << (i % 64)
        }
    }
    let mut rng = 0x503ab9da6717f401_u64;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut mask = vec![0; words.mask_len()];
    let (mut edges, mut walks, mut steps) = (0, 0, 0);
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let v = json::parse(line.as_bytes()).unwrap();
        let cols = v.at("").list().unwrap();
        let g = Grammar::json_schema(cols[0].value).unwrap();
        let start = g.start(words);
        let answer = cols[1].text().unwrap();
        let bytes = answer.as_bytes();
        let mut at: Vec<State> = vec![start.clone()];
        for b in bytes {
            at.push(
                at.last()
                    .unwrap()
                    .take(index[&[*b][..]][0])
                    .unwrap_or_else(|| panic!("case {walks} offset {} {answer}", at.len() - 1)),
            );
        }
        assert!(at[bytes.len()].can_end(), "{line}");
        for i in 0..bytes.len() {
            at[i].may(&mut mask);
            for j in i + 1..=bytes.len() {
                if let Some(ids) = index.get(&bytes[i..j]) {
                    for &w in ids {
                        assert!(has(&mask, w), "{line} {i}..{j}");
                        assert!(at[i].take(w).is_some_and(|s| s == at[j]), "{line} {i}..{j}");
                        edges += 1;
                    }
                }
            }
        }
        let bpe = tok
            .encode_ordinary(answer)
            .into_iter()
            .try_fold(start.clone(), |s, w| s.take(w))
            .unwrap();
        assert!(bpe == at[bytes.len()]);
        let bad = cols[2].text().unwrap();
        let mut spoiled = start.clone();
        let mut rejected = false;
        for w in tok.encode_ordinary(bad) {
            spoiled.may(&mut mask);
            if let Some(next) = spoiled.take(w) {
                assert!(has(&mask, w));
                spoiled = next
            } else {
                assert!(!has(&mask, w));
                rejected = true;
                break;
            }
        }
        assert!(rejected, "spoiled answer reached the end in {line}");
        let mut s = start;
        let mut result = vec![];
        while !s.can_end() {
            s.may(&mut mask);
            // Sample actual mask bits, discounting pure whitespace so a
            // one-byte structural token need not compete with all indents.
            if !random().is_multiple_of(16) {
                for (m, w) in mask.iter_mut().zip(&white) {
                    *m &= !*w
                }
            }
            let n: u64 = mask.iter().map(|x| x.count_ones() as u64).sum();
            assert!(
                n > 0,
                "dead prefix {:?} for {line}",
                String::from_utf8_lossy(&result)
            );
            let mut pick = random() % n;
            let (block, mut bits) = mask
                .iter()
                .copied()
                .enumerate()
                .find(|&(_, m)| {
                    let k = m.count_ones() as u64;
                    if pick < k {
                        true
                    } else {
                        pick -= k;
                        false
                    }
                })
                .unwrap();
            for _ in 0..pick {
                bits &= bits - 1
            }
            let w = Word((block * 64 + bits.trailing_zeros() as usize) as u32);
            result.extend(tok.bytes(w).unwrap());
            s = s.take(w).unwrap();
            steps += 1;
        }
        println!("{}", Value::Text(String::from_utf8(result).unwrap()));
        walks += 1;
    }
    eprintln!("{walks} walks, {steps} sampled words, {edges} segmentation edges");
}
