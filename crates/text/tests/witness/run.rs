// SPDX-License-Identifier: Apache-2.0
mod chat;
mod check;
mod streams;

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;
use text::Tokenizer;
use units::Word;

fn bench(tok: &Tokenizer, rows: impl BufRead) {
    let mut count = 0;
    for line in rows.lines() {
        let data = json::parse(line.unwrap().as_bytes()).unwrap();
        let fields = data.at("bench").list().unwrap();
        let name = fields[0].text().unwrap();
        let s = fields[1].text().unwrap();
        let want: Vec<_> = fields[2]
            .list()
            .unwrap()
            .iter()
            .map(|id| Word(id.whole().unwrap()))
            .collect();
        let limit = match want.len() {
            30000 => 10.,
            200000 => 60.,
            _ => panic!("bad prompt size"),
        };
        let mut ms = [0.; 11];
        for t in &mut ms {
            let start = Instant::now();
            let got = tok.encode(s);
            *t = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(got, want);
        }
        let first = ms[0];
        ms.sort_by(f64::total_cmp);
        println!(
            "{name} {} words {} bytes, first {first:.3}, 11 runs min/median/max {:.3}/{:.3}/{:.3} ms",
            want.len(),
            s.len(),
            ms[0],
            ms[5],
            ms[10]
        );
        assert!(ms[5] < limit, "missed {limit} ms");
        count += 1;
    }
    assert!(count >= 2);
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let tok = Tokenizer::load(&args[1]).unwrap();
    let input = BufReader::new(File::open(&args[2]).unwrap());
    if args.get(3).is_some_and(|s| s == "bench") {
        return bench(&tok, input);
    }
    if let Some(family) = args.get(3) {
        if args.get(4).is_some_and(|mode| mode == "streams") {
            return streams::streams(tok, family, input);
        }
        let count = chat::chats(tok, family, input);
        assert!(count >= 500);
        println!("{family}: {count} chats agree");
        return;
    }
    let count = check::words(&tok, input);
    assert!(count >= 20000);
    println!(
        "{}: {count} rows agree, vocabulary {}",
        args[1],
        tok.vocab_size()
    );
}
