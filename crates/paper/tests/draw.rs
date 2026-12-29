// SPDX-License-Identifier: Apache-2.0
//! ./build.sh OUT test --release -p paper --test draw -- --ignored --nocapture
use doors::draw;
use model::{Lay, Plan, Step};
use paper::Card;
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Command, Stdio},
};

#[test]
#[ignore = "NumPy and full draw cases, including a million trials"]
fn oracle() {
    let room = Lay::default().take(128 << 20);
    let mut card = Card::empty(&Plan {
        here: room.end(),
        weights: room.part(0, 0),
        fixed: vec![],
        kept: vec![],
        letter: 64 << 20,
        answer: room.part(0, 0),
    })
    .unwrap();
    let mut child = Command::new("python3")
        .args(["-B", "tests/draw.py"])
        .env("OPENBLAS_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = BufReader::new(child.stdout.take().unwrap());
    let mut output = child.stdin.take().unwrap();
    loop {
        let mut line = String::new();
        assert_ne!(input.read_line(&mut line).unwrap(), 0, "incomplete comparison");
        let mut args = line.split_whitespace();
        let name = args.next().unwrap();
        if name == "end" {
            break;
        }
        if matches!(name, "put" | "get") {
            let mut next = || args.next().unwrap().parse().unwrap();
            let spot = room.part(next(), next());
            if name == "put" {
                card.letter(|l| input.read_exact(l.put(spot)).unwrap()).unwrap();
            } else {
                output.write_all(card.read(spot).unwrap()).unwrap();
            }
            continue;
        }
        let field = |key: &str| {
            args.clone()
                .find_map(|p| p.split_once('=').filter(|(k, _)| *k == key))
                .unwrap()
                .1
                .parse::<i32>()
                .unwrap()
        };
        let spot = |key| room.from(field(key) as u64);
        let (rows, columns, words) = (field("rows"), field("columns"), field("words"));
        let step: Step = match name {
            "tiles" => draw::Tiles {
                rows,
                columns,
                words,
                first: field("first"),
                scores: spot("scores"),
                best: spot("best"),
            }
            .into(),
            "choose" => draw::Choose {
                rows,
                columns,
                words,
                parts: field("parts"),
                best: spot("best"),
                dice: spot("dice"),
                drawn: spot("drawn"),
            }
            .into(),
            "pick" => draw::Pick {
                rows,
                columns,
                words,
                parts: field("parts"),
                scores: spot("scores"),
                dice: spot("dice"),
                board: spot("board"),
                drawn: spot("drawn"),
            }
            .into(),
            "adjust" => draw::Adjust {
                rows,
                columns,
                words,
                first: field("first"),
                count: field("count"),
                scores: spot("scores"),
                changes: spot("changes"),
            }
            .into(),
            "mask" => draw::Mask {
                rows,
                columns,
                words,
                first: field("first"),
                count: field("count"),
                scores: spot("scores"),
                which: spot("which"),
                allowed: spot("allowed"),
            }
            .into(),
            "logprobs" => draw::Logprobs {
                rows,
                columns,
                words,
                parts: field("parts"),
                count: field("count"),
                requests: spot("requests"),
                scores: spot("scores"),
                dice: spot("dice"),
                drawn: spot("drawn"),
                logs: spot("logs"),
            }
            .into(),
            _ => panic!("unknown command {line}"),
        };
        card.run(&[step]).unwrap();
    }
    assert!(child.wait().unwrap().success());
}
