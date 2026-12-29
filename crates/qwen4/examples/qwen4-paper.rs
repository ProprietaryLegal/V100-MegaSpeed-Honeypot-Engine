// SPDX-License-Identifier: Apache-2.0
//! Drive the unmodified desk and family. The CPU interpreter gets exactly
//! the spots the generated doors touch and the actual bytes of each letter.
use desk::{Ask, Chunk, Desk, Draw, Order, Pos, Question, Rows, Start, Time, Word};
use json::{Object, Value, object};
use model::{Family, Launch, Letter, Part, Spot, Step, Wishes};
use pack::Pack;
use qwen4::{Policy, Qwen4};
use std::io::{self, Read, Write};
use std::path::PathBuf;

fn copy(to: Spot, from: Spot) -> Vec<u64> {
    assert_eq!(to.bytes, from.bytes);
    vec![to.at, from.at, to.bytes]
}

fn command(step: &Step) -> Value {
    match step {
        Step::Copy { to, from } => object! {"copy"=>copy(*to,*from)},
        Step::Run(d) => {
            let mut fields = Object::default();
            for (_, key, place) in d.touches() {
                fields.set(key, vec![place.at, place.bytes]);
            }
            let mut constants = Object::default();
            match d {
                Launch::StateLexical(x) => constants.set("scale", f64::from(x.scale)),
                Launch::MultiplyHalfRows(x) => {
                    constants.set("width", x.width);
                    constants.set("columns", x.columns);
                }
                Launch::HeadGreedyHalf(x) => {
                    constants.set("rows", x.rows);
                    constants.set("columns", x.columns);
                    constants.set("first", x.first);
                }
                Launch::ExpertsSkinny(x) => constants.set("width", x.width),
                Launch::AttentionIndexed(x) => constants.set("slots", x.slots),
                _ => {}
            }
            object! {"op"=>d.name(), "fields"=>fields, "constants"=>constants}
        }
    }
}

fn main() -> Result<(), String> {
    let root = PathBuf::from(std::env::args_os().nth(1).expect("pack directory"));
    let pack = Pack::open(root.join("rank0.hpk")).map_err(|e| e.to_string())?;
    let capture = std::env::args().nth(2).as_deref() == Some("--capture");
    let pass = if capture { 4096 } else { 8 };
    let mut fit =
        Qwen4::read(&[pack.head()])?.fit(32 << 30, &Wishes { longest: Some(Pos(4096)), pass: Some(Rows(pass)), ..Wishes::default() })?;
    let mut part = fit.parts.remove(0);
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut n = [0; 4];
    input.read_exact(&mut n).unwrap();
    let prompt = (0..u32::from_le_bytes(n))
        .map(|_| {
            input.read_exact(&mut n).unwrap();
            Word(u32::from_le_bytes(n))
        })
        .collect::<Vec<_>>();
    assert!((8..=4000).contains(&prompt.len()));
    part.bind(&root)?;
    let plan = part.plan();
    let fixed = plan.fixed.iter().map(|(s, _)| vec![s.at, s.bytes]).collect::<Vec<_>>();
    writeln!(
        out,
        "{}",
        object! {"here"=>plan.here,"weights"=>plan.weights.bytes,
        "answer"=>vec![plan.answer.at,plan.answer.bytes],"fixed"=>fixed}
    )
    .unwrap();
    for (_, data) in &plan.fixed {
        out.write_all(data).unwrap();
    }
    let mut room = vec![0; plan.letter as usize];
    let mut answer = vec![0; plan.answer.bytes as usize];
    let mut emitted = Vec::new();
    let mut stamp = 0;
    let mut rejected = 0;
    #[derive(PartialEq)]
    enum Case {
        Decode,
        Copy,
        Live,
    }
    // Use the just-generated tokens to take a branch and run up to a
    // complete page. Cancel the first write past it, then ask again.
    let stop = (prompt.len() + 2).next_multiple_of(16) - prompt.len();
    let mut cancelled = false;
    for case in [Case::Decode, Case::Copy, Case::Live] {
        let branch = case != Case::Decode;
        let mut words = prompt.clone();
        let (prefix, count) = match case {
            Case::Decode => (0, 32),
            Case::Copy => (1, stop as u32 + 1),
            Case::Live => (stop + 1, 1),
        };
        words.extend_from_slice(&emitted[..prefix]);
        let question = Question { more: None, prompt: words.into(), most: Rows(count), ends: [Word(248044), Word(248046)].into(), draw: Draw::Greedy };
        let chat = desk.arrive(Ask { question, alone: true, every_row: false }, Time(stamp)).map_err(|e| format!("{e:?}"))?;
        let mut result = Vec::new();
        let mut restored = false;
        while let Some(order) = desk.next(Time(stamp)) {
            stamp += 1;
            let mut letter = Letter::new(&mut room);
            let shape = part.letter(&order, &mut letter);
            let pieces = letter.parts().to_vec();
            let transfers = letter.copies().iter().map(|&(to, from)| copy(to, from)).collect::<Vec<_>>();
            let puts = pieces.iter().map(|(s, _)| vec![s.at, s.bytes]).collect::<Vec<_>>();
            let steps = part.steps(&shape);
            part.plan().audit(&steps)?;
            let commands = steps.iter().map(command).collect::<Vec<_>>();
            let mut order_start = None;
            if let Order::Read { chunks, .. } = &order {
                let Chunk::Read(p) = &chunks[0] else { unreachable!() };
                order_start = Some(p.from.0);
                if let Some(Start::Slot { at, from_copy }) = p.start {
                    assert!(branch);
                    assert_eq!(from_copy, case == Case::Copy);
                    assert_eq!(at, Pos::of(prompt.len() + prefix - 1));
                    restored = true;
                }
            }
            let request = object! {"rows"=>shape.rows(),"puts"=>puts,"copies"=>transfers,
            "steps"=>commands,"prompt"=>json::Perhaps(order_start),
            "branch"=>branch};
            writeln!(out, "{request}").unwrap();
            for (place, at) in pieces {
                out.write_all(&room[at..at + place.bytes as usize]).unwrap();
            }
            out.flush().unwrap();
            if capture {
                return Ok(());
            }
            let cancel = case == Case::Copy && result.len() == stop;
            if cancel {
                assert!(desk.leave(chat));
                cancelled = true;
            }
            input.read_exact(&mut answer).map_err(|e| format!("CPU answer missing: {e}"))?;
            let mut said = part.said(&order, &answer)?;
            if branch {
                let got = &mut said[0];
                let first = prefix + result.len();
                let end = first + got.words.len();
                assert_eq!(got.words, emitted[first..end], "branch disagrees with greedy path");
                assert_eq!(got.words.len(), shape.rows(), "refused a correct draft");
                if case == Case::Copy && end < stop + 1 {
                    got.drafts.words.extend_from_slice(&emitted[end..(end + 7).min(stop)]);
                }
            } else if !said.is_empty() {
                if order_start.is_some() {
                    // Real prompt tokens as bad proposals, never reference-answer tokens.
                    said[0].drafts.words.extend_from_slice(&prompt[..7]);
                } else {
                    rejected += shape.rows() - said[0].words.len();
                }
            }
            for got in desk.done(order.piece(), said) {
                result.extend(got.words);
            }
        }
        assert_eq!(result.len(), if case == Case::Copy { stop } else { count as usize });
        if branch {
            assert!(restored, "desk did not resume the slot boundary");
        } else {
            emitted = result;
        }
    }
    assert!(cancelled && rejected > 0, "expected a cancellation and refused drafts");
    writeln!(out, "{}", object! {"done"=>emitted.iter().map(|w|w.0).collect::<Vec<_>>(),"rejected"=>rejected}).unwrap();
    out.flush().unwrap();
    Ok(())
}
