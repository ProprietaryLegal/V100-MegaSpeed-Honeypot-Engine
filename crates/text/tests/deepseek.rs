// SPDX-License-Identifier: Apache-2.0
use std::{env, fs, time::Instant};
use text::{Choice, Conversation, Form, Message, Part, Thinking, Tokenizer};
use text::{Piece, Tool};
use units::Word;

#[test]
#[ignore = "needs the 1214 vocabulary and deepseek_answers.py rows"]
fn every_byte() {
    let tok = Tokenizer::load(env::var("VOCAB").unwrap()).unwrap();
    let mut byte = [None; 256];
    for n in 0..tok.vocab_size() {
        let w = Word(n as u32);
        if let [b] = tok.bytes(w).unwrap() {
            byte[*b as usize] = Some(w);
        }
    }
    let form = text::form("deepseek_v41", tok).unwrap();
    let input = fs::read_to_string(format!("{}/answers", env::var("ROWS").unwrap())).unwrap();
    let mut rows = input.lines();
    let defs = json::parse(rows.next().unwrap().as_bytes()).unwrap();
    let tools = defs
        .at("tools")
        .object()
        .unwrap()
        .iter()
        .map(|(name, schema)| Tool {
            name: name.into(),
            description: None,
            parameters: schema.at("schema").object().unwrap().clone(),
        })
        .collect();
    let mut chat = Conversation {
        messages: vec![],
        tools,
        choice: Choice::Free,
        thinking: Thinking::AsUsual,
        own: Default::default(),
    };
    let mut cuts = 0;
    for row in rows {
        let v = json::parse(row.as_bytes()).unwrap();
        let r = v.at("answer").list().unwrap();
        let name = r[0].text().unwrap();
        for (mode, prefix, expected) in [
            (Thinking::AsUsual, "推理 🌊</think>", "推理 🌊"),
            (Thinking::Off, "", ""),
        ] {
            chat.thinking = mode;
            let s = format!("{prefix}{}", r[1].text().unwrap());
            let mut ids: Vec<_> = s.bytes().map(|b| byte[b as usize].unwrap()).collect();
            if r[4].yes().unwrap() {
                ids.push(Word(1))
            }
            for cut in 0..=ids.len() {
                let mut reader = form.reader(&chat, &[]);
                let mut pieces = reader.read(&ids[..cut]).pieces;
                pieces.extend(reader.read(&ids[cut..]).pieces);
                pieces.extend(reader.end());
                let (mut thought, mut text, mut calls, mut args) =
                    (String::new(), String::new(), vec![], String::new());
                let mut opened = None;
                for p in pieces {
                    match p {
                        Piece::Thinking(s) => thought.push_str(&s),
                        Piece::Text(s) => text.push_str(&s),
                        Piece::Call { name, .. } => assert!(opened.replace(name).is_none()),
                        Piece::Arguments(s) => args.push_str(&s),
                        Piece::CallEnds => {
                            calls.push(json::Value::List(vec![
                                opened.take().unwrap().into(),
                                json::parse(args.as_bytes()).unwrap(),
                            ]));
                            args.clear();
                        }
                        Piece::CallBreaks(raw) => panic!("unexpected broken call: {raw:?}"),
                    }
                }
                assert!(opened.is_none());
                assert_eq!(thought, expected, "{name} cut {cut}");
                assert_eq!(text, r[3].text().unwrap(), "{name} cut {cut}");
                assert_eq!(&json::Value::List(calls), r[2].value, "{name} cut {cut}");
                cuts += 1;
            }
        }
    }
    println!("{cuts} byte splits");
    assert!(cuts > 10000);
}

#[test]
#[ignore = "needs the public novels and publisher ids from deepseek.py"]
fn continuation() {
    let form = text::form(
        "deepseek_v41",
        Tokenizer::load(env::var("VOCAB").unwrap()).unwrap(),
    )
    .unwrap();
    for name in ["pg2600", "pg135"] {
        let data =
            fs::read_to_string(format!("{}/{name}.long", env::var("ROWS").unwrap())).unwrap();
        let cases: Vec<_> = data
            .lines()
            .map(|line| {
                let doc = json::parse(line.as_bytes()).unwrap();
                let row = doc.at("row").list().unwrap();
                let messages = row[0]
                    .list()
                    .unwrap()
                    .iter()
                    .map(|m| {
                        let s = m.field("content").unwrap().text().unwrap().to_owned();
                        match m.field("role").unwrap().text().unwrap() {
                            "user" => Message::User {
                                parts: vec![Part::Text(s)],
                            },
                            "assistant" => Message::Assistant {
                                text: s,
                                thinking: None,
                                calls: vec![],
                            },
                            other => panic!("unexpected {other}"),
                        }
                    })
                    .collect();
                let chat = Conversation {
                    messages,
                    tools: vec![],
                    choice: Choice::Free,
                    thinking: Thinking::Off,
                    own: Default::default(),
                };
                let ids: Vec<_> = row[4]
                    .list()
                    .unwrap()
                    .iter()
                    .map(|i| Word(i.whole().unwrap()))
                    .collect();
                (chat, ids)
            })
            .collect();
        assert_eq!(cases.len(), 2);
        for (chat, ids) in &cases {
            let start = Instant::now();
            let got = form.prompt(chat).unwrap();
            println!("{name} {} tokens {:?}", got.len(), start.elapsed());
            assert_eq!(got.len(), ids.len());
            assert_eq!(got.iter().zip(ids).position(|(a, b)| a != b), None);
        }
    }
}
