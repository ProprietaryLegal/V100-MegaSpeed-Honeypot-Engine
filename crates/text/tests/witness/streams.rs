// SPDX-License-Identifier: Apache-2.0
use std::io::BufRead;
use text::{Choice, Conversation, Form, Piece, Thinking, Tokenizer, Tool, form};
use units::Word;

pub fn streams(tok: Tokenizer, family: &str, rows: impl BufRead) {
    let f = form(family, tok).unwrap();
    let mut count = 0;
    let mut cuts = 0;
    for row in rows.lines() {
        let data = json::parse(row.unwrap().as_bytes()).unwrap();
        let v = data.at("answer").list().unwrap();
        let ids: Vec<_> = v[0]
            .list()
            .unwrap()
            .iter()
            .map(|w| Word(w.whole().unwrap()))
            .collect();
        let chat = Conversation {
            messages: vec![],
            tools: vec![Tool {
                name: v[1].field("name").unwrap().text().unwrap().into(),
                description: None,
                parameters: v[1].field("parameters").unwrap().object().unwrap().clone(),
            }],
            choice: Choice::Free,
            thinking: Thinking::AsUsual,
            own: Default::default(),
        };
        let read = |at: usize| {
            let mut r = f.reader(&chat, &[]);
            let mut pieces = r.read(&ids[..at]).pieces;
            pieces.extend(r.read(&ids[at..]).pieces);
            pieces.extend(r.end());
            pieces
        };
        let whole = read(ids.len());
        let mut thought = String::new();
        let mut text = String::new();
        let mut args = String::new();
        let mut calls = vec![];
        let mut ends = 0;
        for p in &whole {
            match p {
                Piece::Thinking(s) => thought.push_str(s),
                Piece::Text(s) => text.push_str(s),
                Piece::Call { name, .. } => calls.push(name.as_str()),
                Piece::Arguments(s) => args.push_str(s),
                Piece::CallEnds => ends += 1,
                Piece::CallBreaks(raw) => panic!("unexpected broken call: {raw:?}"),
            }
        }
        assert_eq!(thought, v[2].text().unwrap());
        assert_eq!(text, v[3].text().unwrap());
        if *v[4].value == json::Value::Null {
            assert!(calls.is_empty() && args.is_empty() && ends == 0);
        } else {
            assert_eq!(calls, ["count"]);
            assert_eq!(ends, 1);
            assert_eq!(&json::parse(args.as_bytes()).unwrap(), v[4].value);
        }
        for cut in 0..=ids.len() {
            assert_eq!(read(cut), whole, "row {count}, cut {cut}");
            cuts += 1;
        }
        count += 1;
    }
    assert_eq!(count, 36);
    println!("{family}: {count} replies match, {cuts} cuts");
}
