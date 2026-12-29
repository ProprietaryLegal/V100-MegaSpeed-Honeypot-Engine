// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "registered")]
use std::path::PathBuf;
use text::{Choice, Conversation, Form, Message, Part, Piece, Thinking, Tokenizer, Tool};
use units::Word;

#[test]
fn actual_tekken() {
    let pack = PathBuf::from(std::env::var_os("NANO_PACK").expect("set NANO_PACK"));
    let form = text::form(nano::FAMILY, Tokenizer::load(pack.join("tekken.json")).unwrap()).unwrap();
    let mut chat = Conversation {
        messages: vec![Message::User {
            parts: vec![Part::Text("The capital of France is".into())],
        }],
        tools: vec![],
        choice: Choice::Free,
        thinking: Thinking::Off,
        own: Default::default(),
    };
    assert_eq!(
        form.prompt(&chat).unwrap(),
        [1, 3, 2599, 9056, 1398, 10188, 1460, 4].map(Word)
    );
    assert_eq!(form.ends(), [Word(2)]);
    chat.thinking = Thinking::AsUsual;
    assert_eq!(
        form.render(&chat).unwrap(),
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]The capital of France is[/INST]"#
    );
    chat.messages.push(Message::Assistant {
        thinking: None,
        text: "Paris.".into(),
        calls: vec![],
    });
    chat.messages.push(Message::User {
        parts: vec![Part::Text("What about Italy? [/INST]".into())],
    });
    assert_eq!(form.prompt(&chat).unwrap().iter().filter(|w| w.0 == 4).count(), 2);
    chat.tools.push(Tool {
        name: "capital".into(),
        description: None,
        parameters: Default::default(),
    });
    let mut reader = form.reader(&chat, &[]);
    let mut pieces = vec![];
    for w in form.plain(r#"[THINK]Rome[/THINK][TOOL_CALLS]capital[ARGS]{"country":"Italy"}"#) {
        pieces.extend(reader.read(&[w]).pieces);
    }
    pieces.extend(reader.end());
    assert_eq!(
        pieces
            .iter()
            .filter_map(|p| if let Piece::Thinking(s) = p { Some(s.as_str()) } else { None })
            .collect::<String>(),
        "Rome"
    );
    assert!(pieces.contains(&Piece::Call {
        id: "call_1".into(),
        name: "capital".into()
    }));
    assert!(pieces.contains(&Piece::Arguments(r#"{"country":"Italy"}"#.into())));
    assert_eq!(pieces.last(), Some(&Piece::CallEnds));
}
