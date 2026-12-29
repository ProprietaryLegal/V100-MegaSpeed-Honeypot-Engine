// SPDX-License-Identifier: Apache-2.0
#[path = "witness/chat.rs"]
mod chat;

use text::{Choice, Conversation, Form, Thinking, Tokenizer, form};

#[test]
fn jinja() {
    for (name, data, rows) in [
        (
            "muse_glimmer",
            include_bytes!("data/muse.json").as_slice(),
            include_bytes!("data/muse.chats").as_slice(),
        ),
        (
            "inkling2",
            include_bytes!("data/inkling2.json").as_slice(),
            include_bytes!("data/inkling2.chats").as_slice(),
        ),
    ] {
        assert_eq!(
            chat::chats(Tokenizer::from_bytes(data).unwrap(), name, rows),
            if name == "muse_glimmer" { 3 } else { 5 }
        );
    }
}

#[test]
fn reject_mismatched_family_and_unknown_settings() {
    let tok = || Tokenizer::from_bytes(include_bytes!("data/muse.json")).unwrap();
    assert!(form("anything", tok()).is_err());
    assert!(form("inkling2", tok()).is_err());
    let muse = form("muse", tok()).unwrap();
    let mut chat = Conversation {
        messages: vec![],
        tools: vec![],
        own: Default::default(),
        thinking: Thinking::Off,
        choice: Choice::Free,
    };
    chat.own.set("current_date", json::Value::Null);
    assert!(
        muse.render(&chat)
            .unwrap()
            .contains("Reasoning strength: 8.")
    );
    chat.own.set("add_generation_prompt", false);
    assert!(muse.render(&chat).unwrap().ends_with("<|eot|>"));
    chat.own.set("reasoning", true);
    assert!(muse.prompt(&chat).unwrap_err().way.contains("reasoning"));
}
