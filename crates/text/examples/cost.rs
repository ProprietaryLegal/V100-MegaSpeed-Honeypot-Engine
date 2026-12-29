// SPDX-License-Identifier: Apache-2.0
//! What it costs to make words of a conversation: `cost FAMILY TOKENIZER.json TEXT`. The text becomes a long talk, and the same talk comes back with one more turn, as from any
//! client that sends its whole conversation each time.
use std::time::Instant;
use text::{Conversation, Form, Message, Part, Tokenizer};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [family, tokenizer, text] = &args[..] else { panic!("cost FAMILY TOKENIZER.json TEXT") };
    let text = std::fs::read_to_string(text).expect("the text");
    let form = text::form(family, Tokenizer::load(tokenizer).expect("a tokenizer")).expect("a form");
    let user = |text: &str| Message::User { parts: vec![Part::Text(text.into())] };
    let mut messages = vec![];
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    for (k, part) in lines.chunks(200).enumerate() {
        let part = part.concat();
        messages.push(if k % 2 == 0 { user(&part) } else { Message::Assistant { text: part, thinking: None, calls: vec![] } });
    }
    if messages.len() % 2 == 0 {
        messages.push(user("Go on."));
    }
    let mut talk = Conversation { messages, tools: vec![], choice: text::Choice::Free, thinking: text::Thinking::Off, own: Default::default() };
    for lap in ["first", "again", "one turn more", "again"] {
        if lap == "one turn more" {
            talk.messages.push(Message::Assistant { text: "Yes.".into(), thinking: None, calls: vec![] });
            talk.messages.push(user("Go on."));
        }
        let began = Instant::now();
        let words = form.prompt(&talk).expect("a readable talk");
        println!("{family} {lap}: {} words of {} turns in {:.1} ms", words.len(), talk.messages.len(), began.elapsed().as_secs_f64() * 1e3);
    }
}
