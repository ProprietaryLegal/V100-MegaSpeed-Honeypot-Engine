// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "registered")]

use qwen4::Chat;
use std::path::PathBuf;
use text::{Choice, Conversation, Form, Message, Part, Piece, Thinking, Tokenizer};
use units::Word;

#[test]
fn transformers_text_and_stop() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").expect("the folder tp1 of crates/qwen4/README.md"));
    let cases = root.parent().unwrap().join("hf-cases");
    let read = |file: &str| json::parse(&std::fs::read(cases.join(file)).unwrap()).unwrap();
    let ids = |file: &str, name: &str| {
        read(file).at(file).field(name).unwrap().list().unwrap().iter().map(|v| Word(v.whole().unwrap())).collect::<Vec<_>>()
    };
    let chat = read("chat.json");
    let question = chat.at("chat").field("messages").unwrap().list().unwrap()[0].field("content").unwrap().text().unwrap();
    let request = Conversation {
        messages: vec![Message::User { parts: vec![Part::Text(question.into())] }],
        tools: vec![],
        choice: Choice::Free,
        thinking: Thinking::Off,
        own: json::Object::default(),
    };
    let form = Chat::new(Tokenizer::load(root.join("tokenizer.json")).unwrap()).unwrap();
    assert_eq!(form.prompt(&request).unwrap(), ids("words.json", "prompt"));
    let answer = ids("expected.json", "ids");
    let expected = read("expected.json");
    let text = expected.at("expected").field("text").unwrap().text().unwrap();
    let stop = text.chars().skip(5).take(18).collect::<String>();
    let mut reader = form.reader(&request, std::slice::from_ref(&stop));
    let mut result = String::new();
    for word in answer {
        let heard = reader.read(&[word]);
        for part in heard.pieces {
            let Piece::Text(s) = part else { panic!("unexpected reasoning") };
            result.push_str(&s);
        }
        if let Some(s) = heard.stopped {
            assert_eq!(s, stop);
            assert_eq!(result, text.split_once(&stop).unwrap().0);
            assert!(reader.end().is_empty());
            return;
        }
    }
    panic!("missed a stop across several tokens");
}

#[test]
fn lisbon_stream() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let form = Chat::new(Tokenizer::load(root.join("tokenizer.json")).unwrap()).unwrap();
    let schema = json::parse(br#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#).unwrap();
    let request = Conversation {
        messages: vec![Message::User { parts: vec![Part::Text("How is the weather in Lisbon?".into())] }],
        tools: vec![text::Tool {
            name: "get_weather".into(),
            description: Some("The weather in a city".into()),
            parameters: schema.at("").object().unwrap().clone(),
        }],
        choice: Choice::Free,
        thinking: Thinking::Off,
        own: Default::default(),
    };
    let prompt = form.prompt(&request).unwrap();
    let mut forced = request.clone();
    forced.choice = Choice::This("get_weather".into());
    assert_eq!(form.prompt(&forced).unwrap(), prompt);
    let mut kwargs = request.clone();
    kwargs.thinking = Thinking::AsUsual;
    kwargs.own.set("enable_thinking", false);
    assert_eq!(form.prompt(&kwargs).unwrap(), prompt);
    kwargs.own.set("enable_thinking", true);
    kwargs.thinking = Thinking::Off;
    assert!(form.prompt(&kwargs).is_err());
    let tok = form.tokenizer().unwrap();
    // The tokenizer.json added-token entries mark the script, including tool calls.
    for (id, tag) in [(248045, "<|im_start|>"), (248058, "<tool_call>"), (248059, "</tool_call>"), (248069, "</think>")] {
        assert!(form.special(Word(id)));
        assert_eq!(form.spelling(Word(id)).unwrap(), tag.as_bytes());
    }
    for id in form.plain("Lisbon") {
        assert!(!form.special(id));
    }
    let mut plain = form.plain_reader(&[]);
    for &end in form.ends() {
        assert!(plain.read(&[end]).pieces.is_empty());
    }
    let bytes = prompt.iter().flat_map(|&w| tok.bytes(w).unwrap().iter().copied()).collect::<Vec<_>>();
    let rendered = String::from_utf8(bytes).unwrap();
    assert!(rendered.contains(r#"<tools>
{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>"#));
    let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nLisbon\n</parameter>\n</function>\n</tool_call>";
    let mut reader = form.reader(&request, &[]);
    let mut pieces = vec![];
    for word in form.plain(call) {
        pieces.extend(reader.read(&[word]).pieces);
    }
    assert!(matches!(pieces.first(), Some(Piece::Call{name,..}) if name=="get_weather"));
    assert_eq!(pieces.last(), Some(&Piece::CallEnds));
    let args: String = pieces.iter().filter_map(|p| if let Piece::Arguments(s) = p { Some(s.as_str()) } else { None }).collect();
    assert_eq!(json::parse(args.as_bytes()).unwrap(), json::object! {"city"=>"Lisbon"});
    assert!(reader.end().is_empty());
    let mut reader = form.reader(&request, &[]);
    let spoiled = call.replace("</function>", "");
    let mut output = reader.read(&form.plain(&spoiled)).pieces;
    output.extend(reader.end());
    assert!(output.iter().all(|p| matches!(p, Piece::Text(_))));
}
