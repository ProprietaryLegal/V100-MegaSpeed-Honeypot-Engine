// SPDX-License-Identifier: Apache-2.0
use Piece::*;
use text::{ChatForm, Choice, Conversation, Form, Piece, Reader, Thinking, Tokenizer, Tool, form};
use units::Word;

fn load(name: &str) -> ChatForm {
    let bytes = match name {
        "muse" => include_bytes!("data/muse.json").as_slice(),
        "inkling2" => include_bytes!("data/inkling2.json").as_slice(),
        _ => unreachable!(),
    };
    form(name, Tokenizer::from_bytes(bytes).unwrap()).unwrap()
}

fn chat() -> Conversation {
    Conversation {
        messages: vec![],
        thinking: Thinking::AsUsual,
        choice: Choice::Free,
        own: Default::default(),
        tools: vec![Tool {
            name: "count".into(),
            description: None,
            parameters: json::object! {
                "properties"=>json::object!{
                    "q"=>json::object!{"type"=>"string"},
                    "n"=>json::object!{"type"=>"integer"},
                }
            }
            .at("")
            .object()
            .unwrap()
            .clone(),
        }],
    }
}
fn together(items: &[Piece]) -> Vec<Piece> {
    let mut result = Vec::new();
    for p in items {
        match (result.last_mut(), p) {
            (Some(Text(a)), Text(b))
            | (Some(Thinking(a)), Thinking(b))
            | (Some(Arguments(a)), Arguments(b)) => a.push_str(b),
            _ => result.push(p.clone()),
        }
    }
    result
}
fn run(mut reader: Box<dyn Reader>, chunks: &[&[Word]]) -> (Vec<Piece>, Vec<String>) {
    let mut got = vec![];
    let mut halted = vec![];
    for chunk in chunks {
        let heard = reader.read(chunk);
        got.extend(heard.pieces);
        halted.extend(heard.stopped);
    }
    got.extend(reader.end());
    assert!(reader.end().is_empty());
    (got, halted)
}
fn cuts(f: &ChatForm, raw: &str, expected: Vec<Piece>) {
    let ids = f.plain(raw);
    let read = || f.reader(&chat(), &[]);
    let whole = run(read(), &[&ids]);
    assert_eq!(together(&whole.0), expected);
    assert_eq!(run(read(), &ids.chunks(1).collect::<Vec<_>>()), whole);
    for i in 0..=ids.len() {
        assert_eq!(run(read(), &[&ids[..i], &ids[i..]]), whole, "cut {i}");
    }
}

#[test]
fn nobody_sees_the_set_phrases_of_muse_and_its_own_template_writes_them() {
    let form = load("muse");
    let template: Vec<String> = include_str!("data/muse.chats").lines().map(|row| {
        let row = json::parse(row.as_bytes()).unwrap();
        row.at("row").list().unwrap()[3].text().unwrap().into()
    }).collect();
    let phrases = form.phrases();
    assert_eq!(phrases.len(), 3);
    for phrase in phrases {
        let text = form.tokenizer().unwrap().decode(&phrase, false).unwrap();
        assert!(template.iter().any(|chat| chat.contains(&text)), "{text}");
        assert!(form.special(phrase[0]), "{text} begins with a word that can stand in any text");
        // The prompt ends with the first words of a passage, or the thoughts stand before all of them.
        let (before, answer, shown) = match text.strip_prefix("<|start|>assistant") {
            Some(rest) => ("", form.plain(rest), vec![]),
            None => (" to=self<|message|>So.", phrase.clone(), vec![Thinking("So.".into())]),
        };
        assert!(phrase.ends_with(&answer), "{text}");
        assert_eq!(together(&run(form.reader(&chat(), &[]), &[&form.plain(before), &answer]).0), shown, "{text}");
    }
    assert!(load("inkling2").phrases().is_empty());
}

#[test]
fn muse() {
    let f = load("muse");
    cuts(
        &f,
        " to=self<|message|>2 + 2<|eom|><|start|>assistant to=commentary<|message|>🙂<|eom|><|start|>assistant to=user<|message|>four<|eot|>not part",
        vec![Thinking("2 + 2".into()), Text("🙂four".into())],
    );
    cuts(
        &f,
        " to=user<|message|>The literal <atem:fun and <|m are here.",
        vec![Text("The literal <atem:fun and <|m are here.".into())],
    );
    cuts(
        &f,
        concat!(
            " to=count<|message|><atem:function_calls>\n<atem:invoke name=\"count\">\n",
            "<atem:parameter name=\"q\"> 012 </atem:parameter>\n",
            "<atem:parameter name=\"n\">123456789012345678901</atem:parameter>\n",
            "<atem:parameter name=\"a&amp;b\">[null,true]</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=count<|message|><atem:function_calls><atem:invoke name='count'></atem:invoke></atem:function_calls><|eot|>"
        ),
        vec![
            Call {
                id: "call_1".into(),
                name: "count".into(),
            },
            Arguments(r#"{"q":" 012 ","n":123456789012345678901,"a&b":[null,true]}"#.into()),
            CallEnds,
            Call {
                id: "call_2".into(),
                name: "count".into(),
            },
            Arguments("{}".into()),
            CallEnds,
        ],
    );
    cuts(
        &f,
        "<|start|>assistant to=user<|message|>a\u{fffd}漢🛶",
        vec![Text("a\u{fffd}漢🛶".into())],
    );
}

#[test]
fn inkling() {
    let f = load("inkling2");
    cuts(
        &f,
        concat!(
            "<|message_model|><|content_thinking|>why<|end_message|>",
            "<|message_model|><|content_text|>🌺<|end_message|>",
            r#"<|message_model|>count<|content_invoke_tool_json|>{"name":"count","args":{"n":1,"s":"}\"","a":[{}]}}<|end_message|><|content_model_end_sampling|>"#
        ),
        vec![
            Thinking("why".into()),
            Text("🌺".into()),
            Call {
                id: "call_1".into(),
                name: "count".into(),
            },
            Arguments(r#"{"n":1,"s":"}\"","a":[{}]}"#.into()),
            CallEnds,
        ],
    );
}

#[test]
fn words_arrive_before_the_end() {
    let f = load("muse");
    let mut r = f.reader(&chat(), &[]);
    assert_eq!(
        together(&r.read(&f.plain(" to=user<|message|>Yes")).pieces),
        [Text("Yes".into())]
    );
    let mut r = f.reader(&chat(), &[]);
    let start = " to=count<|message|><atem:function_calls><atem:invoke name=\"count\"><atem:parameter name=\"q\">true</atem:parameter>\n<atem:parameter name=\"n\">";
    let pieces = together(&r.read(&f.plain(start)).pieces);
    assert_eq!(
        pieces[0],
        Call {
            id: "call_1".into(),
            name: "count".into()
        }
    );
    assert!(matches!(&pieces[1],Arguments(s) if s.contains(r#""q":"true""#)));
    assert!(!r.end().contains(&CallEnds));
    let f = load("inkling2");
    let mut r = f.reader(&chat(), &[]);
    let pieces = together(
        &r.read(&f.plain(
            r#"<|message_model|>count<|content_invoke_tool_json|>{"name":"count","args":{"n":4"#,
        ))
        .pieces,
    );
    assert_eq!(
        pieces,
        [
            Call {
                id: "call_1".into(),
                name: "count".into()
            },
            Arguments("{\"n\":4".into())
        ]
    );
    assert!(!r.end().contains(&CallEnds));
}

#[test]
fn stops_and_partial_utf8() {
    let f = load("muse");
    let raw = " to=user<|message|>x🙂 αβγhello";
    let ids = f.plain(raw);
    let read = || f.reader(&chat(), &["βγ".into(), "αβγ".into()]);
    let whole = run(read(), &[&ids]);
    assert_eq!(together(&whole.0), [Text("x🙂 ".into())]);
    assert_eq!(whole.1, ["αβγ"]);
    for i in 0..=ids.len() {
        assert_eq!(run(read(), &[&ids[..i], &ids[i..]]), whole);
    }
    let mut r = f.plain_reader(&["abc".into()]);
    assert!(r.read(&f.plain("ab")).pieces.is_empty());
    assert_eq!(r.end(), [Text("ab".into())]);
    let mut r = f.plain_reader(&["abc".into()]);
    assert!(r.read(&f.plain("ab")).pieces.is_empty());
    assert_eq!(
        together(&r.read(&f.plain("d")).pieces),
        [Text("abd".into())]
    );
    let emoji = f.plain("🌺");
    assert!(emoji.len() > 1);
    for i in 1..emoji.len() {
        let mut r = f.plain_reader(&[]);
        assert!(r.read(&emoji[..i]).pieces.is_empty());
        assert!(r.end().is_empty());
    }
    let mut r = f.plain_reader(&[]);
    assert_eq!(
        together(&r.read(&f.plain("<|message|>�")).pieces),
        [Text("<|message|>�".into())]
    );
}

#[test]
fn literal_markup_is_text_in_user_and_commentary_channels() {
    let f = load("muse");
    let markup =
        r#"<atem:function_calls><atem:invoke name="count"></atem:invoke></atem:function_calls>"#;
    for to in ["user", "commentary"] {
        cuts(
            &f,
            &format!(" to={to}<|message|>Example: {markup}"),
            vec![Text(format!("Example: {markup}"))],
        );
    }
}

#[test]
fn explicit_stop_can_cross_the_end_word() {
    let f = load("muse");
    let mut r = f.plain_reader(&["done<|eot|>".into()]);
    let got = r.read(&f.plain("Before done<|eot|>after"));
    assert_eq!(got.stopped.as_deref(), Some("done<|eot|>"));
    assert_eq!(together(&got.pieces), [Text("Before ".into())]);
    assert!(r.end().is_empty());
}

#[test]
fn long_string_argument_is_streamed_before_the_closing_tag() {
    let f = load("muse");
    let mut r = f.reader(&chat(), &[]);
    let prefix = r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="q">"#;
    let mut events = r.read(&f.plain(prefix)).pieces;
    let body = "first \"line\"🌊\n".repeat(300);
    events.extend(r.read(&f.plain(&body)).pieces);
    assert!(matches!(&together(&events)[1],Arguments(s) if s.contains("🌊\\n")));
    let tail = "</atem:para";
    events.extend(r.read(&f.plain(tail)).pieces);
    events.extend(
        r.read(&f.plain("meter> here</atem:parameter></atem:invoke></atem:function_calls>"))
            .pieces,
    );
    let joined = together(&events);
    let Arguments(s) = &joined[1] else {
        panic!("missing arguments")
    };
    assert_eq!(
        json::parse(s.as_bytes()).unwrap(),
        json::object! {"q"=>format!("{body}</atem:parameter> here")}
    );
    assert_eq!(joined.last(), Some(&CallEnds));
}

#[test]
fn malformed_tool_calls_never_leave_an_unclosed_call() {
    enum Want<'a> {
        Breaks(&'a str),
        Whole(&'a str),
        None,
    }
    let check = |name: &str, raw: &str, want: Want<'_>, tail_text: &str| {
        let f = load(name);
        let (pieces, _) = run(f.reader(&chat(), &[]), &[&f.plain(raw)]);
        let mut open = false;
        let mut args = String::new();
        let mut ended = Vec::new();
        let mut broken = Vec::new();
        let mut text = String::new();
        for piece in &pieces {
            match piece {
                Call { .. } => {
                    assert!(!open, "{name}: opened a second call without closing the first: {pieces:?}");
                    open = true;
                    args.clear();
                }
                Arguments(s) => {
                    assert!(open, "{name}: arguments outside a call: {pieces:?}");
                    args.push_str(s);
                }
                CallEnds => {
                    assert!(open, "{name}: unexpected CallEnds: {pieces:?}");
                    assert!(
                        matches!(json::parse(args.as_bytes()), Ok(json::Value::Object(_))),
                        "{name}: closed call arguments are not a JSON object: {args:?} in {pieces:?}"
                    );
                    ended.push(std::mem::take(&mut args));
                    open = false;
                }
                CallBreaks(s) => {
                    assert!(open, "{name}: unexpected CallBreaks outside a call: {pieces:?}");
                    broken.push(s.clone());
                    args.clear();
                    open = false;
                }
                Text(s) => {
                    assert!(!open, "{name}: emitted text while a tool call remained open: {pieces:?}");
                    text.push_str(s);
                }
                Thinking(_) => {
                    assert!(!open, "{name}: emitted thinking while a tool call remained open: {pieces:?}");
                }
            }
        }
        assert!(!open, "{name}: reader ended at EOS with a tool call still open: {pieces:?}");
        assert_eq!(text, tail_text, "{name}: unexpected text for {raw:?}: {pieces:?}");
        match want {
            Want::Breaks(expected) => {
                assert!(ended.is_empty(), "{name}: broken call must never emit CallEnds for {raw:?}: {pieces:?}");
                assert_eq!(broken, vec![expected], "{name}: wrong CallBreaks payload for {raw:?}: {pieces:?}");
            }
            Want::Whole(expected) => {
                assert!(broken.is_empty(), "{name}: whole call must not emit CallBreaks for {raw:?}: {pieces:?}");
                assert_eq!(ended, vec![expected], "{name}: wrong whole call arguments for {raw:?}: {pieces:?}");
            }
            Want::None => {
                assert!(ended.is_empty() && broken.is_empty(), "{name}: unexpected call for {raw:?}: {pieces:?}");
            }
        }
    };

    check(
        "muse",
        r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><bad></atem:function_calls>sorry<|eot|>"#,
        Want::Breaks(r#"<atem:invoke name="count"><bad>"#),
        "sorry",
    );
    check(
        "muse",
        r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="q">a</atem:parameter><atem:parameter name="q">b</atem:parameter></atem:invoke></atem:function_calls>done<|eot|>"#,
        Want::Breaks(r#"<atem:invoke name="count"><atem:parameter name="q">a</atem:parameter><atem:parameter name="q">"#),
        "done",
    );
    check(
        "muse",
        r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="q">open<|eot|>"#,
        Want::Breaks(r#"<atem:invoke name="count"><atem:parameter name="q">open"#),
        "",
    );
    check(
        "muse",
        r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="n"><|eot|>"#,
        Want::Breaks(r#"<atem:invoke name="count"><atem:parameter name="n">"#),
        "",
    );
    check(
        "muse",
        r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="q">a</atem:parameter><|eot|>"#,
        Want::Breaks(r#"<atem:invoke name="count"><atem:parameter name="q">a</atem:parameter>"#),
        "",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","arguments":bad<|end_message|>sorry"#,
        Want::None,
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","arguments":bad<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::None,
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{bad}}<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Breaks(r#"{"name":"count","args":{bad}"#),
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"n":bad}}<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Breaks(r#"{"name":"count","args":{"n":bad}"#),
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"n":1,"n":2}}<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Breaks(r#"{"name":"count","args":{"n":1,"n":2}"#),
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"n":1}junk<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Whole(r#"{"n":1}"#),
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"n":4,"q":"hi\uD83D<|content_model_end_sampling|>"#,
        Want::Breaks(r#"{"name":"count","args":{"n":4,"q":"hi\uD83D"#),
        "",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"n":4<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Breaks(r#"{"name":"count","args":{"n":4"#),
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"n":1}<|content_model_end_sampling|>"#,
        Want::Whole(r#"{"n":1}"#),
        "",
    );
    // Within quotes the mark is text: a file about this very format.
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"q":"it ends with <|end_message|>, always"}}<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Whole(r#"{"q":"it ends with <|end_message|>, always"}"#),
        "sorry",
    );
    check(
        "inkling2",
        r#"<|content_invoke_tool_json|>{"name":"count","args":{"q":"never closed<|end_message|>sorry<|content_model_end_sampling|>"#,
        Want::Breaks(r#"{"name":"count","args":{"q":"never closed<|end_message|>sorry"#),
        "",
    );
}
