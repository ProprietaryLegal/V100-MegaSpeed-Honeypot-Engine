// SPDX-License-Identifier: Apache-2.0
use grammar::{Grammar, Words};
use text::Tokenizer;
use units::Word;

fn parse(s: &str) -> json::Value {
    json::parse(s.as_bytes()).unwrap()
}
fn schema(s: &str) -> Grammar {
    Grammar::json_schema(&parse(s)).unwrap()
}
fn muse() -> Tokenizer {
    Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap()
}

fn check(g: &Grammar, good: &[&str], bad: &[&str]) {
    let tok = muse();
    let words = Words::new(&tok);
    let start = g.start(&words);
    let mut mask = vec![!0; tok.vocab_size().div_ceil(64)];
    for &answer in good.iter().chain(bad) {
        let mut s = start.clone();
        let mut live = true;
        for w in tok.encode(answer) {
            s.may(&mut mask);
            let i = w.0 as usize;
            let next = s.take(w);
            assert_eq!(
                mask[i / 64] >> (i % 64) & 1 == 1,
                next.is_some(),
                "{answer} {w:?}"
            );
            if let Some(n) = next {
                s = n
            } else {
                live = false;
                break;
            }
        }
        assert_eq!(live && s.can_end(), good.contains(&answer), "{answer}");
    }
}

#[test]
fn choices_and_drafts() {
    let tok = muse();
    let w = Words::new(&tok);
    let g = Grammar::one_of(&["Monday", "Mon", "More"]).unwrap();
    let s = g.start(&w);
    assert_eq!(s.forced(), b"Mo");
    assert!(s.take(Word(u32::MAX)).is_none());
    assert!(s == s.clone());
    let mut mask = vec![!0; w.mask_len()];
    s.may(&mut mask);
    for i in 0..tok.vocab_size() {
        let word = Word(i as u32);
        let prefix = tok.bytes(word).unwrap();
        assert_eq!(
            (mask[i / 64] >> (i % 64)) & 1 == 1,
            [b"Monday".as_slice(), b"More"]
                .iter()
                .any(|x| x.starts_with(prefix))
        );
    }
    check(&g, &["Monday", "Mon", "More"], &["M", "Months", "Monday "]);
}

#[test]
fn expressions() {
    check(
        &Grammar::regex(r"^(?:ab|c[0-9]{2,4})+🌍?$").unwrap(),
        &["ab", "c1234ab🌍"],
        &["", "abx", "c1", "c12345", "c三三"],
    );
    assert!(Grammar::regex("(a)\\1").is_err());
    assert!(Grammar::regex("[z-a]").is_err());
}
#[test]
fn structured() {
    check(
        &Grammar::json_object(),
        &["{}", " \n{\"🌍\":[-0.123e-7,true,null,{}]}\t"],
        &[
            "[]",
            "{\"k\":1,}",
            "{\"k\":0,\"k\":1}",
            "{\"a\":\"\\udfff\"}",
        ],
    );
    let g = schema(
        r#"{"type":"object","properties":{"x":{"type":"array","items":{"type":"integer","minimum":-3,"maximum":4},"minItems":1,"maxItems":2},"a":{"enum":[null,"🌍"]}},"required":["x"],"additionalProperties":false}"#,
    );
    check(
        &g,
        &[
            r#"{"x":[-3,4],"a":null}"#,
            r#"{"a":"\uD83C\uDF0D","\u0078":[40e-1]}"#,
        ],
        &[
            "{}",
            r#"{"x":[]}"#,
            r#"{"x":[4.001]}"#,
            r#"{"x":[3,0,3]}"#,
            r#"{"x":[-4]}"#,
            r#"{"z":1,"x":[1]}"#,
        ],
    );
    let tok = muse();
    let words = Words::new(&tok);
    let s = g.start(&words);
    for bad in [r#"{"z"#, r#"{"x":[1,2,"#, r#"{"a":"x"#] {
        assert!(
            tok.encode(bad)
                .into_iter()
                .try_fold(s.clone(), |s, w| s.take(w))
                .is_none()
        );
    }
}

#[test]
fn composition() {
    let g = schema(
        r##"{"$defs":{"node":{"anyOf":[{"type":"null"},{"type":"array","minItems":1,"items":{"$ref":"#/$defs/node"}}]}},"$ref":"#/$defs/node"}"##,
    );
    check(&g, &["null", "[null,[[null]]]"], &["[]", "[0]", "[[true]]"]);
    check(
        &schema(
            r#"{"type":"object","allOf":[{"properties":{"a":{"const":true}}},{"required":["a"]}]}"#,
        ),
        &[r#"{"a":true}"#],
        &["{}", r#"{"a":false}"#],
    );
    check(
        &schema(r#"{"oneOf":[{"type":"string"},{"type":"number","exclusiveMinimum":2}]}"#),
        &["\"\"", "2.00000000000000001"],
        &["2", "-3"],
    );
    assert!(
        Grammar::json_schema(&parse(
            r#"{"oneOf":[{"type":"number"},{"type":"integer"}]}"#
        ))
        .is_err()
    );
    let err = Grammar::json_schema(&parse(r#"{"properties":{"x":{"not":{}}}}"#))
        .err()
        .unwrap();
    assert_eq!(err.way, "$.properties.x.not");
}
#[test]
fn decoded() {
    check(
        &schema(r#"{"type":"string","pattern":"^a.🌍$","minLength":3,"maxLength":3}"#),
        &[r#""a\u00e9🌍""#],
        &[r#""a🌍""#, r#""x23🌍""#, r#""a\n🌍""#],
    );
    check(
        &schema(r#"{"type":"string","format":"date"}"#),
        &[r#""2024-02-29""#],
        &[r#""2023-02-29""#, r#""2024-04-31""#],
    );
}

#[test]
fn muse_channels() {
    use text::{Choice, Conversation, Form, Piece, Thinking, Tool};
    let params = parse(
        r#"{"type":"object","properties":{"q":{"type":"string","enum":["true","a \"quote\""]},"extra":{"type":"array","items":{"type":"boolean"}}},"required":["q","extra"],"additionalProperties":false}"#,
    );
    let tool = Tool {
        name: "count".into(),
        description: None,
        parameters: params.at("").object().unwrap().clone(),
    };
    let call = Grammar::muse_tool(&tool).unwrap();
    let before = " to=self<|message|>Plan 🌍<|eom|><|start|>assistant to=commentary<|message|>Checking<|eom|><|start|>assistant";
    let good = format!(
        "{before} to=count<|message|><atem:function_calls>\n<atem:invoke name=\"count\">\n<atem:parameter name=\"q\">true</atem:parameter>\n<atem:parameter name=\"extra\">[false]</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    );
    check(
        &call,
        &[&good],
        &[
            &good.replace("true", "false"),
            &good.replace("[false]", "[42]"),
            &good.replace("count", "other"),
            &good.replace("\"extra\"", "\"q\""),
        ],
    );
    let tok = muse();
    let ids = tok.encode(&good);
    let direct = Grammar::muse_call(&tool).unwrap();
    let body = good.strip_prefix(before).unwrap();
    check(&direct, &[body], &[&good, &body.replace("\n<atem:parameter", "\n <atem:parameter"), &body.replace("true", "false")]);
    let form = text::form("muse", tok).unwrap();
    let convo = Conversation {
        messages: vec![text::Message::User {
            parts: vec![text::Part::Text("Please count.".into())],
        }],
        tools: vec![tool],
        choice: Choice::Some,
        thinking: Thinking::AsUsual,
        own: json::Object::default(),
    };
    form.prompt(&convo).unwrap();
    let mut reader = form.reader(&convo, &[]);
    let mut pieces = vec![];
    for id in ids {
        pieces.extend(reader.read(&[id]).pieces)
    }
    pieces.extend(reader.end());
    assert!(pieces.contains(&Piece::CallEnds));
    let args: String = pieces
        .iter()
        .filter_map(|p| {
            if let Piece::Arguments(a) = p {
                Some(a.as_str())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(parse(&args), parse(r#"{"q":"true","extra":[false]}"#));
    let final_g = Grammar::json_object().muse_final().unwrap();
    check(
        &final_g,
        &[&format!("{before} to=user<|message|>{{}}")],
        &[
            &good,
            &format!("{before} to=user<|message|>[]"),
            r#" to=user<|message|>{"x":"<|eom|>"}"#,
        ],
    );
}

#[test]
fn constraints() {
    check(
        &schema(r#"{"type":"integer","minimum":1,"maximum":12}"#),
        &["1", "12", "1.2e1", "0.001e3"],
        &["1.2", "0", "13", "12e1"],
    );
    check(
        &schema(
            r#"{"oneOf":[{"type":"object","required":["tag"],"properties":{"tag":{"const":"a"}}},{"type":"object","required":["tag"],"properties":{"tag":{"const":"b"}}}]}"#,
        ),
        &[r#"{"tag":"a"}"#],
        &["{}", r#"{"tag":"x"}"#],
    );
    check(
        &schema(r#"{"pattern":"[ab]+","maxLength":3}"#),
        &["\"cab\"", "\"ba\""],
        &["\"xyz\"", "\"aaaa\""],
    );
    check(
        &schema(r#"{"type":"object","additionalProperties":{"type":"integer"},"required":["k"]}"#),
        &[r#"{"k":1}"#],
        &[r#"{"k":null}"#],
    );
    for bad in [
        r##"{"$ref":"#"}"##,
        r##"{"$ref":"#/$defs/missing"}"##,
        r#"{"format":"unknown"}"#,
        r#"{"items":{"type":"wrong"}}"#,
    ] {
        assert!(Grammar::json_schema(&parse(bad)).is_err());
    }
}

#[test]
fn sixteen_drafts() {
    let tok = muse();
    let words = Words::new(&tok);
    let prefixes: Vec<_> = (0..16).map(|i| format!("{i:x}={i:x}")).collect();
    let choices: Vec<_> = prefixes.iter().map(String::as_str).collect();
    let s = Grammar::one_of(&choices).unwrap().start(&words);
    let drafts: Vec<_> = prefixes
        .iter()
        .map(|p| s.take(tok.encode(&p[..1])[0]).unwrap())
        .collect();
    let mut rows = vec![u64::MAX; words.mask_len() * 16];
    for (draft, row) in drafts.iter().zip(rows.chunks_exact_mut(words.mask_len())) {
        draft.may(row)
    }
    for (i, (draft, row)) in drafts
        .iter()
        .zip(rows.chunks_exact(words.mask_len()))
        .enumerate()
    {
        let suffix = &prefixes[i].as_bytes()[1..];
        assert_eq!(draft.forced(), suffix);
        for n in 0..tok.vocab_size() {
            assert_eq!(
                row[n / 64] >> (n % 64) & 1 == 1,
                suffix.starts_with(tok.bytes(Word(n as u32)).unwrap())
            )
        }
    }
}

#[test]
fn intersect_and_repeat() {
    check(
        &schema(
            r#"{"type":"object","required":["n"],"allOf":[{"properties":{"n":{"type":"integer"}}},{"properties":{"n":{"minimum":1}}},{"properties":{"n":{"maximum":9}}}]}"#,
        ),
        &[r#"{"n":4}"#],
        &[r#"{"n":0}"#, r#"{"n":10}"#, r#"{"n":3.1}"#],
    );
    check(
        &Grammar::regex("(a*|b)c").unwrap(),
        &["bc", "aaac", "c"],
        &["abc", "aabc"],
    );
}
#[test]
fn no_dead_branch() {
    let tok = muse();
    let words = Words::new(&tok);
    let impossible = |g: Grammar, text: &str| {
        assert!(
            tok.encode(text)
                .into_iter()
                .try_fold(g.start(&words), |s, w| s.take(w))
                .is_none(),
            "{text}"
        )
    };
    impossible(
        schema(r#"{"type":"string","pattern":"^(a|bc)$","minLength":2}"#),
        r#""a"#,
    );
    impossible(
        schema(r#"{"type":"integer","exclusiveMinimum":1,"maximum":2}"#),
        "1",
    );
    impossible(
        schema(r#"{"type":"string","format":"date"}"#),
        r#""2023-02-3"#,
    );
    impossible(schema(r#"{"type":"string","enum":["\ue000"]}"#), r#""\ud"#);
}

#[test]
fn pointers_and_regex_drafts() {
    let tok = muse();
    let w = Words::new(&tok);
    assert_eq!(
        Grammar::regex("(yes|yesterday)")
            .unwrap()
            .start(&w)
            .forced(),
        b"yes"
    );
    check(
        &schema(r##"{"$defs":{"#": {"type":"null"}},"$ref":"#/$defs/%23"}"##),
        &["null"],
        &["[]"],
    );
    check(
        &schema(r##"{"prefixItems":[{"type":"string"},{"$ref":"#/prefixItems/0"}]}"##),
        &["[]", r#"["a","b"]"#],
        &[r#"["a",4]"#],
    );
    check(&schema(r#"{"enum":[]}"#), &[], &["0", "true", "{}"]);
}
