// SPDX-License-Identifier: Apache-2.0
//! Calendar Events.list with repeated query fields represented by arrays.
//! https://developers.google.com/workspace/calendar/api/v3/reference/events/list
use grammar::{Grammar, Words};
use std::{hint::black_box, time::Instant};
use talk::Form;
use text::Tokenizer;

fn main() {
    let tok = Tokenizer::load(std::env::args().nth(1).expect("Muse tokenizer")).unwrap();
    let words = Words::new(&tok);
    assert_eq!(words.mask_len() * 8, 25256);
    let schema = json::parse(br#"{"type":"object","required":["calendarId"],"additionalProperties":false,"properties":{
        "calendarId":{"type":"string"},"alwaysIncludeEmail":{"type":"boolean"},"fields":{"type":"string"},
        "eventTypes":{"type":"array","items":{"type":"string","enum":["birthday","default","focusTime","fromGmail","outOfOffice","workingLocation"]}},
        "iCalUID":{"type":"string"},"maxAttendees":{"type":"integer"},"maxResults":{"type":"integer"},
        "orderBy":{"type":"string","enum":["startTime","updated"]},"pageToken":{"type":"string"},
        "privateExtendedProperty":{"type":"array","items":{"type":"string"}},"q":{"type":"string"},
        "sharedExtendedProperty":{"type":"array","items":{"type":"string"}},"showDeleted":{"type":"boolean"},
        "showHiddenInvitations":{"type":"boolean"},"singleEvents":{"type":"boolean"},"syncToken":{"type":"string"},
        "timeMax":{"type":"string"},"timeMin":{"type":"string"},"timeZone":{"type":"string"},"updatedMin":{"type":"string"}
    }}"#).unwrap();
    let tool = text::Tool {
        name: "list_events".into(),
        description: None,
        parameters: schema.at("").object().unwrap().clone(),
    };
    let g = Grammar::muse_tool(&tool).unwrap();
    let mut text = " to=list_events<|message|><atem:function_calls>\n<atem:invoke name=\"list_events\">".to_string();
    for (key, body) in [
        ("calendarId", "primary"),
        ("singleEvents", "true"),
        ("orderBy", "startTime"),
        ("eventTypes", r#"["default","focusTime"]"#),
        ("timeZone", "America/New_York"),
        ("maxResults", "20"),
    ] {
        text.push_str(&format!("\n<atem:parameter name=\"{key}\">{body}</atem:parameter>"));
    }
    text.push_str("\n</atem:invoke>\n</atem:function_calls>");
    let ids = tok.encode(&text);
    if std::env::args().nth(2).as_deref() == Some("--check") {
        // The byte parser is the oracle for trie shortcuts, over every ID
        // including control strings and UTF-8 fragments.
        for grammar in [&g, &Grammar::muse_call(&tool).unwrap()] {
            let mut state = grammar.start(&words);
            for &word in &ids {
                if matches!(
                    tok.decode(&[word], false).unwrap().as_str(),
                    "calendar" | "primary" | "default" | "America" | "</" | "<" | "atem"
                ) {
                    let mut bits = vec![0; words.mask_len()];
                    state.may(&mut bits);
                    for i in 0..tok.vocab_size() {
                        let id = talk::Word(i as u32);
                        assert_eq!(
                            bits[i / 64] >> (i % 64) & 1 != 0,
                            state.take(id).is_some(),
                            "before {word:?} at {i}"
                        );
                    }
                }
                state = state.take(word).unwrap();
            }
            assert!(state.can_end());
        }
        println!("all IDs checked at tag, argument and enum boundaries");
    }
    let mut times = [vec![], vec![]];
    for _ in 0..5 {
        let mut form = Form::start(&words, std::slice::from_ref(&g));
        for row in ids.chunks(8) {
            for sample in &mut times {
                let mut next = form.clone();
                let start = Instant::now();
                for &word in row {
                    let bits = black_box(next.may(&[]));
                    assert_ne!(bits[word.0 as usize / 64] >> (word.0 % 64) & 1, 0, "{word:?}");
                    next = next.take(word).unwrap();
                }
                if row.len() == 8 {
                    sample.push(start.elapsed().as_nanos())
                }
            }
            for &word in row {
                form = form.take(word).unwrap()
            }
        }
        assert!(form.can_end());
    }
    for (name, mut sample) in ["cold", "repeat"].into_iter().zip(times) {
        sample.sort_unstable();
        let n = sample.len();
        println!(
            "{name} 8 rows ns n={n} median={} p95={} max={}",
            sample[n / 2],
            sample[n * 95 / 100],
            sample[n - 1]
        );
        assert!(sample[n * 95 / 100] < 500_000, "cards waiting on masks");
    }
}
