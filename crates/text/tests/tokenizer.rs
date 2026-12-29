// SPDX-License-Identifier: Apache-2.0
#[path = "witness/check.rs"]
mod check;

use text::Tokenizer;
use units::Word;

const MUSE: &str = include_str!("data/muse.json");

#[test]
fn long_passage_preserves_multiword_splits() {
    // tokenizers.Tokenizer.from_file("muse.json"), add_special_tokens=False.
    let tok = Tokenizer::from_bytes(MUSE.as_bytes()).unwrap();
    let phrase = [52, 301, 88, 91, 24, 306, 267, 88, 80, 13].map(Word);
    assert_eq!(tok.encode(&"Hello, world!".repeat(3000)), phrase.repeat(3000));
}

/// A conversation that comes back with one turn more: the old turns' words are remembered, and they are the same as if each was split anew.
#[test]
fn passages_come_back_between_other_marks() {
    let tok = Tokenizer::from_bytes(MUSE.as_bytes()).unwrap();
    // as above
    let phrase = [52, 301, 88, 91, 24, 306, 267, 88, 80, 13].map(Word);
    let mark = tok.added_word("<|eot|>").unwrap();
    let mut talk = vec![];
    for turn in [5, 40, 2500, 40, 41, 1] {
        talk.push(turn);
        for _ in 0..2 {
            let text: Vec<_> = talk.iter().map(|n| "Hello, world!".repeat(*n)).collect();
            let words: Vec<_> = talk.iter().map(|n| phrase.repeat(*n)).collect();
            assert_eq!(tok.encode(&text.join("<|eot|>")), words.join(&mark), "{talk:?}");
        }
    }
    // the same bytes with their marks taken literally are another passage
    let both = ["Hello, world!".repeat(40), "Hello, world!".repeat(40)].join("<|eot|>");
    let literal = tok.encode_ordinary(&both);
    assert!(!literal.contains(&mark));
    assert_eq!(tok.encode_ordinary(&both), literal);
    assert_eq!(tok.encode(&both), [phrase.repeat(40), phrase.repeat(40)].join(&mark));
}

#[test]
fn real_vocabularies() {
    let tok = Tokenizer::from_bytes(MUSE.as_bytes()).unwrap();
    assert_eq!(tok.encode_with_special_tokens("!"), [Word(512), Word(13)]);
    assert_eq!(tok.encode("!"), [Word(13)]);
    assert!(tok.decode(&[Word(527)], false).is_err());
    let inkling = Tokenizer::from_bytes(include_bytes!("data/inkling2.json")).unwrap();
    // the second time what is long comes from memory
    for _ in 0..2 {
        check::words(&tok, include_bytes!("data/muse.words").as_slice());
        check::words(&inkling, include_bytes!("data/inkling2.words").as_slice());
    }
}

#[test]
fn refuse_unknown_parts() {
    for (original, bad, field) in [
        ("ByteLevel", "SomethingElse", "ByteLevel"),
        ("Isolated", "Removed", "behavior"),
        ("Regex", "NotRegex", "Regex"),
        (
            "\"normalizer\":null",
            "\"normalizer\":{\"type\":\"NFKC\"}",
            "normalizer",
        ),
        ("\"lstrip\":false", "\"lstrip\":true", "lstrip"),
        (
            "\"byte_fallback\":false",
            "\"byte_fallback\":true",
            "byte_fallback",
        ),
        ("\"dropout\":null", "\"other\":null", "other"),
        (
            "\"ignore_merges\":true",
            "\"ignore_merges\":true,\"drop\":7",
            "drop",
        ),
        ("\"type\":\"BPE\"", "\"type\":\"WordPiece\"", "BPE"),
        ("\"ids\":[512]", "\"ids\":[513]", "post_processor"),
    ] {
        let changed = MUSE.replacen(original, bad, 1);
        assert_ne!(MUSE, changed);
        let err = Tokenizer::from_bytes(changed.as_bytes()).expect_err("accepted spoiled file");
        assert!(
            err.to_string().contains(field),
            "{field} missing from {err}"
        );
    }
}
