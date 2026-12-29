// SPDX-License-Identifier: Apache-2.0
use std::io::BufRead;
use text::Tokenizer;
use units::Word;

pub fn words(tokenizer: &Tokenizer, rows: impl BufRead) -> usize {
    let mut count = 0;
    for row in rows.lines() {
        let row = row.unwrap();
        let data = json::parse(row.as_bytes()).unwrap();
        let fields = data.at("words").list().unwrap();
        let ids: Vec<_> = fields[1]
            .list()
            .unwrap()
            .iter()
            .map(|v| Word(v.whole().unwrap()))
            .collect();
        count += 1;
        if let json::Value::Text(s) = fields[0].value {
            let mut at = 0;
            let got: Vec<_> = tokenizer
                .split(s)
                .into_iter()
                .map(|part| {
                    at += part.chars().count();
                    at
                })
                .collect();
            let want: Vec<usize> = fields[2]
                .list()
                .unwrap()
                .iter()
                .map(|v| v.whole().unwrap())
                .collect();
            assert_eq!(got, want, "row {count}, split {s:?}");
            assert_eq!(tokenizer.encode(s), ids, "row {count}, encode {s:?}");
        }
        for skip in [false, true] {
            let want = fields[3 + usize::from(skip)].text().unwrap();
            assert_eq!(
                tokenizer.decode(&ids, skip).unwrap(),
                want,
                "row {count}, decode {ids:?}, skip={skip}"
            );
        }
    }
    assert!(count > 0);
    count
}
