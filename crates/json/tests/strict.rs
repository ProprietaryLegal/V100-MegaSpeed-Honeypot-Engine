// SPDX-License-Identifier: Apache-2.0
// https://www.rfc-editor.org/rfc/rfc8259 sections 2, 4, 6, 7 and 9.
use json::{Value, parse};

#[test]
fn reject_broken_or_ambiguous_documents() {
    let bad: &[&[u8]] = &[
        b"",
        b"true false",
        b"\x0c0",
        b"\xff",
        b"\"a\nb\"",
        br#""\v""#,
        br#""\ud800""#,
        br#""\ud800\u0000""#,
        br#""\uDC00""#,
        br#""\u!""#,
        br#"{"x":1,"\u0078":2}"#,
        br#"{"n":null,}"#,
        b"[0,]",
        b"[1 2]",
        b"NaN",
        b"Infinity",
        b"00",
        b"+1",
        b"--1",
        b"1.e2",
        b"1e-",
        b".5",
        b"01",
        b"1_",
        b"[]x",
        b"/* */null",
    ];
    for input in bad {
        assert!(parse(input).is_err(), "{input:?}");
    }
    for middle in ["0", ""] {
        let doc = format!("{}{middle}{}", "[".repeat(129), "]".repeat(129));
        assert!(parse(doc.as_bytes()).is_err());
    }
    let doc = format!("{}0{}", "[".repeat(128), "]".repeat(128));
    assert!(parse(doc.as_bytes()).is_ok());
}

#[test]
fn conversions_do_not_round_into_range() {
    for text in ["1.00000000000000001", "1e-999", "9223372036854775808", "0.99999999999999999", "-1e-999"] {
        assert!(parse(text.as_bytes()).unwrap().at("n").whole::<i64>().is_err(), "{text}");
    }
    for (text, value) in
        [("8.00", 8), ("0.008e3", 8), ("-880e-1", -88), ("-0e9999999999", 0), ("9223372036854775807.0", i64::MAX), ("-92233720368547758080e-1", i64::MIN)]
    {
        assert_eq!(parse(text.as_bytes()).unwrap().at("n").whole::<i64>().unwrap(), value);
    }
    assert!(parse(b"1e999").unwrap().at("temperature").real().is_err());
    assert!(parse(b"1e-999").unwrap().at("temperature").real().is_err());
    assert_eq!(parse(b"-0.00e-999").unwrap().at("temperature").real().unwrap(), 0.0);
    assert_eq!(parse(b"1e999").unwrap().to_string(), "1e999");
}

/// Short ones and long ones, on both sides of where they are kept in another way.
#[test]
fn a_number_is_written_as_it_was_read() {
    let digits = "1234567890".repeat(4);
    for length in 1..=40 {
        for text in [digits[..length].to_string(), format!("-{}", &digits[..length]), format!("{}.5e-7", &digits[..length])] {
            assert_eq!(parse(text.as_bytes()).unwrap().to_string(), text);
        }
    }
    assert_eq!(json::Value::from(u64::MAX).to_string(), "18446744073709551615");
    assert_eq!(json::Value::from(i64::MIN).to_string(), "-9223372036854775808");
    assert_eq!(json::Value::from(vec![0_u32, 7, 4_294_967_295]).to_string(), "[0,7,4294967295]");
}

#[test]
fn whole_numbers_are_written_as_everybody_writes_them() {
    let mut sizes = vec![0, u64::MAX, i64::MAX as u64, i64::MIN.unsigned_abs(), u32::MAX.into()];
    sizes.extend((0..20).flat_map(|k| { let ten = 10_u64.pow(k); [ten - 1, ten, ten + 1, 7 * (ten / 8)] }));
    for size in sizes {
        assert_eq!(Value::from(size).to_string(), size.to_string());
        for value in [size as i64, (size as i64).wrapping_neg()] {
            assert_eq!(Value::from(value).to_string(), value.to_string());
        }
        assert_eq!(Value::from(size as u32).to_string(), (size as u32).to_string());
        assert_eq!(Value::from(size as i32).to_string(), (size as i32).to_string());
        assert_eq!(Value::from(size as u8).to_string(), (size as u8).to_string());
        assert_eq!(Value::from(size as u16).to_string(), (size as u16).to_string());
        assert_eq!(Value::from(size as usize).to_string(), (size as usize).to_string());
    }
}

#[test]
fn a_list_of_numbers_is_written_like_a_list_of_values() {
    for numbers in [vec![], vec![0], vec![0, 9, 10, 99, 100, 101, 999, 1000, 200_007, 1_000_000, 4_294_967_295]] {
        let mut out = String::from("x");
        json::write_list(&mut out, numbers.iter().copied());
        assert_eq!(out, format!("x{numbers:?}").replace(' ', ""));
    }
}

#[test]
fn both_ways_to_write_a_value_agree() {
    let text = r#"{"a":[null,true,false,-1.50e3,18446744073709551616,"\u0001\n\"é"],"b":{},"c":[],"":[[1],{"x":"y"}]}"#;
    let value = parse(text.as_bytes()).unwrap();
    assert_eq!((value.to_string(), value.written()), (text.to_string(), text.to_string()));
}
