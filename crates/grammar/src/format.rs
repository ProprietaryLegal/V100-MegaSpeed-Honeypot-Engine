// SPDX-License-Identifier: Apache-2.0
use std::net::{Ipv4Addr, Ipv6Addr};
#[derive(Clone, Copy)]
pub(crate) enum Format {
    Date,
    Time,
    Stamp,
    Email,
    Ipv6,
    Shape,
}
impl Format {
    pub fn read(s: &str) -> Option<(Self, String)> {
        let date = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])";
        let time =
            r"([01]\d|2[0-3]):[0-5]\d:([0-5]\d|60)(\.\d+)?([Zz]|[+-]([01]\d|2[0-3]):[0-5]\d)";
        let byte = r"(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)";
        let hex = "[0-9a-fA-F]";
        Some(match s {
            "date" => (Self::Date, date.into()),
            "time" => (Self::Time, time.into()),
            "date-time" => (Self::Stamp, format!("{date}[Tt]{time}")),
            "duration" => {
                let day = r"(\d+Y(\d+M(\d+D)?)?|\d+M(\d+D)?|\d+D)";
                let t = r"T(\d+H(\d+M(\d+S)?)?|\d+M(\d+S)?|\d+S)";
                (Self::Shape, format!(r"P(\d+W|{day}({t})?|{t})"))
            }
            "ipv4" => (Self::Shape, format!(r"({byte}\.){{3}}{byte}")),
            "ipv6" => (Self::Ipv6, "[0-9A-Fa-f:.]{2,45}".into()),
            "uuid" => (
                Self::Shape,
                format!("{hex}{{8}}(-{hex}{{4}}){{3}}-{hex}{{12}}"),
            ),
            "email" => {
                let atom = "[a-zA-Z0-9!#$%&'*+/=?^_\x60{|}~-]+";
                let label = "[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?";
                let quoted = r#""([\x20-\x21\x23-\x5b\x5d-\x7e]|\\[\x20-\x7e])*""#;
                (
                    Self::Email,
                    format!(
                        r"({atom}(\.{atom})*|{quoted})@({label}(\.{label})*|\[([Ii][Pp][Vv]6:)?[0-9a-fA-F:.]+\])"
                    ),
                )
            }
            _ => return None,
        })
    }
    pub fn prefix(&self, s: &str) -> bool {
        match self {
            Self::Date | Self::Stamp if s.len() == 9 => &s[5..7] != "02" || !s.ends_with('3'),
            Self::Date | Self::Stamp if s.len() >= 10 => date(&s[..10]),
            Self::Ipv6 => {
                !s.contains(":::")
                    && s.matches("::").count() <= 1
                    && s.split(':').all(|x| x.len() <= 4 || x.contains('.'))
            }
            _ => true,
        }
    }
    // Called only after the shape matched.
    pub fn valid(&self, s: &str) -> bool {
        match self {
            Self::Date => date(s),
            Self::Stamp => date(&s[..10]) && time(&s[11..]),
            Self::Time => time(s),
            Self::Ipv6 => s.parse::<Ipv6Addr>().is_ok(),
            Self::Email => {
                let (_, domain) = s.rsplit_once('@').unwrap();
                if let Some(ip) = domain.strip_prefix('[') {
                    let ip = ip.strip_suffix(']').unwrap();
                    if ip.to_ascii_lowercase().starts_with("ipv6:") {
                        ip[5..].parse::<Ipv6Addr>().is_ok()
                    } else {
                        ip.parse::<Ipv4Addr>().is_ok()
                    }
                } else {
                    domain.len() <= 253
                }
            }
            Self::Shape => true,
        }
    }
}
fn date(s: &str) -> bool {
    let y = s[..4].parse::<u32>().unwrap();
    let leap = y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    let days = match &s[5..7] {
        "02" => 28 + u32::from(leap),
        "04" | "06" | "09" | "11" => 30,
        _ => 31,
    };
    s[8..10].parse::<u32>().unwrap() <= days
}
fn time(s: &str) -> bool {
    if &s[6..8] != "60" {
        return true;
    }
    let minutes = |t: &str| t[..2].parse::<i32>().unwrap() * 60 + t[3..5].parse::<i32>().unwrap();
    let offset = if s.ends_with(['Z', 'z']) {
        0
    } else {
        let t = &s[s.len() - 6..];
        if let Some(t) = t.strip_prefix('-') {
            -minutes(t)
        } else {
            minutes(&t[1..])
        }
    };
    (minutes(s) - offset).rem_euclid(1440) == 1439
}
