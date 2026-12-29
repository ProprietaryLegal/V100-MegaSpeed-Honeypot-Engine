// SPDX-License-Identifier: Apache-2.0
//! Transformers' strftime_now uses local time. Read the system's TZif table once.
//! No process, network, locale library or time-zone guess in the prompt path.

use super::{Unreadable, bad};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) fn today() -> Result<String, Unreadable> {
    static ZONE: OnceLock<Result<Zone, String>> = OnceLock::new();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| bad("current_date", e.to_string()))?
        .as_secs() as i64;
    let zone = ZONE
        .get_or_init(Zone::load)
        .as_ref()
        .map_err(|s| bad("current_date", s))?;
    let offset = zone.offset(now).ok_or_else(|| {
        bad(
            "current_date",
            "outside system zone table; supply current_date",
        )
    })?;
    let mut days = (now + i64::from(offset)).div_euclid(86400);
    let mut year = 1970;
    let leap = |y| i64::from(y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    while days >= 365 + leap(year) {
        days -= 365 + leap(year);
        year += 1;
    }
    for (month, length) in [31, 28 + leap(year), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        .into_iter()
        .enumerate()
    {
        if days < length {
            return Ok(format!("{year:04}-{:02}-{:02}", month + 1, days + 1));
        }
        days -= length;
    }
    unreachable!()
}

enum Zone {
    Fixed(i32),
    Changes(Vec<(i64, i32)>),
}
impl Zone {
    fn load() -> Result<Self, String> {
        let path = match std::env::var_os("TZ") {
            None => "/etc/localtime".into(),
            Some(tz) if tz.is_empty() => return Ok(Self::Fixed(0)),
            Some(tz) => std::path::Path::new("/usr/share/zoneinfo")
                .join(tz.to_string_lossy().trim_start_matches(':')),
        };
        let data = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&data).ok_or_else(|| format!("invalid time zone {}", path.display()))
    }
    fn parse(data: &[u8]) -> Option<Self> {
        if !data.starts_with(b"TZif") {
            return None;
        }
        let int = |i: usize| Some(i32::from_be_bytes(data.get(i..i + 4)?.try_into().ok()?));
        let n = usize::try_from(int(32)?).ok()?;
        let types = usize::try_from(int(36)?).ok()?;
        if n == 0 {
            return Some(Self::Fixed(int(44)?));
        }
        let index = 44 + 4 * n;
        let offsets = index + n;
        let mut changes = vec![];
        for i in 0..n {
            let k = usize::from(*data.get(index + i)?);
            if k >= types {
                return None;
            }
            changes.push((i64::from(int(44 + 4 * i)?), int(offsets + 6 * k)?));
        }
        Some(Self::Changes(changes))
    }
    fn offset(&self, now: i64) -> Option<i32> {
        match self {
            Self::Fixed(v) => Some(*v),
            Self::Changes(v) => {
                if now > v.last()?.0 {
                    return None;
                }
                v.iter().rev().find(|(t, _)| *t <= now).map(|(_, off)| *off)
            }
        }
    }
}
