// SPDX-License-Identifier: Apache-2.0
//! Compare decimal digits, never a rounded floating point conversion.
//! For nonzero numbers, place is the position of the point after normalising
//! away leading zeroes. For example, 0.0120 is digits 12 at place -1.
use std::cmp::Ordering;
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Decimal {
    neg: bool,
    place: i64,
    digits: String,
}
impl Decimal {
    pub fn parse(s: &str) -> Option<Self> {
        let neg = s.starts_with('-');
        let base = s.trim_start_matches('-');
        let (m, e) = base.split_once(['e', 'E']).unwrap_or((base, "0"));
        let mut place = i64::try_from(m.find('.').unwrap_or(m.len())).ok()?;
        let d = m.replace('.', "");
        let trimmed = d.trim_start_matches('0');
        place -= (d.len() - trimmed.len()) as i64;
        let digits = trimmed.trim_end_matches('0').to_string();
        if digits.is_empty() {
            return Some(Self {
                neg: false,
                place: 0,
                digits,
            });
        }
        Some(Self {
            neg,
            place: place.checked_add(e.parse::<i64>().ok()?)?,
            digits,
        })
    }
    fn magnitude(&self) -> (bool, i64, &str) {
        (!self.digits.is_empty(), self.place, &self.digits)
    }
}
impl Ord for Decimal {
    fn cmp(&self, rhs: &Self) -> Ordering {
        rhs.neg.cmp(&self.neg).then_with(|| {
            if self.neg {
                rhs.magnitude().cmp(&self.magnitude())
            } else {
                self.magnitude().cmp(&rhs.magnitude())
            }
        })
    }
}
impl PartialOrd for Decimal {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}

#[derive(Default, Clone, Debug)]
pub(crate) struct Bounds {
    pub integer: bool,
    low: Option<(Decimal, bool)>,
    high: Option<(Decimal, bool)>,
}
impl Bounds {
    pub fn limit(&mut self, n: Decimal, lower: bool, exclusive: bool) {
        let side = if lower { &mut self.low } else { &mut self.high };
        if side.as_ref().is_none_or(|(old, _)| {
            if n == *old {
                exclusive
            } else {
                (n > *old) == lower
            }
        }) {
            *side = Some((n, exclusive));
        }
    }
    pub fn merge(&mut self, other: &Self) {
        self.integer |= other.integer;
        if let Some((x, b)) = &other.low {
            self.limit(x.clone(), true, *b)
        }
        if let Some((x, b)) = &other.high {
            self.limit(x.clone(), false, *b)
        }
    }
    pub fn empty(&self) -> bool {
        matches!((&self.low,&self.high),(Some((a,x)),Some((b,y))) if a>b||a==b&&(*x||*y||!self.accept(a)))
    }
    fn accept(&self, n: &Decimal) -> bool {
        (!self.integer || n.place >= n.digits.len() as i64)
            && self
                .low
                .as_ref()
                .is_none_or(|(a, open)| n > a || !open && a == n)
            && self
                .high
                .as_ref()
                .is_none_or(|(b, open)| n < b || !open && b == n)
    }
    // Before 'e', more digits may still follow. After 'e', the mantissa is
    // fixed and only the decimal point can move.
    fn possible(&self, s: &str) -> bool {
        if self.low.is_none() && self.high.is_none() && (!self.integer || !s.contains('e')) {
            return true;
        }
        let (m, exponent) = match s.split_once('e') {
            Some((m, e)) => (m, Some(e)),
            None => (s, None),
        };
        let negative = s.starts_with('-');
        let n = Decimal::parse(m).unwrap();
        let zero = n.digits.is_empty();
        if zero && (self.accept(&n) || exponent.is_some()) {
            return self.accept(&n);
        }
        let (lower, upper) = if negative {
            (&self.high, &self.low)
        } else {
            (&self.low, &self.high)
        };
        let mut lo = if self.integer {
            (n.digits.len() as i64).max(1)
        } else {
            i64::MIN
        };
        let mut hi = i64::MAX;
        let raw = m.trim_start_matches('-').replace('.', "");
        let raw = raw.trim_start_matches('0');
        if let Some((b, open)) = lower
            && b.neg == negative
            && !b.digits.is_empty()
        {
            let smaller = if self.integer && b.place > 0 && raw.len() >= b.place as usize
                || exponent.is_some()
            {
                n.digits < b.digits || *open && n.digits == b.digits
            } else {
                !b.digits.starts_with(raw) && n.digits < b.digits
            };
            lo = lo.max(b.place.saturating_add(i64::from(smaller)));
        }
        if let Some((b, open)) = upper {
            if b.neg != negative || b.digits.is_empty() {
                return false;
            }
            hi = b.place.saturating_sub(i64::from(
                n.digits > b.digits || *open && n.digits == b.digits,
            ));
        }
        if lo > hi {
            return false;
        }
        let Some(e) = exponent else { return true };
        let a = lo.saturating_sub(n.place);
        let b = hi.saturating_sub(n.place);
        if e.is_empty() {
            return true;
        }
        let (a, b) = if e.starts_with('-') {
            (b.saturating_neg(), a.saturating_neg())
        } else {
            (a, b)
        };
        if b < 0 {
            return false;
        }
        let prefix = e.trim_start_matches(['+', '-', '0']);
        if prefix.is_empty() {
            return true;
        }
        let Ok(mut first) = prefix.parse::<i64>() else {
            return false;
        };
        let mut last = first;
        while first <= b {
            if last >= a {
                return true;
            }
            let Some(next) = first.checked_mul(10) else {
                return false;
            };
            first = next;
            last = last.saturating_mul(10).saturating_add(9);
        }
        false
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Default)]
enum Part {
    #[default]
    Start,
    Sign,
    Zero,
    Whole,
    Point,
    Fraction,
    E,
    PowerSign,
    Power,
}
#[derive(Clone, Debug, Hash, PartialEq, Eq, Default)]
pub(crate) struct Number {
    part: Part,
    digits: String,
}
impl Number {
    pub fn more_digits(&self, bounds: &Bounds) -> bool {
        bounds.low.is_none()
            && bounds.high.is_none()
            && matches!(self.part, Part::Whole | Part::Fraction | Part::Point)
    }

    pub fn step(&mut self, b: u8, bounds: &Bounds) -> bool {
        use Part::*;
        self.part = match (self.part, b) {
            (Start, b'-') => Sign,
            (Start | Sign, b'0') => Zero,
            (Start | Sign, b'1'..=b'9') | (Whole, b'0'..=b'9') => Whole,
            (Zero | Whole, b'.') => Point,
            (Point | Fraction, b'0'..=b'9') => Fraction,
            (Zero | Whole | Fraction, b'e' | b'E') => E,
            (E, b'+' | b'-') => PowerSign,
            (E | PowerSign | Power, b'0'..=b'9') => Power,
            _ => return false,
        };
        if bounds.integer || bounds.low.is_some() || bounds.high.is_some() {
            self.digits.push(b.to_ascii_lowercase() as char);
            bounds.possible(&self.digits)
        } else {
            true
        }
    }
    pub fn end(&self, bounds: &Bounds) -> bool {
        use Part::*;
        matches!(self.part, Zero | Whole | Fraction | Power)
            && (self.digits.is_empty()
                || Decimal::parse(&self.digits).is_some_and(|v| bounds.accept(&v)))
    }
}
