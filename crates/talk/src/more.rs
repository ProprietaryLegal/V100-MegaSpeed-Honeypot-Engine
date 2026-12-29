// SPDX-License-Identifier: Apache-2.0
use super::{OutOfRange, Real, Word};
use grammar::{State, Words};
use std::sync::Arc;

/// A choice between a final answer and/or named calls. A branch disappears
/// as soon as a whole word would leave its language.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Form {
    mode: Mode,
    states: Vec<State>,
    groups: usize,
    watching: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Mode {
    Plain,
    Qwen { after: Option<Word>, open: Word, close: Word, calls: Vec<State> },
    Call { close: Word },
    Done,
}

impl Form {
    pub fn start(words: &Words, forms: &[grammar::Grammar]) -> Self {
        assert!(!forms.is_empty());
        Self { mode: Mode::Plain, states: forms.iter().map(|g| g.start(words)).collect(), groups: words.mask_len(), watching: false }
    }

    pub fn qwen(words: &Words, answer: &[grammar::Grammar], calls: &[grammar::Grammar],
                after: Option<Word>, open: Word, close: Word, automatic: bool) -> Self {
        assert!(!answer.is_empty() || !calls.is_empty());
        let compile = |forms: &[grammar::Grammar]| forms.iter().map(|g| g.start(words)).collect();
        Self {
            mode: Mode::Qwen { after, open, close, calls: compile(calls) },
            states: compile(answer), groups: words.mask_len(), watching: automatic,
        }
    }

    /// Track possible tool headers without changing a single score.
    pub fn automatic(mut self) -> Self {
        self.watching = true;
        self
    }

    pub fn take(&self, word: Word) -> Option<Self> {
        match &self.mode {
            Mode::Qwen { after: Some(end), open, close, calls } => {
                let mut next = self.clone();
                if word == *end {
                    next.mode = Mode::Qwen { after: None, open: *open, close: *close, calls: calls.clone() };
                }
                return Some(next);
            }
            Mode::Qwen { open, close, calls, .. } if word == *open && !calls.is_empty() => {
                return Some(Self { mode: Mode::Call { close: *close }, states: calls.clone(), groups: self.groups, watching: false });
            }
            Mode::Qwen { .. } if self.watching => return Some(self.clone()),
            Mode::Call { close } if word == *close => {
                return self.states.iter().any(State::can_end).then(|| Self {
                    mode: Mode::Done, states: vec![], groups: self.groups, watching: false,
                });
            }
            Mode::Done => return None,
            _ => {}
        }
        let states: Vec<_> = self.states.iter().filter_map(|s| s.take(word)).collect();
        // An ordinary answer can leave every header language. Once a
        // call begins, no draft can turn the mask off again.
        let watching = self.watching && (states.is_empty() || !states.iter().all(State::calling));
        let mode = if matches!(self.mode, Mode::Qwen { .. }) { Mode::Plain } else { self.mode.clone() };
        (watching || !states.is_empty()).then_some(Self { mode, states, groups: self.groups, watching })
    }

    pub fn can_end(&self) -> bool {
        match self.mode {
            Mode::Done => true,
            Mode::Qwen { after: Some(_), .. } | Mode::Call { .. } => false,
            _ => self.watching || self.states.iter().any(State::can_end),
        }
    }

    pub fn mask(&self, ends: &[Word]) -> Option<Vec<u64>> {
        (!self.watching || !self.can_end()).then(|| self.may(ends))
    }

    pub fn may(&self, ends: &[Word]) -> Vec<u64> {
        let free = self.watching || matches!(self.mode, Mode::Qwen { after: Some(_), .. });
        let mut mask = vec![if free { u64::MAX } else { 0 }; self.groups];
        if !free && let Some(first) = self.states.first() {
            first.may(&mut mask);
        }
        if !free && self.states.len() > 1 {
            let mut other = vec![0; self.groups];
            for state in &self.states[1..] {
                state.may(&mut other);
                for (a, b) in mask.iter_mut().zip(&other) {
                    *a |= b;
                }
            }
        }
        match &self.mode {
            Mode::Qwen { open: Word(i), calls, .. } if !calls.is_empty() => mask[(*i / 64) as usize] |= 1 << (*i % 64),
            Mode::Call { close: Word(i) } => {
                let bit = 1 << (*i % 64);
                let group = &mut mask[(*i / 64) as usize];
                if self.states.iter().any(State::can_end) { *group |= bit } else { *group &= !bit }
            }
            _ => {}
        }
        for &Word(i) in ends {
            let group = &mut mask[(i / 64) as usize];
            let bit = 1 << (i % 64);
            if self.can_end() { *group |= bit } else { *group &= !bit }
        }
        mask
    }
}

/// The uncommon part of a question. Never allocate it for neutral settings.
#[derive(Clone, Debug, PartialEq)]
pub struct More {
    pub pictures: Arc<[crate::pictures::Named]>,
    penalties: [f32; 3],
    bias: Vec<(Word, f32)>,
    form: Option<Form>,
    top: Option<u8>,
}

impl More {
    pub fn with_pictures(more: Option<Arc<Self>>, pictures: Vec<crate::pictures::Named>) -> Option<Arc<Self>> {
        if pictures.is_empty() { return more; }
        let mut value = more.map(Arc::unwrap_or_clone).unwrap_or_else(|| Self {
            penalties: [0., 0., 1.], bias: vec![], form: None, top: None, pictures: Arc::default(),
        });
        value.pictures = pictures.into();
        Some(Arc::new(value))
    }

    pub fn changes_scores(&self) -> bool {
        self.penalties != [0., 0., 1.] || !self.bias.is_empty() || self.form.is_some() || self.top.is_some()
    }

    pub fn new(penalties: [f64; 3], mut bias: Vec<(Word, f64)>, vocab: u32, form: Option<Form>, top: Option<u8>)
        -> Result<Option<Arc<Self>>, OutOfRange>
    {
        let [presence, frequency, repetition] = penalties;
        for (name, value) in [("presence_penalty", presence), ("frequency_penalty", frequency)] {
            if !(-2.0..=2.0).contains(&value) {
                return Err(OutOfRange { name, range: "between -2 and 2" });
            }
        }
        if !(repetition as f32 > 0. && (repetition as f32).is_finite()) {
            return Err(OutOfRange { name: "repetition_penalty", range: "positive and finite in FP32" });
        }
        if top.is_some_and(|n| n > 20) {
            return Err(OutOfRange { name: "top_logprobs", range: "between 0 and 20" });
        }
        bias.sort_unstable_by_key(|&(w, _)| w);
        if bias.windows(2).any(|w| w[0].0 == w[1].0) || bias.iter().any(|&(w,b)| w.0 >= vocab || !(-100.0..=100.0).contains(&b)) {
            return Err(OutOfRange { name: "logit_bias", range: "distinct vocabulary IDs with values between -100 and 100" });
        }
        let bias: Vec<_> = bias.into_iter().filter(|&(_, b)| b != 0.).map(|(w,b)| (w,b as f32)).collect();
        let penalties = penalties.map(|p| p as f32);
        if penalties == [0.,0.,1.] && bias.is_empty() && form.is_none() && top.is_none() {
            return Ok(None);
        }
        Ok(Some(Arc::new(Self { penalties, bias, top, form, pictures: Arc::default() })))
    }

    pub fn penalties(&self) -> [f32; 3] { self.penalties }
    pub fn bias(&self) -> &[(Word, f32)] { &self.bias }
    pub fn form(&self) -> Option<&Form> { self.form.as_ref() }
    pub fn top(&self) -> Option<u8> { self.top }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Log {
    pub word: Word,
    value: Real,
}
impl Log {
    pub fn new(word: Word, value: f32) -> Result<Self, String> {
        if !value.is_finite() || value > 0. {
            return Err(format!("invalid log probability {value} for {word:?}"));
        }
        Ok(Self { word, value: Real::new(value.into()) })
    }
    pub fn value(self) -> f32 { self.value.get() }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Logs {
    pub drawn: Log,
    pub top: Vec<Log>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neutral_and_bad_settings() {
        let more = |p, b, t| More::new([0., 0., p], b, 2, None, t);
        assert_eq!(more(1., vec![(Word(0), 0.)], None), Ok(None));
        assert!(more(1., vec![], Some(0)).unwrap().is_some());
        assert!(more(1., vec![], Some(21)).is_err());
        assert!(more(1., vec![(Word(1), 0.), (Word(1), 1.)], None).is_err());
        assert!(more(1., vec![(Word(2), 0.)], None).is_err());
        assert!(more(1e-90, vec![], None).is_err());
        assert!(Log::new(Word(0), f32::NAN).is_err());
    }
}
