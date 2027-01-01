// SPDX-License-Identifier: Apache-2.0
//! The first handoff joins the preload. Return layer 19's window as
//! soon as it is ready, joining the restores before the layer 20 keys.
use super::*;
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Free,
    Filling(i32),
    Opening,
    Reading,
    Returning(i32),
    Finishing,
}

impl State {
    pub fn release(self, layer: i32) -> Result<Self, String> {
        let expected = match self {
            Self::Free => 9,
            Self::Opening => return Err("expert loan still loading".into()),
            Self::Reading => 29,
            Self::Finishing => return Err("expert loan still returning".into()),
            Self::Filling(next) | Self::Returning(next) => next,
        };
        if layer != expected {
            return Err(format!("expected to fill layer {expected}, got {layer} in {self:?}"));
        }
        Ok(match layer {
            19 => Self::Opening,
            39 => Self::Finishing,
            9..19 => Self::Filling(layer + 1),
            29..39 => Self::Returning(layer + 1),
            _ => unreachable!(),
        })
    }

    pub fn join(self) -> Option<Self> {
        match self {
            Self::Opening => Some(Self::Reading),
            Self::Finishing => Some(Self::Free),
            Self::Free | Self::Reading | Self::Filling(_) | Self::Returning(_) => None,
        }
    }
}

pub(super) struct Copies<'id> {
    state: Cell<State>,
    queue: Queue<'id>,
    released: card::Event<'id>,
    ready: card::Event<'id>,
}

impl<'id> Copies<'id> {
    pub(super) fn open(card: &Card<'id>) -> Done<Self> {
        Ok(Self {
            state: Cell::new(State::Free),
            queue: card.queue(1, 0)?,
            released: card.event()?,
            ready: card.event()?,
        })
    }

    pub(super) fn put(&self, kernels: &Kernels, ground: &Ground<'id>, main: &Queue<'id>, step: &Step) -> Done {
        let Step::Run(Launch::ExpertsRefill(d)) = step else { unreachable!() };
        let next = self.state.get().release(d.layer).map_err(Fault::refused)?;
        main.set(&self.released)?;
        self.queue.after(&self.released)?;
        graphs::put(kernels, ground, &self.queue, step)?;
        if matches!(next, State::Opening | State::Finishing) {
            self.queue.set(&self.ready)?;
        }
        self.state.set(next);
        Ok(())
    }

    /// Empty parts let X advance while P's copies are in flight.
    pub(super) fn before_work(&self, main: &Queue<'id>) -> Done {
        if let Some(next) = self.state.get().join() {
            main.after(&self.ready)?;
            self.state.set(next);
        }
        Ok(())
    }

    pub(super) fn returned(&self) -> Done {
        match self.state.get() {
            State::Free => Ok(()),
            state => Err(Fault::refused(format!("unfinished expert loan at stage boundary: {state:?}"))),
        }
    }

    pub(super) fn finish(&self, limit: Duration) -> Done {
        self.queue.finish(limit)
    }
}

#[test]
fn a_return_cannot_overtake_a_release_or_skip_a_layer() {
    let mut state = State::Free;
    for layer in (9..20).chain(29..40) {
        if layer == 29 {
            assert!(state.release(layer).is_err());
            state = state.join().unwrap();
            assert_eq!(state, State::Reading);
        }
        assert!(state.release(layer + 1).is_err());
        assert!(state.release(layer - 1).is_err());
        state = state.release(layer).unwrap();
        assert_eq!(state == State::Finishing, layer == 39);
    }
    assert!(state.release(9).is_err());
    assert_eq!(state.join(), Some(State::Free));
}
