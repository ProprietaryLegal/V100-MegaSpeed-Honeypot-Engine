// SPDX-License-Identifier: Apache-2.0
//! Several teams of cards behind one door, each with a copy of the model and a desk of its own. A question goes to the team where it is answered soonest: its
//! chat is known there, or little work stands before it. Each desk says so itself; nothing about chats is kept here.

use crate::Running;
use desk::Look;
use talk::{Answer, Facts, Health, Question, Refusal};
use units::Rows;
use std::sync::Mutex;

#[path = "relay.rs"]
mod relay;

/// What one more chat costs those who write beside it, in words of a prompt that could be read in that time.
/// ESTIMATE from Muse's page, four cards at 200 W: an answer of 500 words takes 2 to 4 s, each chat beside it makes that some 8 % longer, and 4,600 words are
/// read in a second: 500 / 230 * 0.08 * 4600 = 800, 500 / 125 * 0.08 * 4600 = 1,470.
const BESIDE: u64 = 1000;

pub struct Teams(Vec<Running>, Mutex<()>, Option<relay::Pair>);

/// The port and the desk come from the same fit. A plain desk is enough
/// on paper and for models without a lender.
pub struct Member(Running, Option<desk::relay::Port>);

impl From<Running> for Member {
    fn from(team: Running) -> Self { Self(team, None) }
}

impl From<(Running, Option<desk::relay::Port>)> for Member {
    fn from((team, port): (Running, Option<desk::relay::Port>)) -> Self { Self(team, port) }
}

impl Teams {
    /// All carry the same model with the same room.
    pub fn new(teams: Vec<impl Into<Member>>) -> Self {
        let (teams, ports): (Vec<_>, Vec<_>) = teams.into_iter().map(|t| {
            let Member(team, port) = t.into();
            (team, port)
        }).unzip();
        assert!(!teams.is_empty(), "an engine without cards");
        assert!(teams.iter().all(|team| team.facts == teams[0].facts), "teams that differ");
        let pair = relay::connect(&teams, &ports);
        Teams(teams, Mutex::new(()), pair)
    }

    pub fn end(&self) {
        self.close();
        self.0.iter().for_each(Running::end);
    }

    fn close(&self) {
        if let Some(pair) = &self.2 { pair.lock().unwrap().close() }
    }
}

impl Drop for Teams {
    fn drop(&mut self) {
        self.close();
    }
}

/// The team whose answer to a prompt of so many words begins soonest and slows others least; of equal ones the first.
fn soonest(prompt: Rows, looks: &[Look]) -> usize {
    let cost = |look: &Look| u64::from(prompt.0 - look.known.0) + look.to_read + look.open as u64 * BESIDE;
    (0..looks.len()).min_by_key(|&team| cost(&looks[team])).expect("an engine has cards")
}

impl talk::Engine for Teams {
    fn facts(&self) -> &Facts {
        &self.0[0].facts
    }

    /// A program with one bad team is about to end.
    fn health(&self) -> Health {
        let all: Vec<_> = self.0.iter().map(|team| team.watch.health()).collect();
        let bad = all.iter().find(|health| matches!(health, Health::Fault(_)));
        bad.or_else(|| all.iter().find(|health| **health == Health::Starting)).unwrap_or(&all[0]).clone()
    }

    fn ask(&self, question: Question) -> Result<Answer, Refusal> {
        let [team] = &self.0[..] else {
            // Make the next arrival see this one. Otherwise a burst of
            // simultaneous questions can all pick the same empty team.
            let _turn = self.1.lock().unwrap();
            let looks: Vec<_> = self.0.iter().map(|team| team.look(&question)).collect();
            let looks: Option<Vec<_>> = looks.into_iter().map(|look| look.recv().ok()).collect();
            // after a fault nobody answers, and the program ends within two seconds
            let looks = looks.ok_or(Refusal::Ending)?;
            let home = soonest(Rows(question.prompt.len() as u32), &looks);
            if let Some(pair) = &self.2 { pair.lock().unwrap().arriving(home) }
            return self.0[home].ask(question);
        };
        team.ask(question)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use units::Pos;

    fn look(known: u32, to_read: u64, open: usize) -> Look {
        Look { known: Pos(known), to_read, open }
    }

    #[test]
    fn a_chat_goes_back_to_where_it_is_known() {
        // 31,000 words read again would take four cards 6.7 s; twenty chats beside it cost less
        assert_eq!(soonest(Rows(31_900), &[look(0, 0, 0), look(31_000, 0, 20)]), 1);
        assert_eq!(soonest(Rows(31_900), &[look(0, 0, 0), look(31_000, 40_000, 1)]), 0);
    }

    #[test]
    fn new_chats_are_dealt_out_evenly() {
        let mut open = [0usize; 3];
        for _ in 0..12 {
            let looks = open.map(|open| look(0, 0, open));
            open[soonest(Rows(20), &looks)] += 1;
        }
        assert_eq!(open, [4, 4, 4]);
    }

    #[test]
    fn a_shared_beginning_draws_chats_together_until_it_is_dearer_than_reading_it_again() {
        // 4,000 words known at the first team: worth four more chats there than at the second
        let first = |open| soonest(Rows(4_100), &[look(4_000, 0, open), look(0, 0, 0)]);
        assert_eq!([0, 3, 4, 5].map(first), [0, 0, 0, 1]);
    }
}
