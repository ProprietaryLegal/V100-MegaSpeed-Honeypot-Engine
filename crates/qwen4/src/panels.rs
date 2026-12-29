// SPDX-License-Identifier: Apache-2.0
//! Resolve the profile once, before the runner can load or record anything.
use crate::memory::Work;
use crate::weights::Mix;
use model::{Spot, Step};
use pack::Head;

#[derive(Clone, Copy)]
pub enum Product {
    Dense,
    Indexed,
    Delta { ba: Spot },
}

impl Product {
    pub fn parts(self) -> (Option<Spot>, bool) {
        match self {
            Self::Dense => (None, false),
            Self::Indexed => (None, true),
            Self::Delta { ba } => (Some(ba), false),
        }
    }
}

type ProjectDoor = fn((i32, i32, i32), Spot, Spot, Option<Spot>, bool, Spot) -> Step;
type ScanDoor = fn(i32, Spot, Spot, Spot, Spot, i32, (Spot, Spot)) -> Step;

#[derive(Clone, Copy)]
pub struct Doors {
    pub project: ProjectDoor,
    pub mix: fn(i32, &Mix, bool, &Work, bool) -> Step,
    pub scan: ScanDoor,
}

#[derive(Clone, Copy)]
pub struct Scan {
    pub door: ScanDoor,
    pub panel: Spot,
    pub matrix: Spot,
}

pub enum Picks {
    Winner { scores: Spot, ids: Spot },
    Draft { scores: Spot, ids: Spot },
}

impl Scan {
    pub fn step(self, rows: i32, input: Spot, partial: Spot, picks: Picks) -> Step {
        let (take, scores, ids) = match picks {
            Picks::Winner { scores, ids } => (1, scores, ids),
            Picks::Draft { scores, ids } => (16, scores, ids),
        };
        (self.door)(rows, input, partial, self.panel, self.matrix, take, (scores, ids))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Prompts {
    Panels,
    Half,
}

#[derive(Clone, Copy)]
pub struct Profile {
    pub doors: Doors,
    pub prompts: Prompts,
}

pub fn profile(head: &Head) -> Result<Option<Profile>, String> {
    let Some(value) = head.sizes.get("qwen_panels") else { return Ok(None) };
    let prompts = match value.at("qwen_panels").whole::<u32>().map_err(|e| e.to_string())? {
        1 => Prompts::Panels,
        2 => Prompts::Half,
        _ => return Err("unknown Qwen4 panel format".into()),
    };
    Ok(Some(Profile { doors: registered()?, prompts }))
}

#[path = "panel_launch.rs"]
mod live;
use live::registered;
