// SPDX-License-Identifier: Apache-2.0
//! Optional page traffic. A computation still has the ordinary Order ABI.
use crate::{Order, PageNo, PieceNo, Pool, Rows, Time};

/// Capacity per rank and conservative time for one full page on the busiest link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostPool {
    pub pages: u32,
    pub copy: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StorePlan {
    pub cards: u8,
    pub common: HostPool,
    pub window: HostPool,
    pub setup: Time,
}

/// A block number in one pool on one card's host allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostPage(pub u32);

/// Oldest first. Both lists follow the words, with the window at the tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedStart {
    pub words: Vec<crate::Word>,
    /// Holds the process numbers for every picture cell in `words`.
    pub pictures: crate::pictures::Held,
    pub common: Vec<HostPage>,
    pub window: Vec<HostPage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PageCopy {
    pub pool: Pool,
    pub card: PageNo,
    pub host: HostPage,
    /// The save that owns these bytes, including on a later load.
    pub generation: PieceNo,
    /// Committed leading rows to transfer from every plane of this pool.
    pub rows: Rows,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Transfer {
    pub piece: PieceNo,
    pub pages: Vec<PageCopy>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Pass(Order),
    SavePages(Transfer),
    LoadPages(Transfer),
}

impl Command {
    pub fn piece(&self) -> PieceNo {
        match self {
            Self::Pass(order) => order.piece(),
            Self::SavePages(t) | Self::LoadPages(t) => t.piece,
        }
    }
}
