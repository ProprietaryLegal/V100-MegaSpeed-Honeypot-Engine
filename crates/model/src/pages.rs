// SPDX-License-Identifier: Apache-2.0
use super::*;
use desk::{HostPool, StorePlan, Window};
use units::{PAGE, Time};

/// Rows whose bytes must travel together, including interleaved scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageUnit { Row, Four, Eight }

impl PageUnit {
    pub fn covering(self, rows: usize) -> usize {
        rows.next_multiple_of(match self { Self::Row => 1, Self::Four => 4, Self::Eight => 8 })
    }
}

#[derive(Clone, Debug)]
pub struct PagePool {
    pub pages: u32,
    pub unit: PageUnit,
    pub planes: Vec<Spot>,
}

#[derive(Clone, Debug)]
pub struct PagePools {
    pub common: PagePool,
    pub window: PagePool,
}

impl PagePool {
    fn bytes(&self, pages: u32) -> Result<u64, String> {
        if pages != self.pages || (pages == 0) != self.planes.is_empty() {
            return Err("model and desk disagree about page counts".into());
        }
        self.planes.iter().try_fold(0u64, |b, p| {
            if p.bytes == 0 || !p.bytes.is_multiple_of(u64::from(pages) * u64::from(PAGE)) {
                return Err("incomplete page plane".into());
            }
            b.checked_add(p.bytes / u64::from(pages)).ok_or("page too large".into())
        })
    }
}

impl<P: Part, S: desk::Model> Fit<P, S> {
    /// Split the total pin allowance in the ratio for an 8192-word chat,
    /// reserving a full window first. Longer chats share fewer window sets.
    pub fn store(&self, room: u64) -> Result<(StorePlan, Vec<PagePools>), String> {
        let plan = self.batching.batching().ok_or("no page store with staged reads")?;
        let pools =
            self.parts.iter().map(|p| p.page_pools().ok_or("no host page layout for this family")).collect::<Result<Vec<_>, _>>()?;
        let cards = u8::try_from(pools.len()).map_err(|_| "too many ranks")?;
        if cards == 0 {
            return Err("no ranks".into());
        }
        let (windows, back) = match plan.window {
            Window::None => (0, 0),
            Window::Paged { pages, rows } => (pages, rows.0),
        };
        let mut per = [0u64; 2];
        for p in &pools {
            per[0] = per[0].max(p.common.bytes(plan.common)?);
            per[1] = per[1].max(p.window.bytes(windows)?);
        }
        let [c, w] = per;
        let n = u64::from(self.settings.longest.0.div_ceil(PAGE));
        let win = if w == 0 { 0 } else { n.min(u64::from(back.div_ceil(PAGE)) + 1) };
        let budget = (room / u64::from(cards)) / 4096 * 4096;
        let bytes = |common: u64, window: u64| {
            common.checked_mul(c).and_then(|v| v.checked_add(window.checked_mul(w)?)).ok_or("host layout too large")
        };
        let one = bytes(n.min(512), win)?;
        if one == 0 || budget < bytes(u64::from(c != 0), win)? {
            return Err("host room too small for a window and first page".into());
        }
        let nw = if c == 0 { budget / w } else { win * (budget / one).max(1) };
        let nc = (budget - nw * w).checked_div(c).unwrap_or(0);
        // ESTIMATE 6.6 GB/s for one rank (docs/v100/pcie-pex.md).
        let pool = |n, b: u64| -> Result<_, String> {
            Ok(HostPool { pages: u32::try_from(n).map_err(|_| "too many host pages")?, copy: Time(b.div_ceil(6600)) })
        };
        Ok((StorePlan { cards, common: pool(nc, c)?, window: pool(nw, w)?, setup: Time(100) }, pools))
    }
}
