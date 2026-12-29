// SPDX-License-Identifier: Apache-2.0
//! Bind a restart image to the bytes the family and each rank interpret.
use crate::options::Options;
use model::{Fit, Part};
use pack::{Crc32c, Pack};
use runner::{Archive, PageLayout};
use std::fs;
use std::num::NonZeroUsize;
use std::sync::Arc;

pub struct Store {
    pub plan: desk::StorePlan,
    pub layouts: Vec<PageLayout>,
    pub archive: Option<Arc<Archive>>,
}

pub fn libraries(options: &Options) -> Result<Vec<(String, u32)>, String> {
    if options.store.is_none() {
        return Ok(vec![]);
    }
    let read = || -> std::io::Result<_> {
        let crc = Crc32c::new()?;
        let mut libs = vec![];
        for entry in fs::read_dir(&options.kernels)? {
            let path = entry?.path();
            if path.extension().is_some_and(|s| s == "so") {
                libs.push((path.file_name().unwrap().to_string_lossy().into_owned(), crc.checksum(&fs::read(path)?)));
            }
        }
        libs.sort();
        Ok(libs)
    };
    let libs = read().map_err(|e| e.to_string())?;
    if libs.is_empty() {
        return Err("no kernel libraries to identify".into());
    }
    Ok(libs)
}

/// `team`: which one, of how many. They share the room, and each has a folder of its own, for each comes back to its own chats.
pub fn plan<P: Part, S: desk::Model>(options: &Options, team: (usize, NonZeroUsize), fit: &Fit<P, S>, packs: &[Arc<Pack>], libraries: &[(String, u32)]) -> Result<Option<Store>, String> {
    let (team, teams) = team;
    let Some(bytes) = options.host_room.map(|bytes| bytes / teams.get() as u64) else { return Ok(None) };
    let (plan, pools) = fit.store(bytes)?;
    let archive = if let Some(dir) = &options.store {
        if team == 0 {
            Archive::notice_inactive(dir, teams.get()).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let dir = &if teams == NonZeroUsize::MIN { dir.clone() } else { dir.join(format!("team{team}")) };
        let widths = pools
            .iter()
            .map(|p| [&p.common, &p.window].map(|q| q.planes.iter().map(|s| s.bytes / u64::from(q.pages)).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        let window = match fit.batching.batching().ok_or("staged reads have no page store")?.window {
            desk::Window::None => 0,
            desk::Window::Paged { rows, .. } => rows.0,
        };
        let heads = packs.iter().map(|pack| pack.head()).collect::<Vec<_>>();
        let key = format!("KV1 {heads:?} {libraries:?} {widths:?} {plan:?} {window} {:?}", fit.settings.longest);
        Some(Arc::new(Archive::open(dir, key.into_bytes(), plan.cards).map_err(|e| format!("{}: {e}", dir.display()))?))
    } else {
        None
    };
    let layouts =
        pools.into_iter().map(|p| PageLayout::new(plan, p.common, p.window).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
    let pinned = layouts.iter().map(|l| l.bytes().next_multiple_of(4096)).sum::<usize>();
    if pinned as u64 > bytes {
        return Err("pinned store exceeds host room".into());
    }
    eprintln!("honeypot: host pages {} common, {} window, {pinned} bytes total", plan.common.pages, plan.window.pages);
    Ok(Some(Store { plan, layouts, archive }))
}
