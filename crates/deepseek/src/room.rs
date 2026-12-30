// SPDX-License-Identifier: Apache-2.0
//! The host minimum before a card is opened. A pack plan can be checked on
//! a smaller machine. An actual launch must fit the selected mode here.
use super::{Engram, TABLES, VOCAB, drive, shard_name};
use pack::PAGE;
use std::{fs, path::Path};

const MAP: u64 = (VOCAB * 4) as u64;
const SCALE_BYTES: u64 = ((TABLES[0] + TABLES[1]) * 8) as u64;
// UPSTREAM: lengths of the two published 1214 files, including projections.
// Used only for a plan before a pack exists.
const PUBLISHED: [u64; 2] = [101_535_150_936, 101_537_926_640];

fn kib(file: &str, field: &str) -> Result<u64, String> {
    let data = fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let mut parts = data.lines().find_map(|line| line.strip_prefix(field)).ok_or_else(|| format!("{file}: missing {field}"))?.split_whitespace();
    let n = parts.next().and_then(|n| n.parse::<u64>().ok()).and_then(|n| n.checked_mul(1024));
    n.filter(|_| parts.next() == Some("kB")).ok_or_else(|| format!("{file}: invalid {field}"))
}

fn lock_room() -> Result<u64, String> {
    let limits = fs::read_to_string("/proc/self/limits").map_err(|e| e.to_string())?;
    let limit = limits.lines().find_map(|s| s.strip_prefix("Max locked memory"))
        .and_then(|s| s.split_whitespace().next()).ok_or("unknown memory lock limit")?;
    if limit == "unlimited" { return Ok(u64::MAX); }
    let bytes = limit.parse::<u64>().map_err(|e| format!("memory lock limit: {e}"))?;
    Ok(bytes.saturating_sub(kib("/proc/self/status", "VmLck:")?))
}

fn available() -> Result<u64, String> {
    let mut room = kib("/proc/meminfo", "MemAvailable:")?;
    let groups = fs::read_to_string("/proc/self/cgroup").map_err(|e| e.to_string())?;
    let group = groups.lines().find_map(|s| s.strip_prefix("0::/")).ok_or("cannot determine cgroup v2 memory limit")?;
    let root = Path::new("/sys/fs/cgroup");
    if group.split('/').any(|part| matches!(part, "." | "..")) || group.starts_with('/') {
        return Err(format!("cannot resolve cgroup /{group} in {}", root.display()));
    }
    let group = root.join(group);
    for path in group.ancestors() {
        // The real hierarchy root has no limit. A container's visible
        // root can be a limited subtree, even when its path reads "/".
        if path == root && !path.join("memory.max").try_exists().map_err(|e| e.to_string())? { break; }
        let read = |key| {
            let file = path.join(key);
            fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))
        };
        let limit = read("memory.max")?;
        if limit.trim() == "max" {
            if path == root { break; }
            continue;
        }
        let number = |s: &str| s.trim().parse::<u64>().map_err(|e| format!("{}: {e}", path.display()));
        let used = number(&read("memory.current")?)?;
        // Clean inactive file pages can be reclaimed in this group.
        let stats = read("memory.stat")?;
        let inactive = stats.lines().find_map(|s| s.strip_prefix("inactive_file ")).ok_or("missing inactive_file in memory.stat")?;
        room = room.min(number(&limit)?.saturating_sub(used.saturating_sub(number(inactive)?)));
        if path == root { break; }
    }
    Ok(room)
}

impl Engram {
    pub fn name(self) -> &'static str {
        match self { Self::Memory => "memory", Self::Drive => "drive" }
    }
}

/// Only a resolved mode can reach a table reader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EngramChoice {
    Fixed(Engram),
    Auto,
}

impl Default for EngramChoice {
    fn default() -> Self { Self::Fixed(Engram::Memory) }
}

// MEASURED 2026-12-30, four 32 GB V100s at 200 W, one cold drive start
// and prompts through 8K. The cgroup used 3.3 GiB beyond the plan after
// subtracting inactive file pages. Round up to a whole GiB.
const RESERVE: u64 = 4 << 30;

impl EngramChoice {
    pub fn budget(self, folder: Option<&Path>, experts: u64, stages: u64, launch: bool) -> Result<(Engram, String), String> {
        let sizes = match folder {
            None => PUBLISHED,
            Some(dir) => {
                let size = |i| {
                    let path = dir.join(shard_name(i));
                    let size = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.len();
                    let need = TABLES[i - 47] as u64 * 264;
                    if size < need { return Err(format!("{} needs at least {need} bytes, has {size}", path.display())); }
                    Ok(size)
                };
                [size(47)?, size(48)?]
            }
        };
        let locked = sizes.into_iter().try_fold(0u64, |n, size| n.checked_add(size.checked_next_multiple_of(PAGE as u64)?))
            .ok_or("Engram size exceeds address space")?;
        let total = |bytes| [bytes, MAP, experts, stages, RESERVE].into_iter().try_fold(0u64, u64::checked_add).ok_or("host size exceeds address space");
        let memory = total(locked)?;
        let drive = total(drive::BYTES as u64)?;
        let have = available()?;
        let can = lock_room()?;
        let fits = memory <= have && locked <= can;
        let mode = match self {
            Self::Fixed(mode) => mode,
            Self::Auto if fits => Engram::Memory,
            Self::Auto => Engram::Drive,
        };
        let need = if mode == Engram::Memory { memory } else { drive };
        let how = if self == Self::Auto { "auto" } else { "fixed" };
        let allowance = if can == u64::MAX { "unlimited".to_string() } else { can.to_string() };
        let mut plan = format!(
            "Engram {} ({how}) needs {need} bytes, has {have} available. Host totals include experts {experts}, stages {stages} \
             and reserve {RESERVE} bytes. Totals are memory {memory}, drive {drive} bytes. Memory needs to lock {locked} bytes, \
             has {allowance}. Drive holds scales {SCALE_BYTES} and cache {} bytes.", mode.name(), drive::CACHE_BYTES
        );
        if need > have || (mode == Engram::Memory && locked > can) {
            plan.push_str(" Does not fit.");
            if mode == Engram::Memory && locked > can { plan.push_str(" Check ulimit -l or LimitMEMLOCK."); }
            if launch { return Err(plan); }
        }
        if !launch {
            // scripts/deepseek.sh uses the same decision as the engine.
            plan.push_str(&format!("\nEngram bytes {memory} {drive} {have} {locked} {allowance}"));
        }
        Ok((mode, plan))
    }
}
