// SPDX-License-Identifier: Apache-2.0
//! The host minimum before a card is opened. A pack plan can be checked on
//! a smaller machine. An actual launch must fit the selected mode here.
use super::{Engram, TABLES, VOCAB, drive, shard_name};
use pack::PAGE;
use std::{ffi::{c_int, c_void}, fs, io, path::{Path, PathBuf}, ptr};

const CAP_IPC_LOCK: u64 = 1 << 14;

unsafe extern "C" {
    fn mmap(at: *mut c_void, bytes: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn mlock(at: *const c_void, bytes: usize) -> c_int;
    fn munmap(at: *mut c_void, bytes: usize) -> c_int;
}

const MAP: u64 = (VOCAB * 4) as u64;
const SCALE_BYTES: u64 = ((TABLES[0] + TABLES[1]) * 8) as u64;
// UPSTREAM: lengths of the two published 1214 files, including projections.
// Used only for a plan before a pack exists.
const PUBLISHED: [u64; 2] = [101_535_150_936, 101_537_926_640];

fn kib(file: &Path, field: &str) -> Result<u64, String> {
    let data = fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut parts = data.lines().find_map(|line| line.strip_prefix(field)).ok_or_else(|| format!("{}: missing {field}", file.display()))?.split_whitespace();
    let n = parts.next().and_then(|n| n.parse::<u64>().ok()).and_then(|n| n.checked_mul(1024));
    n.filter(|_| parts.next() == Some("kB")).ok_or_else(|| format!("{}: invalid {field}", file.display()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LockRoom {
    soft: u64,
    hard: u64,
}

/// Linux `mm/mlock.c` (`can_do_mlock` and `do_mlock`/`mlock_fixup`) checks `capable(CAP_IPC_LOCK)`
/// against the initial user namespace, not `ns_capable`: a user-namespace root holds bit 14 of
/// `CapEff` only in its own namespace and still obeys `RLIMIT_MEMLOCK`.
fn is_init_user_ns(proc: &Path) -> Result<bool, String> {
    let Some(map) = read_optional(&proc.join("self/uid_map"))? else {
        return Ok(true);
    };
    let mut lines = map.lines().filter(|l| !l.trim().is_empty());
    let Some(line) = lines.next() else {
        return Ok(false);
    };
    if lines.next().is_some() {
        return Ok(false);
    }
    let nums: Vec<&str> = line.split_whitespace().collect();
    Ok(nums == ["0", "0", "4294967295"])
}

/// Probe `mlock(2)` one page past the remaining soft allowance to confirm `capable(CAP_IPC_LOCK)`
/// actually holds in the initial user namespace when `soft_lim` is small (up to 16 MiB).
fn probe_mlock_bypass(soft_lim: u64, used: u64) -> bool {
    let Some(bytes) = soft_lim
        .saturating_sub(used)
        .checked_next_multiple_of(PAGE as u64)
        .and_then(|n| n.checked_add(PAGE as u64))
    else {
        return true;
    };
    if bytes > (16 << 20) {
        return true;
    }
    const PROT_RW: c_int = 3;
    const MAP_PRIVATE_ANON: c_int = 0x22;
    // SAFETY: private anonymous mapping of `bytes` owned solely by this probe and unmapped before return.
    let at = unsafe { mmap(ptr::null_mut(), bytes as usize, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
    if at as isize == -1 {
        return false;
    }
    // SAFETY: `at..at + bytes` is our live anonymous mapping.
    let ok = unsafe { mlock(at, bytes as usize) } == 0;
    // SAFETY: unmaps the exact mapping created above (automatically unlocks any locked pages).
    unsafe { munmap(at, bytes as usize) };
    ok
}

fn has_cap_ipc_lock(proc: &Path, status: &str, soft_lim: u64, used: u64) -> Result<bool, String> {
    let Some(raw) = status.lines().find_map(|s| s.strip_prefix("CapEff:")).map(str::trim) else {
        return Ok(false);
    };
    let caps = u64::from_str_radix(raw, 16).map_err(|e| format!("{}: invalid CapEff: {e}", proc.join("self/status").display()))?;
    if (caps & CAP_IPC_LOCK) == 0 || !is_init_user_ns(proc)? {
        return Ok(false);
    }
    if proc == Path::new("/proc") && !probe_mlock_bypass(soft_lim, used) {
        return Ok(false);
    }
    Ok(true)
}

fn lock_room_at(proc: &Path) -> Result<LockRoom, String> {
    let limits = fs::read_to_string(proc.join("self/limits")).map_err(|e| e.to_string())?;
    let mut cols = limits
        .lines()
        .find_map(|s| s.strip_prefix("Max locked memory"))
        .ok_or("unknown memory lock limit")?
        .split_whitespace();
    let soft_raw = cols.next().ok_or("unknown memory lock limit")?;
    let hard_raw = cols.next().unwrap_or(soft_raw);
    let parse_lim = |raw: &str| -> Result<u64, String> {
        if raw == "unlimited" {
            Ok(u64::MAX)
        } else {
            raw.parse::<u64>().map_err(|e| format!("memory lock limit: {e}"))
        }
    };
    let (soft_lim, hard_lim) = (parse_lim(soft_raw)?, parse_lim(hard_raw)?);
    if soft_lim == u64::MAX && hard_lim == u64::MAX {
        return Ok(LockRoom { soft: u64::MAX, hard: u64::MAX });
    }
    let status_file = proc.join("self/status");
    let status = fs::read_to_string(&status_file).map_err(|e| format!("{}: {e}", status_file.display()))?;
    let used = {
        let mut parts = status
            .lines()
            .find_map(|line| line.strip_prefix("VmLck:"))
            .ok_or_else(|| format!("{}: missing VmLck:", status_file.display()))?
            .split_whitespace();
        let n = parts.next().and_then(|n| n.parse::<u64>().ok()).and_then(|n| n.checked_mul(1024));
        n.filter(|_| parts.next() == Some("kB")).ok_or_else(|| format!("{}: invalid VmLck:", status_file.display()))?
    };
    if has_cap_ipc_lock(proc, &status, soft_lim, used)? {
        return Ok(LockRoom { soft: u64::MAX, hard: u64::MAX });
    }
    let sub = |lim: u64| if lim == u64::MAX { u64::MAX } else { lim.saturating_sub(used) };
    Ok(LockRoom { soft: sub(soft_lim), hard: sub(hard_lim) })
}

fn memlock_cure(lock: LockRoom, locked: u64) -> &'static str {
    if lock.hard == u64::MAX {
        "run 'ulimit -S -l unlimited'"
    } else if lock.hard >= locked {
        "run 'ulimit -S -l \"$(ulimit -H -l)\"'"
    } else {
        "set 'memlock unlimited' in /etc/security/limits.d (then log in again), LimitMEMLOCK=infinity in systemd, or --ulimit memlock=-1 in docker"
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Available {
    bytes: u64,
    saw_limit: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct AvailableDetail {
    avail: Available,
    limited_by: Option<PathBuf>,
}

fn read_optional(file: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(file) {
        Ok(data) => Ok(Some(data)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", file.display())),
    }
}

fn read_required(file: &Path) -> Result<String, String> {
    fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))
}

fn parse_u64(file: &Path, text: &str) -> Result<u64, String> {
    text.trim().parse::<u64>().map_err(|e| format!("{}: {e}", file.display()))
}

fn safe_rel(path: &str) -> Option<&str> {
    let rel = path.strip_prefix('/')?;
    if rel.starts_with('/') || rel.split('/').any(|part| matches!(part, "." | "..")) {
        return None;
    }
    Some(rel)
}

fn v2_limit(root: &Path, rel: Option<&str>, room: &mut u64, limited_by: &mut Option<PathBuf>) -> Result<bool, String> {
    if !root.is_dir() {
        return Ok(false);
    }
    let group = rel
        .filter(|r| !r.is_empty())
        .map(|r| root.join(r))
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| root.to_path_buf());
    let mut saw = false;
    for path in group.ancestors() {
        let mut active: Option<u64> = None;
        for name in ["memory.max", "memory.high"] {
            let file = path.join(name);
            let Some(limit) = read_optional(&file)? else { continue };
            saw = true;
            if limit.trim() != "max" {
                let limit = parse_u64(&file, &limit)?;
                let net = match active {
                    Some(net) => net,
                    None => {
                        let cur_file = path.join("memory.current");
                        let used = parse_u64(&cur_file, &read_required(&cur_file)?)?;
                        // Clean inactive file pages can be reclaimed in this group.
                        let stat_file = path.join("memory.stat");
                        let stats = read_required(&stat_file)?;
                        let inactive = stats
                            .lines()
                            .find_map(|s| s.strip_prefix("inactive_file "))
                            .ok_or_else(|| format!("{}: missing inactive_file", stat_file.display()))?;
                        let inactive = parse_u64(&stat_file, inactive)?;
                        let net = used.saturating_sub(inactive);
                        active = Some(net);
                        net
                    }
                };
                let headroom = limit.saturating_sub(net);
                if headroom < *room {
                    *room = headroom;
                    *limited_by = Some(file);
                }
            }
        }
        if path == root {
            break;
        }
    }
    Ok(saw)
}

// Linux cgroup v1 reports an unlimited group as PAGE_COUNTER_MAX * PAGE_SIZE (~8 EiB).
const V1_UNLIMITED: u64 = 1 << 60;

fn v1_limit(root: &Path, controllers: &str, rel: Option<&str>, room: &mut u64, limited_by: &mut Option<PathBuf>) -> Result<bool, String> {
    let primary = root.join("memory");
    let mem_root = if primary.is_dir() { primary } else { root.join(controllers) };
    if !mem_root.is_dir() {
        return Ok(false);
    }
    let group = rel
        .filter(|r| !r.is_empty())
        .map(|r| mem_root.join(r))
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| mem_root.clone());
    let mut saw = false;
    for path in group.ancestors() {
        let limit_file = path.join("memory.limit_in_bytes");
        if let Some(limit) = read_optional(&limit_file)? {
            let limit = parse_u64(&limit_file, &limit)?;
            saw = true;
            if limit < V1_UNLIMITED {
                let usage_file = path.join("memory.usage_in_bytes");
                let used = parse_u64(&usage_file, &read_required(&usage_file)?)?;
                let stat_file = path.join("memory.stat");
                let stats = read_required(&stat_file)?;
                let inactive = stats
                    .lines()
                    .find_map(|s| s.strip_prefix("total_inactive_file "))
                    .ok_or_else(|| format!("{}: missing total_inactive_file", stat_file.display()))?;
                let inactive = parse_u64(&stat_file, inactive)?;
                let headroom = limit.saturating_sub(used.saturating_sub(inactive));
                if headroom < *room {
                    *room = headroom;
                    *limited_by = Some(limit_file);
                }
            }
        }
        if path == mem_root {
            break;
        }
    }
    Ok(saw)
}

fn available_detail_at(proc: &Path, root: &Path) -> Result<AvailableDetail, String> {
    let mut room = kib(&proc.join("meminfo"), "MemAvailable:")?;
    let Some(groups) = read_optional(&proc.join("self/cgroup"))? else {
        return Ok(AvailableDetail { avail: Available { bytes: room, saw_limit: false }, limited_by: None });
    };
    let mut saw = false;
    let mut limited_by = None;
    for line in groups.lines() {
        let mut parts = line.splitn(3, ':');
        let [Some(id), Some(controllers), Some(path)] = [parts.next(), parts.next(), parts.next()] else {
            continue;
        };
        let rel = safe_rel(path);
        if id == "0" && controllers.is_empty() {
            saw |= v2_limit(root, rel, &mut room, &mut limited_by)?;
        } else if controllers.split(',').any(|c| c == "memory") {
            saw |= v1_limit(root, controllers, rel, &mut room, &mut limited_by)?;
        }
    }
    Ok(AvailableDetail { avail: Available { bytes: room, saw_limit: saw }, limited_by })
}

#[cfg(test)]
fn available_at(proc: &Path, root: &Path) -> Result<Available, String> {
    Ok(available_detail_at(proc, root)?.avail)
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

// Host memory beyond the planned tables, experts and stages:
// - BASE (2 GiB): board-0 letter desks (4 * 4 * ~50.5 MiB), prompt row shelf (6 * 24.7 MiB),
//   binary, tokenizer, HTTP, kernel slabs, active pages and host-expert page tables.
// - PER_CARD (320 MiB): permanent weight-load staging (96 MiB) plus CUDA context, kernel modules,
//   queues, events and non-board-0 desks (~224 MiB).
// - PER_ROUND (1.25 MiB): host side of each recorded CUDA graph (MEASURED 2026-12-31 on twelve
//   V100s: 1.40 GB for 12 * 104 rounds; 1.03 GB between 1 and 8 chats = 0.94 MB/round).
// - MARGIN (1 GiB): named safety margin for runtime spikes and optional picture staging (384 MiB).
const RESERVE_BASE: u64 = 2 << 30;
const RESERVE_CARD: u64 = 320 << 20;
const RESERVE_ROUND: u64 = 1280 << 10;
pub const RESERVE_MARGIN: u64 = 1 << 30;

/// Host reserve in bytes for `cards` cards and `recorded_per_card` recorded rounds per card.
pub fn reserve(cards: usize, recorded_per_card: usize) -> Result<u64, String> {
    let cards = u64::try_from(cards).map_err(|_| "card count overflow")?;
    let rounds = cards
        .checked_mul(u64::try_from(recorded_per_card).map_err(|_| "round count overflow")?)
        .ok_or("recorded round count overflow")?;
    [
        RESERVE_BASE,
        cards.checked_mul(RESERVE_CARD).ok_or("reserve size overflow")?,
        rounds.checked_mul(RESERVE_ROUND).ok_or("reserve size overflow")?,
        RESERVE_MARGIN,
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)
    .ok_or_else(|| "reserve size exceeds address space".into())
}

#[derive(Clone, Copy)]
struct Roots<'a> {
    proc: &'a Path,
    cgroup: &'a Path,
}

/// Resolved Engram choice, human-readable plan, and whether the chosen mode fits this host.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Budget {
    pub mode: Engram,
    pub plan: String,
    pub fits: bool,
}

fn fmt_size(bytes: u64) -> String {
    if bytes == u64::MAX {
        "unlimited".into()
    } else if bytes >= 100_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.1} KB", bytes as f64 / 1e3)
    } else {
        format!("{bytes} B")
    }
}

impl EngramChoice {
    pub fn budget(
        self,
        folder: Option<&Path>,
        experts: u64,
        stages: u64,
        cards: usize,
        recorded_per_card: usize,
        launch: bool,
    ) -> Result<Budget, String> {
        let roots = Roots { proc: Path::new("/proc"), cgroup: Path::new("/sys/fs/cgroup") };
        self.budget_at(folder, experts, stages, (cards, recorded_per_card), launch, roots)
    }

    fn budget_at(
        self,
        folder: Option<&Path>,
        experts: u64,
        stages: u64,
        (cards, recorded_per_card): (usize, usize),
        launch: bool,
        roots: Roots<'_>,
    ) -> Result<Budget, String> {
        let sizes = match folder {
            None => PUBLISHED,
            Some(dir) => {
                let size = |i| {
                    let path = dir.join(shard_name(i));
                    let meta = match fs::metadata(&path) {
                        Ok(meta) => meta,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {
                            if let Ok(target) = fs::read_link(&path) {
                                return Err(format!(
                                    "{}: broken symlink to {} (fix the link or pass --engram-dir DIR / ENGRAM_DIR=DIR)",
                                    path.display(),
                                    target.display()
                                ));
                            }
                            return Err(format!(
                                "{}: missing Engram shard (expected {} and {}); pass --engram-dir DIR (or set ENGRAM_DIR=DIR) pointing to the folder holding both shards",
                                path.display(),
                                shard_name(47),
                                shard_name(48)
                            ));
                        }
                        Err(e) => return Err(format!("{}: {e}", path.display())),
                    };
                    if !meta.is_file() {
                        return Err(format!(
                            "{}: expected a regular file (or symlink to one), not a directory or special file",
                            path.display()
                        ));
                    }
                    let size = meta.len();
                    let need = TABLES[i - 47] as u64 * 264;
                    if size < need {
                        return Err(format!(
                            "{}: shard is truncated (needs at least {need} bytes, has {size}); verify with sha256sum and recopy from the checkpoint",
                            path.display()
                        ));
                    }
                    Ok(size)
                };
                [size(47)?, size(48)?]
            }
        };
        let locked = sizes.into_iter().try_fold(0u64, |n, size| n.checked_add(size.checked_next_multiple_of(PAGE as u64)?))
            .ok_or("Engram size exceeds address space")?;
        let reserve = reserve(cards, recorded_per_card)?;
        let total = |bytes| [bytes, MAP, experts, stages, reserve].into_iter().try_fold(0u64, u64::checked_add).ok_or("host size exceeds address space");
        let memory = total(locked)?;
        let drive = total(drive::BYTES as u64)?;
        let detail = available_detail_at(roots.proc, roots.cgroup)?;
        let avail = detail.avail;
        let have = avail.bytes;
        let lock = lock_room_at(roots.proc)?;
        let can = lock.soft;
        let cure = memlock_cure(lock, locked);
        let memory_fits = memory <= have && locked <= can;
        let drive_fits = drive <= have;
        let mode = match self {
            Self::Fixed(mode) => mode,
            Self::Auto if memory_fits => Engram::Memory,
            Self::Auto => Engram::Drive,
        };
        let fits = match mode {
            Engram::Memory => memory_fits,
            Engram::Drive => drive_fits,
        };
        let (mem_s, drv_s, have_s, lock_s, can_s) = (fmt_size(memory), fmt_size(drive), fmt_size(have), fmt_size(locked), fmt_size(can));
        let mut plan = match (self, mode) {
            (Self::Auto, Engram::Memory) => format!(
                "Engram auto chose memory: needs {mem_s} ({lock_s} locked), {have_s} available (lock limit {can_s}); pass --engram drive (or ENGRAM=drive in deepseek.sh) to use {drv_s} from NVMe instead."
            ),
            (Self::Auto, Engram::Drive) if drive_fits && memory <= have => format!(
                "Engram auto chose drive (needs {drv_s}, {have_s} available): RAM fits memory ({mem_s}), but the lock limit is {can_s} and memory locks {lock_s}; {cure} to use memory."
            ),
            (Self::Auto, Engram::Drive) if drive_fits && locked > can => format!(
                "Engram auto chose drive (needs {drv_s}, {have_s} available): memory needs {mem_s} RAM and {lock_s} locked (lock limit {can_s}); run on a host with at least {mem_s} free and {cure} for memory."
            ),
            (Self::Auto, Engram::Drive) if drive_fits => format!(
                "Engram auto chose drive (needs {drv_s}, {have_s} available): memory needs {mem_s}; run on a host with at least {mem_s} free for memory."
            ),
            (Self::Auto, Engram::Drive) => format!(
                "Engram auto chose drive, which does not fit: needs {drv_s} (memory needs {mem_s}), only {have_s} available; lower --chats (or CHATS= in deepseek.sh) or raise the host or cgroup memory limit."
            ),
            (Self::Fixed(Engram::Memory), _) if fits => format!(
                "Engram memory fits: needs {mem_s} ({lock_s} locked), {have_s} available (lock limit {can_s}); pass --engram drive (or ENGRAM=drive in deepseek.sh) to use {drv_s} from NVMe instead."
            ),
            (Self::Fixed(Engram::Memory), _) if memory <= have => format!(
                "Engram memory does not fit: lock limit is {can_s} and memory locks {lock_s} ({have_s} available); {cure}, or pass --engram drive (or ENGRAM=drive in deepseek.sh; needs {drv_s})."
            ),
            (Self::Fixed(Engram::Memory), _) if drive_fits => format!(
                "Engram memory does not fit: needs {mem_s}, only {have_s} available; pass --engram drive (or ENGRAM=drive in deepseek.sh; needs {drv_s})."
            ),
            (Self::Fixed(Engram::Memory), _) => format!(
                "Engram memory does not fit: needs {mem_s} (drive needs {drv_s}), only {have_s} available; lower --chats (or CHATS= in deepseek.sh) or raise the host or cgroup memory limit."
            ),
            (Self::Fixed(Engram::Drive), _) if fits && memory_fits => format!(
                "Engram drive fits: needs {drv_s}, {have_s} available; pass --engram memory (or ENGRAM=memory in deepseek.sh; needs {mem_s}) for faster replies."
            ),
            (Self::Fixed(Engram::Drive), _) if fits && memory <= have => format!(
                "Engram drive fits: needs {drv_s}, {have_s} available; {cure} and pass --engram memory (or ENGRAM=memory in deepseek.sh; needs {mem_s}) for faster replies."
            ),
            (Self::Fixed(Engram::Drive), _) if fits => format!(
                "Engram drive fits: needs {drv_s}, {have_s} available; memory needs {mem_s}."
            ),
            (Self::Fixed(Engram::Drive), _) => format!(
                "Engram drive does not fit: needs {drv_s}, only {have_s} available; lower --chats (or CHATS= in deepseek.sh) or raise the host or cgroup memory limit."
            ),
        };
        if !avail.saw_limit {
            plan.push_str(" No memory limit found for this process: counted what the machine has free.");
        } else if let Some(ref by) = detail.limited_by {
            plan.push_str(&format!(" Memory limit from {}.", by.display()));
        }
        let allowance = if can == u64::MAX { "unlimited".to_string() } else { can.to_string() };
        if !launch {
            plan.push_str(&format!(
                "\nEngram host totals: memory {memory} B, drive {drive} B (experts {experts} B, stages {stages} B, \
                 reserve {reserve} B including {RESERVE_MARGIN} B margin for {cards} cards and {recorded_per_card} recorded rounds/card; \
                 drive scales {SCALE_BYTES} B, cache {} B).",
                drive::CACHE_BYTES
            ));
            // scripts/deepseek.sh uses the same decision as the engine.
            plan.push_str(&format!("\nEngram bytes {memory} {drive} {have} {locked} {allowance}"));
        }
        Ok(Budget { mode, plan, fits })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_covers_every_measured_host_peak() {
        // Measured memory beyond planned tables + experts + stages (anon + shmem + kernel, no reclaimable file cache):
        // - 4 cards, 1 chat (2026-12-30): 3.30 GiB (3,543,348,019 B)
        // - 8 cards EXL3, 1 chat (2026-12-31): 11.72 GB held - 9.23 GB planned = 2.49 GB
        // - 8 cards EXL3, 3 chats (2026-12-31): 12.30 GB held - 9.23 GB planned = 3.07 GB
        // - 12 cards, 1 chat (2026-12-31): 13.87 GB held - 8.155 GB planned = 5.715 GB
        // - 12 cards, 4 chats (2026-12-31): 14.24 GB held - 8.155 GB planned = 6.085 GB
        // - 12 cards, 8 chats (2026-12-31): 15.00 GB held - 8.155 GB planned = 6.845 GB
        let measured = [
            ("4 cards, 1 chat", 4usize, 12usize, 3_543_348_019u64),
            ("8 cards EXL3, 1 chat", 8, 12, 2_490_000_000),
            ("8 cards EXL3, 3 chats", 8, 36, 3_070_000_000),
            ("12 cards, 1 chat", 12, 13, 5_715_000_000),
            ("12 cards, 4 chats", 12, 52, 6_085_000_000),
            ("12 cards, 8 chats", 12, 104, 6_845_000_000),
        ];
        for (name, cards, recorded, peak) in measured {
            let r = reserve(cards, recorded).unwrap();
            assert!(r >= peak + RESERVE_MARGIN, "{name}: reserve {r} bytes does not leave {RESERVE_MARGIN} margin above measured {peak} bytes");
        }
        // Strictly grows with card count and with recorded rounds per card.
        assert!(reserve(8, 36).unwrap() > reserve(4, 36).unwrap());
        assert!(reserve(12, 36).unwrap() > reserve(8, 36).unwrap());
        assert!(reserve(12, 52).unwrap() > reserve(12, 13).unwrap());
        assert!(reserve(12, 104).unwrap() > reserve(12, 52).unwrap());
    }

    #[test]
    fn recorded_rounds_matches_actual_recorded_shapes_and_totals() {
        use crate::DeepSeek;
        use model::{Family, Part, Wishes};
        use pack::deepseek::ROUTED;
        use units::Pos;

        let config = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let sizes = config.at("config").object().unwrap();

        // 12 cards with planes (8 chats, script default)
        let f12 = DeepSeek::with_planes(sizes).unwrap();
        let fit12 = f12.fit(32 << 30, &Wishes { longest: Some(Pos(524_288)), chats: Some(8), ..Wishes::default() }).unwrap();
        assert_eq!(f12.recorded_rounds(8), fit12.parts[0].recorded().len());
        assert_eq!(f12.recorded_rounds(1), 17);
        let stages12 = f12.host_bytes().next_multiple_of(4096);
        let r12 = reserve(12, f12.recorded_rounds(8)).unwrap();
        let locked: u64 = PUBLISHED.iter().map(|s| s.next_multiple_of(PAGE as u64)).sum();
        let drive12 = drive::BYTES as u64 + MAP + stages12 + r12;
        let mem12 = locked + MAP + stages12 + r12;
        // 12 cards 8 chats (138 recorded rounds including 7-8 row wide copies and 2 multi-chat parities): reserve 9.42 GB, drive total 17.61 GB, memory total 214.26 GB
        assert_eq!(format!("{:.2}", stages12 as f64 / 1e9), "1.77");
        assert_eq!(format!("{:.2}", r12 as f64 / 1e9), "9.42");
        assert_eq!(format!("{:.2}", drive12 as f64 / 1e9), "17.61");
        assert_eq!(format!("{:.2}", mem12 as f64 / 1e9), "214.26");
        // 12 cards 1 chat: reserve 7.52 GB, drive total 15.71 GB
        let r12_1 = reserve(12, f12.recorded_rounds(1)).unwrap();
        assert_eq!(format!("{:.2}", (drive::BYTES as u64 + MAP + stages12 + r12_1) as f64 / 1e9), "15.71");

        // 8 cards EXL3 (3 chats, script default)
        let f8_exl3 = DeepSeek::with_exl3(sizes, |rank| {
            pack::deepseek::Stage::of(rank).unwrap().layers()
                .map(|i| (i, pack::deepseek::LayerExl3 { native: 150, held: 234, tr_words: 160_000_000 }))
                .collect()
        }).unwrap();
        let fit8_exl3 = f8_exl3.fit(32_290 << 20, &Wishes { longest: Some(Pos(524_288)), chats: Some(3), ..Wishes::default() }).unwrap();
        assert_eq!(f8_exl3.recorded_rounds(3), fit8_exl3.parts[0].recorded().len());
        let stages8_exl3 = f8_exl3.host_bytes().next_multiple_of(4096);
        let r8 = reserve(8, f8_exl3.recorded_rounds(3)).unwrap();
        assert_eq!(format!("{:.2}", stages8_exl3 as f64 / 1e9), "3.09");
        assert_eq!(format!("{:.2}", r8 as f64 / 1e9), "6.43");
        assert_eq!(format!("{:.2}", (drive::BYTES as u64 + MAP + stages8_exl3 + r8) as f64 / 1e9), "15.94");
        assert_eq!(format!("{:.2}", (locked + MAP + stages8_exl3 + r8) as f64 / 1e9), "212.59");

        // 4 cards and 8 cards with host experts: take host_bytes() directly from DeepSeek::read, never hand-coded numbers.
        let sizes_parsed = crate::Sizes::read(sizes).unwrap();
        let digest = include_str!("../tests/index.sha256").trim();
        let make = |cards: usize| {
            let images: Vec<_> = (0..cards)
                .map(|r| crate::Image::with_planes(&sizes_parsed, pack::Rank::new(r, cards).unwrap()).unwrap())
                .collect();
            let heads: Vec<_> = images
                .iter()
                .map(|img| img.reserved_head(sizes.clone(), digest).unwrap())
                .collect();
            DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap()
        };
        let experts = ROUTED as u64;
        assert_eq!(format!("{:.2}", experts as f64 / 1e9), "288.78");
        let f4 = make(4);
        let stages4_on = f4.host_bytes().next_multiple_of(4096);
        let stages4_off = f4.with_processor(false).unwrap().host_bytes().next_multiple_of(4096);
        let r4 = reserve(4, make(4).recorded_rounds(1)).unwrap();
        assert_eq!(format!("{:.2}", r4 as f64 / 1e9), "4.63");
        assert_eq!(format!("{:.2}", stages4_on as f64 / 1e9), "1.41");
        assert_eq!(format!("{:.2}", (drive::BYTES as u64 + MAP + experts + stages4_on + r4) as f64 / 1e9), "301.24");
        assert_eq!(format!("{:.2}", (locked + MAP + experts + stages4_on + r4) as f64 / 1e9), "497.89");
        assert_eq!(format!("{:.2}", (drive::BYTES as u64 + MAP + experts + stages4_off + r4) as f64 / 1e9), "301.15");
        assert_eq!(format!("{:.2}", (locked + MAP + experts + stages4_off + r4) as f64 / 1e9), "497.80");

        let f8 = make(8);
        let stages8_on = f8.host_bytes().next_multiple_of(4096);
        let stages8_off = f8.with_processor(false).unwrap().host_bytes().next_multiple_of(4096);
        let r8 = reserve(8, make(8).recorded_rounds(3)).unwrap();
        assert_eq!(format!("{:.2}", r8 as f64 / 1e9), "6.28");
        assert_eq!(format!("{:.2}", stages8_on as f64 / 1e9), "3.02");
        assert_eq!(format!("{:.2}", (drive::BYTES as u64 + MAP + experts + stages8_on + r8) as f64 / 1e9), "304.50");
        assert_eq!(format!("{:.2}", (locked + MAP + experts + stages8_on + r8) as f64 / 1e9), "501.15");
        assert_eq!(format!("{:.2}", (drive::BYTES as u64 + MAP + experts + stages8_off + r8) as f64 / 1e9), "304.32");
        assert_eq!(format!("{:.2}", (locked + MAP + experts + stages8_off + r8) as f64 / 1e9), "500.97");
    }

    struct FakeSys {
        root: std::path::PathBuf,
    }
    impl FakeSys {
        fn new(tag: &str, mem_avail_kib: u64) -> Self {
            let root = std::env::temp_dir().join(format!("honeypot-room-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("proc/self")).unwrap();
            fs::create_dir_all(root.join("cgroup")).unwrap();
            fs::write(root.join("proc/meminfo"), format!("MemTotal:       67108864 kB\nMemAvailable:   {mem_avail_kib} kB\n")).unwrap();
            Self { root }
        }
        fn write(&self, rel: &str, body: &str) {
            let p = self.root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, body).unwrap();
        }
        fn available(&self) -> Result<Available, String> {
            available_at(&self.root.join("proc"), &self.root.join("cgroup"))
        }
    }
    impl Drop for FakeSys {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn cgroup_v1_hybrid_container_and_missing_controller() {
        let host_kib = 64 * 1024 * 1024; // 64 GiB
        let host_bytes = host_kib * 1024;

        // 1. cgroup v1 only (Ubuntu 20.04, RHEL 7/8): no 0::/ line, memory controller in /sys/fs/cgroup/memory
        let v1 = FakeSys::new("v1", host_kib);
        v1.write("proc/self/cgroup", "11:devices:/user.slice\n4:memory:/user.slice/app.scope\n");
        v1.write("cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n");
        v1.write("cgroup/memory/user.slice/memory.limit_in_bytes", "20000000000\n");
        v1.write("cgroup/memory/user.slice/memory.usage_in_bytes", "5000000000\n");
        v1.write("cgroup/memory/user.slice/memory.stat", "cache 1000\ntotal_inactive_file 1000000000\n");
        v1.write("cgroup/memory/user.slice/app.scope/memory.limit_in_bytes", "30000000000\n");
        v1.write("cgroup/memory/user.slice/app.scope/memory.usage_in_bytes", "2000000000\n");
        v1.write("cgroup/memory/user.slice/app.scope/memory.stat", "total_inactive_file 500000000\n");
        // Tighter ancestor user.slice: 20e9 - (5e9 - 1e9) = 16e9
        assert_eq!(v1.available(), Ok(Available { bytes: 16_000_000_000, saw_limit: true }));

        // 2. Hybrid Linux: has 0::/user.slice/app (not under /sys/fs/cgroup) AND 4:memory:/user.slice/app
        let hybrid = FakeSys::new("hybrid", host_kib);
        hybrid.write("proc/self/cgroup", "4:memory:/user.slice/app\n0::/user.slice/app\n");
        hybrid.write("cgroup/memory/user.slice/app/memory.limit_in_bytes", "18000000000\n");
        hybrid.write("cgroup/memory/user.slice/app/memory.usage_in_bytes", "3000000000\n");
        hybrid.write("cgroup/memory/user.slice/app/memory.stat", "inactive_file 999\ntotal_inactive_file 1000000000\n");
        assert_eq!(hybrid.available(), Ok(Available { bytes: 16_000_000_000, saw_limit: true }));

        // 3. Container with host cgroup namespace: path does not exist inside /sys/fs/cgroup
        let container = FakeSys::new("container-missing", host_kib);
        container.write("proc/self/cgroup", "0::/system.slice/docker-deadbeef.scope\n");
        assert_eq!(container.available(), Ok(Available { bytes: host_bytes, saw_limit: false }));

        // 4. Container with host cgroup namespace: path holds ".."
        let dotdot = FakeSys::new("container-dotdot", host_kib);
        dotdot.write("proc/self/cgroup", "0::/../../host/slice\n");
        assert_eq!(dotdot.available(), Ok(Available { bytes: host_bytes, saw_limit: false }));

        // 5. Group without the memory controller (memory.max missing on the way)
        let nomem = FakeSys::new("v2-nomem", host_kib);
        nomem.write("proc/self/cgroup", "0::/user.slice/app\n");
        nomem.write("cgroup/user.slice/app/cgroup.procs", "1\n");
        assert_eq!(nomem.available(), Ok(Available { bytes: host_bytes, saw_limit: false }));

        // 6. v2 parent has memory.max while child lacks memory.max (controller not delegated to child)
        let partial = FakeSys::new("v2-parent-only", host_kib);
        partial.write("proc/self/cgroup", "0::/user.slice/app\n");
        partial.write("cgroup/user.slice/app/cgroup.procs", "1\n");
        partial.write("cgroup/user.slice/memory.max", "25000000000\n");
        partial.write("cgroup/user.slice/memory.current", "6000000000\n");
        partial.write("cgroup/user.slice/memory.stat", "inactive_file 1000000000\n");
        assert_eq!(partial.available(), Ok(Available { bytes: 20_000_000_000, saw_limit: true }));

        // 7. Unparseable limits stay errors (both v2 and v1)
        let bad_v2 = FakeSys::new("bad-v2", host_kib);
        bad_v2.write("proc/self/cgroup", "0::/app\n");
        bad_v2.write("cgroup/app/memory.max", "not-a-number\n");
        assert!(bad_v2.available().is_err());

        let bad_v1 = FakeSys::new("bad-v1", host_kib);
        bad_v1.write("proc/self/cgroup", "4:memory:/app\n");
        bad_v1.write("cgroup/memory/app/memory.limit_in_bytes", "bogus\n");
        assert!(bad_v1.available().is_err());

        let bad_v1_stat = FakeSys::new("bad-v1-stat", host_kib);
        bad_v1_stat.write("proc/self/cgroup", "4:memory:/app\n");
        bad_v1_stat.write("cgroup/memory/app/memory.limit_in_bytes", "18000000000\n");
        bad_v1_stat.write("cgroup/memory/app/memory.usage_in_bytes", "3000000000\n");
        bad_v1_stat.write("cgroup/memory/app/memory.stat", "cache 1000\n");
        assert!(bad_v1_stat.available().is_err());

        // 8. Container's visible v2 root "/" with a finite limit
        let v2_root = FakeSys::new("v2-root-limit", host_kib);
        v2_root.write("proc/self/cgroup", "0::/\n");
        v2_root.write("cgroup/memory.max", "19000000000\n");
        v2_root.write("cgroup/memory.current", "4000000000\n");
        v2_root.write("cgroup/memory.stat", "inactive_file 1000000000\n");
        assert_eq!(v2_root.available(), Ok(Available { bytes: 16_000_000_000, saw_limit: true }));

        // 9. Missing /proc/self/cgroup falls back to MemAvailable with saw_limit=false
        let no_cg = FakeSys::new("no-cgroup-file", host_kib);
        assert_eq!(no_cg.available(), Ok(Available { bytes: host_bytes, saw_limit: false }));

        // 10. Plan line notes when no cgroup memory limit was found
        no_cg.write("proc/self/limits", "Limit                     Soft Limit           Hard Limit           Units\nMax locked memory         unlimited            unlimited            bytes\n");
        no_cg.write("proc/self/status", "VmLck:\t       0 kB\n");
        let roots = Roots { proc: &no_cg.root.join("proc"), cgroup: &no_cg.root.join("cgroup") };
        let budget = EngramChoice::Fixed(Engram::Drive)
            .budget_at(None, 0, 1_732_464_640, (12, 104), false, roots)
            .unwrap();
        assert_eq!(budget.mode, Engram::Drive);
        assert!(budget.fits);
        assert!(budget.plan.contains("No memory limit found for this process: counted what the machine has free."), "{}", budget.plan);
    }

    #[test]
    fn auto_and_fixed_explain_in_gb_and_report_fit() {
        let stages12 = 1_732_464_640u64;
        let run = |tag: &str, mem_gb: u64, soft: &str, hard: &str, choice: EngramChoice| {
            let sys = FakeSys::new(tag, mem_gb * 1_000_000_000 / 1024);
            sys.write("proc/self/cgroup", "0::/app\n");
            sys.write("cgroup/app/memory.max", "max\n");
            sys.write(
                "proc/self/limits",
                &format!("Limit                     Soft Limit           Hard Limit           Units\nMax locked memory         {soft:<20} {hard:<20} bytes\n"),
            );
            sys.write("proc/self/status", "VmLck:\t       0 kB\n");
            let roots = Roots { proc: &sys.root.join("proc"), cgroup: &sys.root.join("cgroup") };
            choice.budget_at(None, 0, stages12, (12, 104), false, roots).unwrap()
        };

        // 520 GB free, 8 MiB soft+hard lock limit (ordinary user default): auto picks drive and tells what works for a hard limit.
        let b = run("auto-ulimit-hard", 520, "8388608", "8388608", EngramChoice::Auto);
        assert_eq!((b.mode, b.fits), (Engram::Drive, true));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("17.04 GB") && first.contains("520.00 GB") && first.contains("213.69 GB") && first.contains("203.07 GB"), "{first}");
        assert!(first.contains("8.4 MB") && first.contains("/etc/security/limits.d") && first.contains("LimitMEMLOCK=infinity") && first.contains("--ulimit memlock=-1"), "{first}");
        assert!(b.plan.lines().any(|l| l.starts_with("Engram bytes ")), "{}", b.plan);

        // 520 GB free, 8 MiB soft but unlimited hard limit: tells user 'ulimit -S -l unlimited'.
        let b = run("auto-ulimit-soft", 520, "8388608", "unlimited", EngramChoice::Auto);
        assert_eq!((b.mode, b.fits), (Engram::Drive, true));
        assert!(b.plan.lines().next().unwrap().contains("ulimit -S -l unlimited"), "{}", b.plan);

        // 520 GB free, unlimited lock: auto picks memory and tells how to use drive.
        let b = run("auto-mem", 520, "unlimited", "unlimited", EngramChoice::Auto);
        assert_eq!((b.mode, b.fits), (Engram::Memory, true));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("chose memory") && first.contains("213.69 GB") && first.contains("--engram drive") && first.contains("17.04 GB"), "{first}");

        // 64 GB free, unlimited lock: auto picks drive because of RAM.
        let b = run("auto-ram", 64, "unlimited", "unlimited", EngramChoice::Auto);
        assert_eq!((b.mode, b.fits), (Engram::Drive, true));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("chose drive") && first.contains("17.04 GB") && first.contains("64.00 GB") && first.contains("213.69 GB"), "{first}");

        // 12 GB free: neither fits -> fits=false.
        let b = run("auto-small", 12, "unlimited", "unlimited", EngramChoice::Auto);
        assert_eq!((b.mode, b.fits), (Engram::Drive, false));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("does not fit") && first.contains("17.04 GB") && first.contains("--chats"), "{first}");

        // Fixed memory with 520 GB free, 8 MiB hard lock: fits=false, names limits.d/systemd/docker and offers drive.
        let b = run("fixed-mem-ulimit", 520, "8388608", "8388608", EngramChoice::Fixed(Engram::Memory));
        assert_eq!((b.mode, b.fits), (Engram::Memory, false));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("does not fit") && first.contains("/etc/security/limits.d") && first.contains("--engram drive"), "{first}");

        // Fixed memory with 64 GB free: fits=false, suggests --engram drive and ENGRAM=drive for deepseek.sh.
        let b = run("fixed-mem-ram", 64, "unlimited", "unlimited", EngramChoice::Fixed(Engram::Memory));
        assert_eq!((b.mode, b.fits), (Engram::Memory, false));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("--engram drive") && first.contains("ENGRAM=drive"), "{first}");

        // Fixed drive with 520 GB free and unlimited lock: suggests --engram memory and ENGRAM=memory for deepseek.sh.
        let b = run("fixed-drv-mem-fits", 520, "unlimited", "unlimited", EngramChoice::Fixed(Engram::Drive));
        assert_eq!((b.mode, b.fits), (Engram::Drive, true));
        let first = b.plan.lines().next().unwrap();
        assert!(first.contains("--engram memory") && first.contains("ENGRAM=memory"), "{first}");

        // Fixed drive with 12 GB free: fits=false.
        let b = run("fixed-drv-small", 12, "unlimited", "unlimited", EngramChoice::Fixed(Engram::Drive));
        assert_eq!((b.mode, b.fits), (Engram::Drive, false));
        assert!(b.plan.lines().next().unwrap().contains("does not fit"));
    }

    #[test]
    fn docker_container_reads_visible_cgroup_root_when_group_path_is_absent_or_dotdot() {
        let host_kib = 512 * 1024 * 1024; // 512 GiB

        // Ordinary docker run -m 32g on cgroup v1: /proc/self/cgroup has host path /docker/<id>,
        // that subfolder does not exist inside the container, and /sys/fs/cgroup/memory IS the container's group.
        let v1_docker = FakeSys::new("v1-docker-32g", host_kib);
        v1_docker.write("proc/self/cgroup", "4:memory:/docker/deadbeef1234567890\n");
        v1_docker.write("cgroup/memory/memory.limit_in_bytes", "34359738368\n"); // 32 GiB
        v1_docker.write("cgroup/memory/memory.usage_in_bytes", "4359738368\n");
        v1_docker.write("cgroup/memory/memory.stat", "total_inactive_file 1000000000\n");
        assert_eq!(v1_docker.available(), Ok(Available { bytes: 31_000_000_000, saw_limit: true }));

        // cgroup v2 container whose path holds ".." (or does not exist inside), with finite memory.max at the visible root.
        let v2_dotdot = FakeSys::new("v2-dotdot-root-limit", host_kib);
        v2_dotdot.write("proc/self/cgroup", "0::/../../host/slice\n");
        v2_dotdot.write("cgroup/memory.max", "24000000000\n");
        v2_dotdot.write("cgroup/memory.current", "5000000000\n");
        v2_dotdot.write("cgroup/memory.stat", "inactive_file 1000000000\n");
        assert_eq!(v2_dotdot.available(), Ok(Available { bytes: 20_000_000_000, saw_limit: true }));

        let v2_missing = FakeSys::new("v2-missing-root-limit", host_kib);
        v2_missing.write("proc/self/cgroup", "0::/system.slice/docker-deadbeef.scope\n");
        v2_missing.write("cgroup/memory.max", "24000000000\n");
        v2_missing.write("cgroup/memory.current", "5000000000\n");
        v2_missing.write("cgroup/memory.stat", "inactive_file 1000000000\n");
        assert_eq!(v2_missing.available(), Ok(Available { bytes: 20_000_000_000, saw_limit: true }));
    }

    #[test]
    fn missing_broken_link_dir_truncated_and_two_drive_symlinks() {
        use std::os::unix::fs::symlink;
        let sys = FakeSys::new("shards-4c", 64 * 1024 * 1024);
        sys.write("proc/self/cgroup", "0::/app\n");
        sys.write("cgroup/app/memory.max", "max\n");
        sys.write("proc/self/limits", "Max locked memory         unlimited            unlimited            bytes\n");
        sys.write("proc/self/status", "VmLck:\t       0 kB\n");
        let roots = Roots { proc: &sys.root.join("proc"), cgroup: &sys.root.join("cgroup") };
        let check = |dir: &Path| {
            EngramChoice::Fixed(Engram::Drive).budget_at(Some(dir), 0, 1_732_464_640, (12, 104), false, roots)
        };

        // 1. Missing shard names expected files and --engram-dir / ENGRAM_DIR.
        let empty = sys.root.join("empty");
        fs::create_dir_all(&empty).unwrap();
        let err = check(&empty).unwrap_err();
        assert!(err.contains("model-00047-of-00048.safetensors") && err.contains("model-00048-of-00048.safetensors"), "{err}");
        assert!(err.contains("--engram-dir") && err.contains("ENGRAM_DIR"), "{err}");

        // 2. Broken symlink names "broken symlink" and its target.
        let broken = sys.root.join("broken");
        fs::create_dir_all(&broken).unwrap();
        let gone = sys.root.join("gone-nvme/shard47.safetensors");
        symlink(&gone, broken.join(shard_name(47))).unwrap();
        let err = check(&broken).unwrap_err();
        assert!(err.contains("broken symlink") && err.contains("gone-nvme/shard47.safetensors"), "{err}");

        // 3. Directory in place of shard file is refused clearly.
        let as_dir = sys.root.join("as_dir");
        fs::create_dir_all(as_dir.join(shard_name(47))).unwrap();
        let err = check(&as_dir).unwrap_err();
        assert!(err.contains("regular file"), "{err}");

        // 4. Truncated shard names bytes and sha256sum.
        let short = sys.root.join("short");
        fs::create_dir_all(&short).unwrap();
        fs::write(short.join(shard_name(47)), vec![0u8; 4096]).unwrap();
        let err = check(&short).unwrap_err();
        assert!(err.contains("truncated") && err.contains("4096") && err.contains("sha256sum"), "{err}");

        // 5. Two-drive setup: shard 47 and shard 48 symlinked from two separate folders both pass budget and O_DIRECT probe.
        let (drive_a, drive_b, links) = (sys.root.join("nvme0"), sys.root.join("nvme1"), sys.root.join("engram-links"));
        for d in [&drive_a, &drive_b, &links] { fs::create_dir_all(d).unwrap(); }
        let (a, b) = (drive_a.join("part-a.safetensors"), drive_b.join("part-b.safetensors"));
        let make_sparse = |p: &Path, len: u64| {
            let f = fs::File::create(p).unwrap();
            f.set_len(len).unwrap();
        };
        make_sparse(&a, PUBLISHED[0]);
        make_sparse(&b, PUBLISHED[1]);
        symlink(&a, links.join(shard_name(47))).unwrap();
        symlink(&b, links.join(shard_name(48))).unwrap();
        let budget = check(&links).unwrap();
        assert_eq!((budget.mode, budget.fits), (Engram::Drive, true));
        drive::probe_direct(&links.join(shard_name(47))).unwrap();
        drive::probe_direct(&links.join(shard_name(48))).unwrap();
    }

    #[test]
    fn cgroup_v2_memory_high_bounds_available_room() {
        let host_kib = 512 * 1024 * 1024; // 512 GiB

        // Leaf group sets memory.high while memory.max is unlimited ("max").
        let leaf = FakeSys::new("v2-high-leaf", host_kib);
        leaf.write("proc/self/cgroup", "0::/user.slice/app.scope\n");
        leaf.write("cgroup/user.slice/app.scope/memory.max", "max\n");
        leaf.write("cgroup/user.slice/app.scope/memory.high", "20000000000\n");
        leaf.write("cgroup/user.slice/app.scope/memory.current", "5000000000\n");
        leaf.write("cgroup/user.slice/app.scope/memory.stat", "inactive_file 1000000000\n");
        assert_eq!(leaf.available(), Ok(Available { bytes: 16_000_000_000, saw_limit: true }));

        // Message names the deciding memory.high file.
        leaf.write("proc/self/limits", "Max locked memory         unlimited            unlimited            bytes\n");
        leaf.write("proc/self/status", "VmLck:\t       0 kB\n");
        let roots = Roots { proc: &leaf.root.join("proc"), cgroup: &leaf.root.join("cgroup") };
        let b = EngramChoice::Fixed(Engram::Drive).budget_at(None, 0, 1_732_464_640, (12, 104), false, roots).unwrap();
        assert!(!b.fits);
        assert!(b.plan.contains("user.slice/app.scope/memory.high"), "{}", b.plan);

        // Ancestor slice sets memory.high tighter than the leaf's memory.max.
        let slice = FakeSys::new("v2-high-slice", host_kib);
        slice.write("proc/self/cgroup", "0::/user.slice/app.scope\n");
        slice.write("cgroup/user.slice/memory.max", "max\n");
        slice.write("cgroup/user.slice/memory.high", "32000000000\n");
        slice.write("cgroup/user.slice/memory.current", "10000000000\n");
        slice.write("cgroup/user.slice/memory.stat", "inactive_file 2000000000\n");
        slice.write("cgroup/user.slice/app.scope/memory.max", "256000000000\n");
        slice.write("cgroup/user.slice/app.scope/memory.high", "max\n");
        slice.write("cgroup/user.slice/app.scope/memory.current", "2000000000\n");
        slice.write("cgroup/user.slice/app.scope/memory.stat", "inactive_file 0\n");
        assert_eq!(slice.available(), Ok(Available { bytes: 24_000_000_000, saw_limit: true }));
        slice.write("proc/self/limits", "Max locked memory         unlimited            unlimited            bytes\n");
        slice.write("proc/self/status", "VmLck:\t       0 kB\n");
        let roots = Roots { proc: &slice.root.join("proc"), cgroup: &slice.root.join("cgroup") };
        let b = EngramChoice::Auto.budget_at(None, 0, 1_732_464_640, (12, 104), false, roots).unwrap();
        assert_eq!((b.mode, b.fits), (Engram::Drive, true));
        assert!(b.plan.contains("user.slice/memory.high"), "{}", b.plan);

        // Unparseable memory.high stays an error naming the file.
        let bad_high = FakeSys::new("v2-bad-high", host_kib);
        bad_high.write("proc/self/cgroup", "0::/app\n");
        bad_high.write("cgroup/app/memory.high", "bogus\n");
        let err = bad_high.available().unwrap_err();
        assert!(err.contains("memory.high"), "{err}");
    }

    #[test]
    fn cap_ipc_lock_bypasses_rlimit_memlock() {
        // Linux mlock(2) ignores RLIMIT_MEMLOCK whenever CAP_IPC_LOCK (bit 14 in CapEff) is held
        // in the initial user namespace, even with an 8 MiB ulimit -l.
        let stages12 = 1_732_464_640u64;
        let run = |tag: &str, cap_eff: &str, uid_map: Option<&str>| {
            let sys = FakeSys::new(tag, 520 * 1_000_000_000 / 1024);
            sys.write("proc/self/cgroup", "0::/app\n");
            sys.write("cgroup/app/memory.max", "max\n");
            sys.write("proc/self/limits", "Max locked memory         8388608              8388608              bytes\n");
            sys.write("proc/self/status", &format!("VmLck:\t       0 kB\nCapEff:\t{cap_eff}\n"));
            if let Some(map) = uid_map {
                sys.write("proc/self/uid_map", map);
            }
            let roots = Roots { proc: &sys.root.join("proc"), cgroup: &sys.root.join("cgroup") };
            (
                EngramChoice::Auto.budget_at(None, 0, stages12, (12, 104), false, roots).unwrap(),
                EngramChoice::Fixed(Engram::Memory).budget_at(None, 0, stages12, (12, 104), false, roots).unwrap(),
            )
        };

        // Unprivileged process without CAP_IPC_LOCK must still respect the 8 MiB limit.
        let (unpriv_auto, unpriv_mem) = run("cap-unpriv", "0000000000000000", None);
        assert_eq!((unpriv_auto.mode, unpriv_auto.fits), (Engram::Drive, true));
        assert!(!unpriv_mem.fits);

        // Privileged process holding CAP_IPC_LOCK (bit 14 = 0x4000) in initial userns can lock the 203.07 GB tables.
        let (root_auto, root_mem) = run("cap-ipc-lock", "0000000000004000", None);
        assert_eq!((root_auto.mode, root_auto.fits), (Engram::Memory, true), "{}", root_auto.plan);
        assert_eq!((root_mem.mode, root_mem.fits), (Engram::Memory, true), "{}", root_mem.plan);

        let (init_auto, init_mem) = run("cap-init-ns", "0000000000004000", Some("         0          0 4294967295\n"));
        assert_eq!((init_auto.mode, init_auto.fits), (Engram::Memory, true), "{}", init_auto.plan);
        assert_eq!((init_mem.mode, init_mem.fits), (Engram::Memory, true), "{}", init_mem.plan);

        // Container root in a child user namespace has CAP_IPC_LOCK in CapEff, but mlock(2) uses
        // capable(CAP_IPC_LOCK) against init_user_ns, so auto must NOT choose memory and fail at mlock.
        for (tag, map) in [
            ("cap-userns-rootless", "         0       1000          1\n"),
            ("cap-userns-subuid", "         0     100000      65536\n"),
            ("cap-userns-empty", ""),
        ] {
            let (ns_auto, ns_mem) = run(tag, "000001ffffffffff", Some(map));
            assert_eq!((ns_auto.mode, ns_auto.fits), (Engram::Drive, true), "{tag}: {}", ns_auto.plan);
            assert!(!ns_mem.fits, "{tag}: {}", ns_mem.plan);
        }
    }

    #[test]
    fn engram_doc_table_matches_real_four_and_eight_card_host_bytes() {
        use crate::DeepSeek;
        use model::Family;
        use pack::deepseek::ROUTED;

        let doc = include_str!("../../../docs/deepseek-engram.md");
        let readme = include_str!("../README.md");
        let config = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let sizes_obj = config.at("config").object().unwrap();
        let sizes = crate::Sizes::read(sizes_obj).unwrap();
        let digest = include_str!("../tests/index.sha256").trim();
        let locked: u64 = PUBLISHED.iter().map(|s| s.next_multiple_of(PAGE as u64)).sum();

        for (cards, chats, label, experts) in [
            (4usize, 1u8, "| 4 V100s (host experts) |", ROUTED as u64),
            (8usize, 3u8, "| 8 V100s (host experts) |", ROUTED as u64),
            (12usize, 8u8, "| 12 V100s |", 0u64),
        ] {
            let images: Vec<_> = (0..cards)
                .map(|r| crate::Image::with_planes(&sizes, pack::Rank::new(r, cards).unwrap()).unwrap())
                .collect();
            let heads: Vec<_> = images
                .iter()
                .map(|img| img.reserved_head(sizes_obj.clone(), digest).unwrap())
                .collect();
            let fam = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
            let stages = fam.host_bytes().next_multiple_of(4096);
            let res = reserve(cards, fam.recorded_rounds(chats)).unwrap();
            let mem = locked + MAP + experts + stages + res;
            let drv = drive::BYTES as u64 + MAP + experts + stages + res;

            let row = doc
                .lines()
                .find(|l| l.starts_with(label))
                .unwrap_or_else(|| panic!("missing row {label} in docs/deepseek-engram.md"));
            let cols: Vec<&str> = row.split('|').map(str::trim).filter(|c| !c.is_empty()).collect();
            assert_eq!(cols.len(), 7, "unexpected row format: {row}");
            assert_eq!(
                (cols[3], cols[4], cols[5], cols[6]),
                (
                    format!("{:.2}", stages as f64 / 1e9).as_str(),
                    format!("{:.2}", res as f64 / 1e9).as_str(),
                    format!("{:.2}", mem as f64 / 1e9).as_str(),
                    format!("{:.2}", drv as f64 / 1e9).as_str(),
                ),
                "{cards} V100s row in docs/deepseek-engram.md disagrees with DeepSeek::host_bytes() ({stages} B): {row}"
            );
            if cards == 4 || cards == 8 {
                let rrow = readme
                    .lines()
                    .find(|l| l.starts_with(&format!("| {cards} |")))
                    .unwrap_or_else(|| panic!("missing {cards}-card row in crates/deepseek/README.md"));
                let rcols: Vec<&str> = rrow.split('|').map(str::trim).filter(|c| !c.is_empty()).collect();
                assert_eq!(
                    (rcols[3], rcols[4]),
                    (format!("{:.2} GB", mem as f64 / 1e9).as_str(), format!("{:.2} GB", drv as f64 / 1e9).as_str()),
                    "crates/deepseek/README.md {cards}-card row disagrees with check: {rrow}"
                );
                let off_stages = fam.with_processor(false).unwrap().host_bytes().next_multiple_of(4096);
                let off_mem = locked + MAP + experts + off_stages + res;
                let off_drv = drive::BYTES as u64 + MAP + experts + off_stages + res;
                let pair = format!("{:.2} / {:.2} GB", off_mem as f64 / 1e9, off_drv as f64 / 1e9);
                assert!(doc.contains(&pair), "docs/deepseek-engram.md missing {cards}-card --processor off pair '{pair}'");
            }
        }
        // Also verify the 8-card EXL3 row in docs/deepseek-engram.md against DeepSeek::host_bytes().
        let f8_exl3 = DeepSeek::with_exl3(sizes_obj, |rank| {
            pack::deepseek::Stage::of(rank)
                .unwrap()
                .layers()
                .map(|i| (i, pack::deepseek::LayerExl3 { native: 150, held: 234, tr_words: 160_000_000 }))
                .collect()
        })
        .unwrap();
        let stages = f8_exl3.host_bytes().next_multiple_of(4096);
        let res = reserve(8, f8_exl3.recorded_rounds(3)).unwrap();
        let mem = locked + MAP + stages + res;
        let drv = drive::BYTES as u64 + MAP + stages + res;
        let row = doc.lines().find(|l| l.starts_with("| 8 V100s (EXL3) |")).expect("missing 8-card EXL3 row");
        let cols: Vec<&str> = row.split('|').map(str::trim).filter(|c| !c.is_empty()).collect();
        assert_eq!(
            (cols[3], cols[4], cols[5], cols[6]),
            (
                format!("{:.2}", stages as f64 / 1e9).as_str(),
                format!("{:.2}", res as f64 / 1e9).as_str(),
                format!("{:.2}", mem as f64 / 1e9).as_str(),
                format!("{:.2}", drv as f64 / 1e9).as_str(),
            ),
            "8-card EXL3 row in docs/deepseek-engram.md disagrees with host_bytes(): {row}"
        );
    }

    #[test]
    fn memlock_cure_command_works_with_finite_hard_limit() {
        use std::process::Command;

        // Soft 8 MiB, finite hard 250 GB (>= 203.07 GB locked, < unlimited):
        // the recommended command must succeed in both POSIX /bin/sh and bash when the hard limit is finite.
        let sys = FakeSys::new("finite-hard-cure", 520 * 1_000_000_000 / 1024);
        sys.write("proc/self/cgroup", "0::/app\n");
        sys.write("cgroup/app/memory.max", "max\n");
        sys.write("proc/self/limits", "Max locked memory         8388608              250000000000         bytes\n");
        sys.write("proc/self/status", "VmLck:\t       0 kB\n");
        let roots = Roots { proc: &sys.root.join("proc"), cgroup: &sys.root.join("cgroup") };
        let budget = EngramChoice::Fixed(Engram::Memory)
            .budget_at(None, 0, 1_732_464_640, (12, 104), false, roots)
            .unwrap();
        assert!(!budget.fits);
        let first = budget.plan.lines().next().unwrap();
        let start = first.find("run '").expect("expected a run '...' cure") + 5;
        let cmd = &first[start..start + first[start..].find('\'').unwrap()];

        for shell in ["/bin/sh", "bash"] {
            let out = Command::new(shell)
                .args(["-c", &format!("ulimit -S -l 64 && ulimit -H -l 1024 && {cmd} && ulimit -S -l")])
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "1024",
                "{shell}: recommended command `{cmd}` failed under a finite hard limit: out={} err={}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
