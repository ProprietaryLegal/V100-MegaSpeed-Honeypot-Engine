// SPDX-License-Identifier: Apache-2.0
//! Where the experts lie on a machine with two memories. Some processors are cut in two, or there are two of them, and each half reads the memory beside it faster than the
//! other's. PLI Labs' four-card build (v41ram/store.h) MEASURED with eight threads: 74 GB/s where each half reads what lies beside it, 70 where the pages lie in both by
//! turns, 61 with all of them in one.
use super::HALVES;
use std::{fs, io, path::Path, sync::OnceLock};

const NODES: &str = "/sys/devices/system/node";
/// For whatever else runs here.
const SPARE: u64 = 15_000_000_000;

/// How the experts' pages are laid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lay {
    /// One memory, or more than two: as the system does it.
    Anywhere,
    /// One of the two has not the room for its half.
    ByTurns([u32; HALVES]),
    /// The quarters of a board's first two cards in the first one, those of the other two in the second.
    Halves([u32; HALVES]),
}

/// "0-1,3" as the system writes a list.
fn list(text: &str) -> Option<Vec<usize>> {
    let part = |part: &str| {
        let (from, to) = part.split_once('-').unwrap_or((part, part));
        Some(from.parse::<usize>().ok()?..=to.parse().ok()?)
    };
    text.trim().split(',').map(part).collect::<Option<Vec<_>>>().map(|parts| parts.into_iter().flatten().collect())
}

fn read(path: &Path) -> io::Result<String> {
    fs::read_to_string(path).map_err(|why| io::Error::new(why.kind(), format!("{}: {why}", path.display())))
}

/// The memories that a processor stands beside, and which processors these are.
fn nodes() -> io::Result<Vec<(u32, Vec<usize>)>> {
    let memories = match read(&Path::new(NODES).join("has_memory")) {
        Err(why) if why.kind() == io::ErrorKind::NotFound => return Ok(vec![]), // a system that knows of one memory only
        found => found?,
    };
    let wrong = |what: &str| io::Error::other(format!("{NODES}: a list that says {what:?}"));
    let mut nodes = vec![];
    for node in list(&memories).ok_or_else(|| wrong(&memories))? {
        let beside = read(&Path::new(NODES).join(format!("node{node}/cpulist")))?;
        if !beside.trim().is_empty() {
            nodes.push((node as u32, list(&beside).ok_or_else(|| wrong(&beside))?));
        }
    }
    Ok(nodes)
}

/// Which half of a processor each of its threads is. Of one that is not cut in two all are in the first.
pub(super) fn half() -> io::Result<impl Fn(usize) -> usize> {
    let nodes = nodes()?;
    Ok(move |cpu: usize| match &nodes[..] {
        [_, (_, second)] => usize::from(second.contains(&cpu)),
        _ => 0,
    })
}

/// What a memory can give: what is free there or holds only what lies on a drive as well.
fn gives(text: &str) -> Option<u64> {
    let of = |name: &str| {
        let mut words = text.lines().find_map(|line| line.split_once(name))?.1.split_whitespace();
        words.next()?.parse::<u64>().ok().filter(|_| words.next() == Some("kB"))
    };
    Some((of(" MemFree:")? + of(" Active(file):")? + of(" Inactive(file):")?) * 1024)
}

/// `bytes`: what each half reads.
fn choose(nodes: &[(u32, Vec<usize>)], room: impl Fn(u32) -> io::Result<u64>, bytes: u64) -> io::Result<Lay> {
    let &[(one, _), (other, _)] = nodes else { return Ok(Lay::Anywhere) };
    let enough = |node| room(node).map(|there| there >= bytes + SPARE);
    Ok(if enough(one)? && enough(other)? { Lay::Halves([one, other]) } else { Lay::ByTurns([one, other]) })
}

/// The same choice for all cards.
#[derive(Default)]
pub(crate) struct Memory(OnceLock<Lay>);

impl Memory {
    /// The memories in which what this half of the workers reads is to lie, by turns if there are several. None: anywhere. The first who asks decides, before anybody has
    /// touched a page. `total`: what all experts take.
    pub(super) fn homes(&self, half: usize, total: u64) -> io::Result<Vec<u32>> {
        let room = |node| {
            let path = Path::new(NODES).join(format!("node{node}/meminfo"));
            gives(&read(&path)?).ok_or_else(|| io::Error::other(format!("{}: no free memory in it", path.display())))
        };
        let lay = match self.0.get() {
            Some(lay) => *lay,
            None => *{
                let lay = choose(&nodes()?, room, total / HALVES as u64)?;
                self.0.get_or_init(|| {
                    eprintln!("1214 experts in the host's memory: {lay:?}");
                    lay
                })
            },
        };
        Ok(match lay {
            Lay::Anywhere => vec![],
            Lay::ByTurns(nodes) => nodes.to_vec(),
            Lay::Halves(nodes) => vec![nodes[half]],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_half_gets_its_own_memory_if_both_have_the_room() {
        let two = [(0, vec![0, 1]), (3, vec![2, 3])];
        let room = |first: u64, second: u64| move |node: u32| Ok(if node == 0 { first } else { second });
        let half = 144_388_915_200;
        assert_eq!(choose(&two, room(half + SPARE, half + SPARE), half).unwrap(), Lay::Halves([0, 3]));
        assert_eq!(choose(&two, room(half + SPARE, half + SPARE - 1), half).unwrap(), Lay::ByTurns([0, 3]));
        assert_eq!(choose(&two[..1], room(0, 0), half).unwrap(), Lay::Anywhere);
        assert_eq!(choose(&[], room(0, 0), half).unwrap(), Lay::Anywhere);
        assert!(choose(&two, |_| Err(io::Error::other("no such file")), half).is_err(), "what cannot be read is no answer");
    }

    #[test]
    fn a_memory_gives_what_is_free_and_what_files_have() {
        // As Linux 7.0 writes it.
        let text = "Node 0 MemTotal:       528263488 kB\nNode 0 MemFree:        94726748 kB\nNode 0 Active(anon):     1000 kB\nNode 0 Active(file):   300000000 kB\nNode 0 Inactive(file): 62000000 kB\n";
        assert_eq!(gives(text), Some((94_726_748 + 300_000_000 + 62_000_000) * 1024));
        assert_eq!(gives("Node 0 MemFree: 5 kB\n"), None);
    }

    #[test]
    fn the_first_who_asks_decides_for_all() {
        let nodes = nodes().unwrap();
        if let Some((_, beside)) = nodes.last() {
            assert!(!beside.is_empty() && half().unwrap()(beside[0]) == usize::from(nodes.len() == 2));
        }
        let memory = Memory::default();
        for (lay, homes) in [(Lay::Anywhere, [vec![], vec![]]), (Lay::ByTurns([0, 3]), [vec![0, 3], vec![0, 3]]), (Lay::Halves([0, 3]), [vec![0], vec![3]])] {
            let memory = Memory(OnceLock::from(lay));
            assert_eq!([0, 1].map(|half| memory.homes(half, u64::MAX).unwrap()), homes);
        }
        let first = memory.homes(0, 2).unwrap();
        assert_eq!(first.len(), usize::from(nodes.len() == 2), "a byte for each half fits everywhere");
        assert_eq!(memory.homes(0, u64::MAX).unwrap(), first, "and later nobody asks for the room again");
    }
}
