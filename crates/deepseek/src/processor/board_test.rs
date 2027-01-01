// SPDX-License-Identifier: Apache-2.0
//! Use the production service, four real layer panels and a single test card.
//! The child maps only the shared ticket and row area, as a serving card does.
use super::*;
use std::{env, fs, os::fd::AsRawFd, path::PathBuf, process::Command};

#[test]
#[ignore = "needs one card, four layer 15 quarters, the captured round and the expert library"]
fn board_handoff() {
    handoff(&env::var("HONEYPOT_BOARD_SCRIPT").unwrap_or("tests/host_board.py".into()));
}

#[test]
#[ignore = "needs board_handoff's panels and HONEYPOT_EXPERT_ROUTES"]
fn group_handoff() {
    handoff("tests/sweep_host.py");
}

fn handoff(script: &str) {
    unsafe extern "C" {
        fn mmap(
            addr: *mut std::ffi::c_void,
            size: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut std::ffi::c_void;
    }
    let path = PathBuf::from(env::var_os("HONEYPOT_EXPERT_PANELS").unwrap());
    let panels = std::array::from_fn(|rank| {
        let data = fs::read(path.join(format!("layer15.{rank}"))).unwrap();
        assert_eq!(data.len(), LAYER);
        &*data.leak()
    });
    let file = PathBuf::from("/dev/shm").join(format!("expert-rows-{}-{:?}", std::process::id(), std::thread::current().id()));
    let f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&file)
        .unwrap();
    f.set_len(BYTES).unwrap();
    // SAFETY: new zeroed file of the requested size. Shared, read and write.
    let at = unsafe { mmap(std::ptr::null_mut(), BYTES as usize, 3, 1, f.as_raw_fd(), 0) };
    assert_ne!(at as isize, -1);
    // SAFETY: page aligned and mapped for the test process lifetime.
    let words = unsafe { std::slice::from_raw_parts(at.cast(), WORDS) };
    let b = Board::new(panels, 15, 1, words);
    let cpus = Cpus::choose(8, 1).unwrap();
    let pack = pack::Pack::open(env::var_os("HONEYPOT_EXPERT_PACK").unwrap()).unwrap();
    let service = start(vec![b], cpus.workers, cpus.receiver, embeddings(&pack).unwrap()).unwrap();
    let status = Command::new("python3")
        .args(["-B", script])
        .arg(&file)
        .status()
        .unwrap();
    drop(service);
    fs::remove_file(file).unwrap();
    assert!(status.success());
    assert!(words[0].load(Acquire) > 6);
    assert_eq!(words[0].load(Acquire), words[16].load(Acquire));
    assert_eq!(words[17].load(Acquire), 0);
}
