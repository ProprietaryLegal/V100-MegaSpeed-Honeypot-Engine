// SPDX-License-Identifier: Apache-2.0
//! Fault checks for `watch::end_clean` (`a9d65c75`).

use std::env;
use std::process::Command;
use std::time::Duration;
use units::PieceNo;
use watch::Watch;

/// `watch::end_clean()` must not exit 0 if `Watch` has tripped a fault after `w.end()`.
#[test]
fn serving_2_end_clean_must_not_exit_zero_after_fault() {
    if env::var_os("WATCH_SERVING_2_CHILD").is_some() {
        let w = Watch::start(
            2.try_into().unwrap(),
            2.try_into().unwrap(),
            Duration::from_secs(3),
        )
        .unwrap();
        w.progress("pack", 7, 9).unwrap();
        w.end().unwrap();
        // Same post-end fault as `"after"` in `tests/process.rs` (expected exit 74).
        assert!(w.order(PieceNo(4), "write", Duration::from_secs(1)).is_err());
        watch::end_clean();
    }
    let run = Command::new("timeout")
        .arg("5")
        .arg(env::current_exe().unwrap())
        .args(["--exact", "serving_2_end_clean_must_not_exit_zero_after_fault"])
        .env("WATCH_SERVING_2_CHILD", "1")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&run.stderr);
    assert_eq!(
        run.status.code(),
        Some(74),
        "watch::end_clean masked a tripped fault with exit {:?}: {log}",
        run.status.code(),
    );
    assert!(log.contains("HONEYPOT-FAULT 74"), "missing fault report: {log}");
}

/// A fault tripped before `w.end()` (for example during startup) also keeps its exit code and line.
#[test]
fn end_clean_keeps_earlier_fault_exit_code_and_line() {
    if env::var_os("WATCH_SERVING_2_EARLY").is_some() {
        let w = Watch::start(
            2.try_into().unwrap(),
            2.try_into().unwrap(),
            Duration::from_secs(3),
        )
        .unwrap();
        // Invalid start progress (done > total) trips Exit::Refused (74) before w.end().
        assert!(w.progress("pack", 10, 9).is_err());
        watch::end_clean();
    }
    let run = Command::new("timeout")
        .arg("5")
        .arg(env::current_exe().unwrap())
        .args(["--exact", "end_clean_keeps_earlier_fault_exit_code_and_line"])
        .env("WATCH_SERVING_2_EARLY", "1")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&run.stderr);
    assert_eq!(
        run.status.code(),
        Some(74),
        "watch::end_clean masked an earlier fault with exit {:?}: {log}",
        run.status.code(),
    );
    assert!(log.contains("HONEYPOT-FAULT 74"), "missing fault report: {log}");
}
