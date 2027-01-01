// SPDX-License-Identifier: Apache-2.0
//! Self-spawn to observe real exit codes. Also compiled with panic=abort.
use card::{Fault, What};
use std::{env, process::Command, sync::Barrier, thread, time::Duration};
use units::{CardNo, PieceNo};
use watch::Watch;

const SECOND: Duration = Duration::from_secs(1);

/// Two teams of one card each. The second is late, and the first one's card finds in the same moment that it is told to stop.
fn teams() -> ! {
    let one = 1.try_into().unwrap();
    let [first, second]: [Watch; 2] = Watch::teams(2.try_into().unwrap(), one, one.into(), SECOND * 3).unwrap().try_into().ok().unwrap();
    for team in [&first, &second] {
        team.progress("pack", 7, 9).unwrap();
    }
    let idle = first.clone();
    thread::spawn(move || {
        idle.drive(CardNo(0), || {
            while !idle.stop().load(std::sync::atomic::Ordering::Acquire) {
                std::hint::spin_loop();
            }
            Err(Fault::new(What::Stopped))
        })
    });
    let _late = second.order(PieceNo(9), "write", Duration::from_millis(50)).unwrap();
    thread::park();
    panic!("the engine continued after a fault")
}

fn serve(case: &str) -> ! {
    if case.starts_with("team") {
        teams()
    }
    let start = if case == "start" { Duration::from_millis(60) } else { SECOND * 3 };
    let w = Watch::start(2.try_into().unwrap(), 2.try_into().unwrap(), start).unwrap();
    w.progress("pack", 7, 9).unwrap();
    match case {
        "start" => thread::park(),
        "driver" => {
            for i in 0..1002 {
                w.event(&format!("event {i}\ncontinued")).unwrap();
            }
            w.die(Fault {
                card: Some(1),
                place: vec!["record".into()],
                what: What::Driver { call: "cuStreamQuery", code: 700, name: "CUDA_ERROR_ILLEGAL_ADDRESS".into() },
            })
        }
        "held" => {
            // As the driver does while programs are in line that wait for a card which has stopped.
            extern "C" fn tidy() {
                loop {
                    thread::park()
                }
            }
            unsafe extern "C" {
                fn atexit(work: extern "C" fn()) -> std::ffi::c_int;
            }
            // SAFETY: the function stays where it is until the process is gone.
            assert_eq!(unsafe { atexit(tidy) }, 0);
            watch::before_the_end(|| eprintln!("the open answers are out"));
            w.die(Fault::refused("the cards are held"))
        }
        "full" => {
            // As while somebody gives much memory back: nobody else in the program gets any from the system.
            unsafe extern "C" {
                fn setrlimit(what: std::ffi::c_int, limits: *const [u64; 2]) -> std::ffi::c_int;
            }
            const ALL_MEMORY: std::ffi::c_int = 9;
            // SAFETY: reads two numbers.
            assert_eq!(unsafe { setrlimit(ALL_MEMORY, &[0, 0]) }, 0);
            assert!(thread::Builder::new().spawn(|| ()).is_err(), "there is memory for a thread");
            w.die(Fault::refused("no memory is to be had"))
        }
        "race" => {
            let race = Barrier::new(2);
            thread::scope(|s| {
                for name in ["reader failed", "writer failed"] {
                    let (race, w) = (&race, &w);
                    s.spawn(move || {
                        race.wait();
                        w.die(Fault::refused(name))
                    });
                }
            });
        }
        "stall" | "other" => {
            // the thread that everybody waits for sits in a launch, and has kept a line of its trace
            thread::spawn(|| {
                card::stands::drives(1);
                card::stands::expect_lines(1);
                card::stands::record(format_args!("line-part 27"));
                card::stands::inside("experts.moe", || card::stands::inside("cuStreamWaitEvent", thread::park))
            });
            let r = w.order(PieceNo(27), "read", SECOND).unwrap();
            r.done(CardNo(0), r.number()).unwrap();
            r.step(CardNo(1), if case == "stall" { "head" } else { "norm" }, Duration::from_millis(50)).unwrap();
            thread::park()
        }
        "end" => {
            // a round is still under way when the desk ends, and the card answers it before its loop returns
            let r = w.order(PieceNo(3), "write", SECOND).unwrap();
            r.done(CardNo(0), r.number()).unwrap();
            w.end().unwrap();
            w.drive(CardNo(0), || Ok(()));
            w.drive(CardNo(1), || r.done(CardNo(1), r.number()));
            thread::sleep(SECOND * 4); // longer than the start may take
            std::process::exit(0)
        }
        "clean" => {
            // Simulates CUDA's slow user-space atexit teardown while cards are already quiet.
            extern "C" fn slow_driver_teardown() {
                thread::sleep(Duration::from_secs(10));
            }
            unsafe extern "C" {
                fn atexit(work: extern "C" fn()) -> std::ffi::c_int;
            }
            // SAFETY: function stays mapped for the life of the process.
            assert_eq!(unsafe { atexit(slow_driver_teardown) }, 0);
            w.end().unwrap();
            w.drive(CardNo(0), || Ok(()));
            w.drive(CardNo(1), || Ok(()));
            eprintln!("honeypot: stopped cleanly");
            use std::io::Write;
            let _ = std::io::stderr().flush();
            watch::end_clean()
        }
        "after" => {
            w.end().unwrap();
            assert!(w.order(PieceNo(4), "write", SECOND).is_err());
            thread::park()
        }
        "last" => {
            let r = w.order(PieceNo(5), "write", Duration::from_millis(50)).unwrap();
            w.end().unwrap();
            r.done(CardNo(1), r.number()).unwrap();
            thread::park()
        }
        "return" | "panic" => {
            thread::scope(|s| {
                s.spawn(|| {
                    w.drive(CardNo(1), || {
                        if case == "panic" {
                            panic!("worker vanished")
                        }
                        Ok(())
                    })
                });
            });
        }
        _ => panic!("unknown case"),
    }
    panic!("the engine continued after a fault")
}

fn main() {
    if let Ok(case) = env::var("WATCH_TEST_CASE") {
        serve(&case);
    }
    for (case, code, words) in [
        ("start", 78, "still starting"),
        ("driver", 71, "card 1: record: cuStreamQuery says CUDA_ERROR_ILLEGAL_ADDRESS (700)"),
        ("stall", 70, "card 1 order 27 round 1 step head"),
        ("return", 75, "card 1 thread returned"),
        ("panic", 76, "worker vanished"),
        ("race", 74, "failed"),
        ("held", 74, "the cards are held"),
        ("full", 74, "no memory is to be had"),
        ("after", 74, "an order after the end"),
        ("last", 70, "card 0 order 5 round 1"),
        ("team", 70, "team 1: card 0 order 9 round 1 step write late"),
    ] {
        let run = Command::new("timeout").arg("5").arg(env::current_exe().unwrap()).env("WATCH_TEST_CASE", case).output().unwrap();
        let log = String::from_utf8(run.stderr).unwrap();
        assert_eq!(run.status.code(), Some(code), "{case}: {log}");
        assert_eq!(log.matches("HONEYPOT-FAULT ").count(), 1);
        assert!(log.contains(words), "{case}: {log}");
        let phase = if matches!(case, "after" | "last") { "Ending" } else { "Starting { step: \"pack\", done: 7, total: 9 }" };
        assert!(log.contains(&format!("before fault: {phase}")), "{case}: {log}");
        assert!(log.contains("Xid in last minute"));
        assert!(log.contains("card 0:") && (case == "team" || log.contains("card 1:")), "{case}: no card inventory");
        if case == "held" {
            assert!(log.ends_with("the open answers are out\n"), "{log}");
        }
        if case == "driver" {
            let (live, report) = log.split_once("HONEYPOT-FAULT").unwrap();
            assert_eq!(live.lines().count(), 1002);
            let events = report.split_once("last 1000 events\n").unwrap().1.split_once("Xid in").unwrap().0;
            assert_eq!(events.lines().count(), 1000);
            assert!(events.lines().next().unwrap().contains("event 2\\ncontinued"));
            assert!(events.lines().last().unwrap().contains("event 1001\\ncontinued"));
        }
        if case == "stall" {
            let stands: Vec<_> = log.lines().filter(|l| l.starts_with("card 1's thread: in experts.moe for ") && l.contains(" ms, in cuStreamWaitEvent for ")).collect();
            assert_eq!(stands.len(), 1, "{log}");
            assert!(log.ends_with("\nline-part 27\n"), "a trace that was not written is lost: {log}");
        }
        if case == "race" {
            assert_ne!(log.contains("reader failed"), log.contains("writer failed"));
        }
        println!("{case} exited {code} with one report");
    }
    let run = Command::new("timeout").arg("9").arg(env::current_exe().unwrap()).env("WATCH_TEST_CASE", "end").output().unwrap();
    assert_eq!((run.status.code(), String::from_utf8_lossy(&run.stderr).as_ref()), (Some(0), ""), "an end in order is no fault");
    let run = Command::new("timeout").arg("2").arg(env::current_exe().unwrap()).env("WATCH_TEST_CASE", "clean").output().unwrap();
    assert_eq!(
        (run.status.code(), String::from_utf8_lossy(&run.stderr).as_ref()),
        (Some(0), "honeypot: stopped cleanly\n"),
        "clean shutdown must bypass slow driver atexit teardown and keep flushed logs"
    );
}
