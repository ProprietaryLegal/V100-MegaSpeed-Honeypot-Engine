// SPDX-License-Identifier: Apache-2.0
//! Brings a model onto its cards: a thread a card, a desk's thread a team, and the engine the door can ask. A team is as many cards as the pack has files;
//! whoever names several times as many cards gets as many teams, each with the whole model.

use crate::options::Options;
use crate::time;
use card::{At, Done, Fault, Machine, peers};
use doors::Kernels;
use engine::{Teams, Teller};
use model::{Family, Part};
use pack::Pack;
use runner::{Archive, Bare, Errand, PageErrand, PageLayout, Stages};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use talk::{Engine, Facts};
use units::CardNo;
use watch::Watch;

/// Weights from a disk that others use too, and the rounds of the largest model to record.
const START: Duration = Duration::from_secs(900);

/// What a card's thread is given once it is known how much room all cards have.
struct Given<P> {
    part: P,
    pack: Arc<Pack>,
    warm: Sender<()>,
    trial: Option<Receiver<time::Run>>,
    serve: Receiver<(Queue, Teller)>,
}

enum Queue {
    Plain(Receiver<Errand>),
    Stored(Receiver<PageErrand>, PageLayout, Option<Arc<Archive>>),
}

/// The engine, and the threads that end with it.
pub struct Started {
    pub engine: Arc<Teams>,
    pub threads: Vec<JoinHandle<()>>,
}

impl Started {
    /// Returns when no card works any more. Only then may the program leave: with it the driver takes back the memory of one card after the other, and
    /// a card that still wrote into another's would find nothing there.
    pub fn end(self) {
        self.engine.end();
        for thread in self.threads {
            thread.join().expect("the watch ends a program in which a thread panics");
        }
    }
}

fn thread(name: String, work: impl FnOnce() + Send + 'static) -> Result<JoinHandle<()>, String> {
    std::thread::Builder::new().name(name).spawn(work).map_err(|why| why.to_string())
}

pub(crate) enum Schedule<M> {
    Fixed(M),
    Measure { plan: time::Plan, batches: desk::Batching, policy: fn(desk::Batching) -> M },
}

impl<M> Schedule<M> {
    pub fn finish(self, names: &[String], start: Vec<Sender<time::Run>>) -> Result<M, String> {
        match self {
            Self::Fixed(rules) => Ok(rules),
            Self::Measure { plan, batches, policy } => Ok(policy(batches.with_times(plan.measure(names, start)?)?)),
        }
    }
}

/// The rest of a start: everything goes onto the cards, and it returns when the model can be asked.
pub type Load<'a> = Box<dyn FnOnce() -> Result<Started, String> + 'a>;

/// Returns when all cards are open. A fault on any card ends the program, then and later. The cards are named team by team.
pub fn start<'a, F: Family + 'a>(family: F, packs: Vec<Pack>, options: &'a Options) -> Result<Load<'a>, String> {
    launch(family, packs, options, |schedule, part, longest| {
        let measure = schedule.write.last().expect("a write pass").needs_time();
        let plan = if measure {
            let carries = desk::Model::needs_slot(&F::policy(schedule.clone()));
            Some(time::Plan::new(&schedule, longest, carries)?)
        } else { None };
        let batches = if options.wishes.drafts.is_none() { part.verification(schedule) } else { schedule };
        Ok(match plan {
            Some(plan) => Schedule::Measure { plan, batches, policy: F::policy },
            None => Schedule::Fixed(F::policy(batches)),
        })
    })
}

pub fn staged<'a, S: desk::Model + 'a, F: Family<S> + 'a>(family: F, packs: Vec<Pack>, options: &'a Options) -> Result<Load<'a>, String> {
    launch(family, packs, options, |schedule, _, _| Ok(Schedule::Fixed(F::policy(schedule))))
}

fn launch<'a, S: desk::Model + 'a, F: Family<S> + 'a>(
    family: F, packs: Vec<Pack>, options: &'a Options,
    schedule: impl Fn(S, &F::Part, units::Pos) -> Result<Schedule<F::Policy>, String> + 'a,
) -> Result<Load<'a>, String> {
    let began = Instant::now();
    let (cards, all) = (packs.len(), options.cards.len());
    let packs: Vec<_> = packs.into_iter().map(Arc::new).collect();
    let refused = |fault: Fault| fault.to_string();
    let count = u8::try_from(cards).ok().and_then(|cards| cards.try_into().ok()).ok_or("a pack for more cards than can be counted")?;
    let teams = NonZeroUsize::new(all / cards).unwrap_or(NonZeroUsize::MIN);
    let watches = Watch::teams(teams, count, engine::UNDER_WAY.try_into().expect("not zero"), START).map_err(|why| why.to_string())?;
    let machine: &'static Machine = Box::leak(Box::new(Machine::start(watches[0].stop()).map_err(refused)?));
    if all != teams.get() * cards {
        let there = card::seen::there().map_err(|why| format!("this pack is for {cards} cards or a multiple of it, {all} are named; the system does not say which there are: {why}"))?;
        let there: Vec<_> = there.into_iter().map(|(bus, name)| format!("  --card {bus}   {name}")).collect();
        return Err(format!("this pack is for {cards} cards or a multiple of it, {all} are named. There are:\n{}", there.join("\n")));
    }
    let libraries = crate::store::libraries(options)?;
    let kernels: &'static Kernels = Box::leak(Box::new(Kernels::open(&options.kernels).map_err(refused)?));
    if libraries != crate::store::libraries(options)? {
        return Err("kernel libraries changed while opening the store".into());
    }

    // each card's thread: opens its card, says how much room it has, waits for its share, lays it, then serves
    let (tell_room, rooms) = channel();
    let (tell_ready, ready) = channel();
    let mut threads = vec![];
    let mut waiting: Vec<Vec<Sender<Given<F::Part>>>> = vec![];
    for (team, (watch, buses)) in watches.iter().zip(options.cards.chunks(cards)).enumerate() {
        let ports = if cards == 1 { vec![None] } else { peers::ports(cards).map_err(refused)?.into_iter().map(Some).collect() };
        let mut givers = vec![];
        for (k, (bus, port)) in buses.iter().zip(ports).enumerate() {
            let (give, given) = channel();
            givers.push(give);
            let (watch, bus, tell_room, tell_ready, me) = (watch.clone(), bus.clone(), tell_room.clone(), tell_ready.clone(), CardNo(k as u8));
            let ordinal = u8::try_from(team * cards + k).map_err(|_| "too many cards for one process")?;
            let relay = options.relay;
            threads.push(thread(format!("card {ordinal}"), move || {
                let mine = watch.clone();
                let bus = bus.as_str();
                let served: Done = machine.on(bus, ordinal as u32, move |card| {
                    mine.drive(me, || {
                        let bare = Bare::new(card, me, kernels)?.with_relay(relay);
                        // the main thread waits for both of these, or has ended with the program
                        let _ = tell_room.send(bare.room()?);
                        let Ok(Given { part, pack, warm, trial, serve }) = given.recv() else { return Ok(()) };
                        let runner = bare.lay_and(part, &pack, port, ordinal, |runner, meanwhile| {
                            warm.send(()).map_err(|_| Fault::refused("team ended during warm-up"))?;
                            let Some(trial) = trial else { return Ok(()) };
                            let run = loop {
                                match trial.recv_timeout(Duration::from_millis(1)) {
                                    Ok(run) => break run,
                                    Err(RecvTimeoutError::Timeout) => meanwhile()?, // the team's other cards are not so far yet
                                    Err(RecvTimeoutError::Disconnected) => return Err(Fault::refused("team ended before timing")),
                                }
                            };
                            let laps = runner.measure(run.end, |put| run.play(put), meanwhile).at(|| format!("timing rounds on {bus}"))?;
                            run.choose(&laps)?;
                            run.finished()
                        })?;
                        let stages = runner.stages;
                        let Ok((errands, teller)) = serve.recv() else { return Ok(()) };
                        let ready = || -> Done {
                            mine.memory(me, card)?;
                            let _ = tell_ready.send(stages);
                            Ok(())
                        };
                        let tell = |receipt| teller.report(receipt);
                        match errands {
                            Queue::Plain(rx) => {
                                ready()?;
                                runner.serve(&rx, tell)
                            }
                            Queue::Stored(rx, layout, disk) => {
                                let mut runner = runner.with_store(layout)?;
                                if let Some(disk) = disk { runner = runner.with_archive(disk)?; }
                                ready()?;
                                runner.work(&rx, tell, |piece, rank| teller.copied(piece, rank))
                            }
                        }
                    });
                    Ok(())
                });
                if let Err(fault) = served {
                    watch.die(fault);
                }
            })?);
        }
        waiting.push(givers);
    }
    drop((tell_room, tell_ready));
    // a card that meets a fault ends the program: nobody is left waiting here
    let room = rooms.iter().take(all).min().expect("a pack has a card");
    let open = Instant::now();
    Ok(Box::new(move || {
        let laid = watches.iter().zip(waiting).enumerate().map(|(team, (watch, givers))| {
            let mut fit = options.of(room).and_then(|room| family.fit(room, &options.wishes))?;
            fit.parts.iter_mut().try_for_each(|part| part.bind(&options.pack))?;
            if fit.parts.len() != cards {
                return Err(format!("{} parts for {cards} cards", fit.parts.len()));
            }
            let facts = Facts { name: options.name.clone(), longest: fit.settings.longest, words: fit.words };
            let port = fit.batching.batching().and_then(desk::Batching::relay).cloned();
            let capacity = match fit.batching.batching() {
                Some(plan) => u64::from(plan.common) * u64::from(units::PAGE),
                None => u64::from(fit.settings.slots) * u64::from(fit.settings.longest.0),
            };
            let store = crate::store::plan(options, (team, teams), &fit, &packs, &libraries)?;
            let rules = schedule(fit.batching, &fit.parts[0], fit.settings.longest)?;
            let (warm, warmed) = channel();
            let (mut starts, mut service) = (Vec::new(), Vec::new());
            for ((give, part), pack) in givers.into_iter().zip(fit.parts).zip(&packs) {
                let bytes = part.plan().here;
                let trial = matches!(rules, Schedule::Measure { .. }).then(|| {
                    let (send, receive) = channel();
                    starts.push(send);
                    receive
                });
                let (open, serve) = channel();
                service.push(open);
                give.send(Given { part, pack: pack.clone(), warm: warm.clone(), trial, serve })
                    .map_err(|_| format!("a card with {bytes} bytes to take is gone"))?;
            }
            drop(warm);
            let names = &options.cards[team * cards..(team + 1) * cards];
            Ok(move || {
                if warmed.iter().take(cards).count() != cards { return Err("a card did not warm up".to_string()) }
                let rules = rules.finish(names, starts)?;
                let ((running, teller, work), takers) = match store {
                    Some(s) => {
                        let (send, take): (Vec<_>, Vec<_>) = s.layouts.into_iter().map(|layout| {
                            let (tx, rx) = channel();
                            (tx, Queue::Stored(rx, layout, s.archive.clone()))
                        }).unzip();
                        (engine::open_stored(facts, rules, fit.settings, send, watch.clone(), s.plan, s.archive)?, take)
                    }
                    None => {
                        let (send, take): (Vec<_>, Vec<_>) = (0..cards).map(|_| {
                            let (tx, rx) = channel();
                            (tx, Queue::Plain(rx))
                        }).unzip();
                        (engine::open(facts, rules, fit.settings, send, watch.clone()), take)
                    }
                };
                for (send, errands) in service.into_iter().zip(takers) {
                    send.send((errands, teller.clone())).map_err(|_| "a card left before serving".to_string())?;
                }
                Ok(((running, port), work, capacity))
            })
        });
        let stop = |_: &String| watches.iter().for_each(|watch| drop(watch.end()));
        let teams_ready = laid.collect::<Result<Vec<_>, _>>().inspect_err(stop)?;
        // Teams time their own cards in parallel. No desk can start on partial prices.
        let laid = std::thread::scope(|scope| {
            let threads: Vec<_> = teams_ready.into_iter().map(|open| scope.spawn(open)).collect();
            threads.into_iter().map(|t| t.join().expect("the watch ends on panic")).collect::<Result<Vec<_>, _>>()
        }).inspect_err(stop)?;
        let stages: Vec<Stages> = ready.iter().take(all).collect();
        if stages.len() < all {
            return Err("a card did not get ready".into());
        }
        let (mut running, mut words) = (vec![], 0);
        for (team, (engine, work, capacity)) in laid.into_iter().enumerate() {
            running.push(engine);
            words += capacity;
            threads.push(thread(format!("desk {team}"), move || work.run())?);
        }
        // A team is well once its cards have done a first round; a question before that would be refused.
        while watches.iter().any(|watch| matches!(watch.phase(), Ok(watch::Phase::Starting { .. }))) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let engine = Arc::new(Teams::new(running));
        let (longest, teams) = (engine.facts().longest.0, if teams.get() == 1 { String::new() } else { format!("{teams} teams of {cards}, ") });
        let Stages { loaded, recorded, warm } = stages.into_iter().reduce(Stages::both).expect("a pack has a card");
        let [open, loaded, recorded, warm, ready] = [open, loaded, recorded, warm, Instant::now()].map(|at| (at - began).as_secs_f64());
        eprintln!("honeypot: cards open after {open:.1} s, weights there after {loaded:.1}, rounds recorded after {recorded:.1}, each run once after {warm:.1}");
        eprintln!("honeypot: ready after {ready:.1} s; {teams}chats of up to {longest} words, room for {words} words of all chats");
        Ok(Started { engine, threads })
    }))
}
