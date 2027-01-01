// SPDX-License-Identifier: Apache-2.0
//! `honeypot`: one engine runs all models. A model is a pack: a folder with a file for each card, the tokenizer and the chat form.

mod on_paper;
mod options;
mod signals;
mod start;
mod store;
mod time;
mod words;

use desk::Phrases;
use model::Family;
use options::{Command, Options};
use pack::{Head, Pack};
use start::Load;
use std::net::TcpListener;
use std::process::ExitCode;
use std::sync::Arc;
use talk::Engine;

#[test]
fn staged_text_draws() {
    use talk::{Draw, Question, Rows, Word};
    let mut q = Question { prompt: [Word(2581), Word(270), Word(9637)].into(), most: Rows(1), ends: [Word(1)].into(), draw: Draw::Greedy, more: None };
    assert!(deepseek_request(&q).is_ok());
    q.draw = Draw::new(0.7, 0.95, 0, 0.0, 7).unwrap();
    assert!(deepseek_request(&q).unwrap_err().contains("top_p"));
    q.draw = Draw::new(0.7, 1.0, 0, 0.0, 7).unwrap();
    assert!(deepseek_request(&q).is_ok());
    q.prompt = [Word(129264)].into();
    assert!(deepseek_request(&q).unwrap_err().contains("text"));
    let Ok(hold) = talk::pictures::Number::of(talk::pictures::Id([7; 32])) else { panic!("a number for a picture") };
    let Ok(row) = hold.word(0) else { panic!("a row of a picture") };
    q.prompt = [Word(2581), row].into();
    assert!(deepseek_request(&q).is_ok());
    q.more = talk::More::new([0.0, 0.0, 1.0], vec![(Word(270), 1.0)], 129280, None, None).unwrap();
    assert!(deepseek_request(&q).unwrap_err().contains("score edits"));
}

fn main() -> ExitCode {
    if std::env::args_os().nth(1).is_some_and(|arg| arg == "--help") {
        println!("{}", options::HELP);
        return ExitCode::SUCCESS;
    }
    let options = match Options::read(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("honeypot: {why}\n\n{}", options::HELP);
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("honeypot: {why}");
            ExitCode::FAILURE
        }
    }
}

fn run(options: &Options) -> Result<(), String> {
    if options.command != Command::Check && !options.on_paper() {
        // starts the program once more with what the driver must find before its first call
        card::prepare_for(card::Layout::Usual, &options.cards).map_err(|fault| fault.to_string())?;
    }
    if let Some(cards) = options.plan {
        println!("DeepSeek header check only. No rank files, payload validation or checksums.");
        let heads = pack::deepseek::preflight(&options.pack, options.mia.as_deref(), cards).map_err(|e| e.to_string())?;
        return check_stages(&heads.iter().collect::<Vec<_>>(), options);
    }
    let packs = open(options)?;
    dispatch(options, packs)
}

fn dispatch(options: &Options, packs: Vec<Pack>) -> Result<(), String> {
    if options.processor.is_some() && packs[0].head().family != pack::deepseek::FAMILY {
        return Err("--processor needs a DeepSeek pack".into());
    }
    if (options.engram.is_some() || options.engram_dir.is_some()) && packs[0].head().family != pack::deepseek::FAMILY {
        return Err("--engram and --engram-dir require a DeepSeek pack".into());
    }
    // the only place that knows which families there are
    if options.cache.is_some() && packs[0].head().family != muse::FAMILY {
        return Err("--cache applies to Muse full attention".into());
    }
    if options.tower != muse::Tower::Auto && packs[0].head().family != muse::FAMILY {
        return Err("--tower applies to Muse pictures".into());
    }
    match packs[0].head().family.as_str() {
        nano::FAMILY => with::<nano::Nano>(options, packs),
        qwen4::FAMILY => {
            let family = qwen4::Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?.with_pictures(&options.pack)?;
            let pictures = family.sees();
            if pictures { eprintln!("Qwen4 pictures.hpk enabled"); }
            loaded(options, packs, family, pictures)
        }
        pack::deepseek::FAMILY => {
            let heads = packs.iter().map(Pack::head).collect::<Vec<_>>();
            match options.command {
                Command::Check => check_stages(&heads, options),
                Command::Words | Command::Serve if !options.on_paper() => {
                    let family = shared(deepseek::DeepSeek::read(&heads)?, options)?.with_pictures(&options.pack, heads[0])?;
                    family.check_cards(options.cards.len())?;
                    let (family, _) = engram(family, heads[0], options)?;
                    // its pictures lie beside the cards' files, and those know nothing of them
                    let head = Head { pictures: family.sees(), ..packs[0].head().clone() };
                    let start = || {
                        family.prepare_host(&options.pack)?;
                        start::staged(family, packs, options)
                    };
                    if options.command == Command::Serve {
                        return serve(options, head, start);
                    }
                    let started = start()?(Phrases::default())?;
                    let result = words::run(&*started.engine, options.together, deepseek_request);
                    started.end();
                    result
                }
                Command::Time => Err("DeepSeek 1214 supports check, serve and words".into()),
                _ => Err("DeepSeek 1214 needs four, eight or twelve ranks. Paper runs one rank.".into()),
            }
        }
        muse::FAMILY => {
            let mut family = muse::Muse::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?;
            family.tower(options.tower)?;
            family.sizes.cache = options.cache.unwrap_or_default();
            if family.sizes.cache == muse::Cache::Eight {
                eprintln!("honeypot: Muse full attention uses 8-bit Ink cells, windows use FP16");
            }
            let pictures = packs[0].head().pictures;
            loaded(options, packs, family, pictures)
        }
        other => Err(format!("{}: a model of the family {other:?}, which this engine does not know", options.pack.display())),
    }
}

/// The files of a pack, in the order of their cards.
fn open(options: &Options) -> Result<Vec<Pack>, String> {
    let file = |rank: usize| {
        let path = options.pack.join(format!("rank{rank}.hpk"));
        Pack::open(&path).map_err(|why| format!("{}: {why}", path.display()))
    };
    let first = file(0)?;
    let cards = first.head().rank.count();
    let packs = std::iter::once(Ok(first)).chain((1..cards).map(file)).collect::<Result<Vec<_>, _>>()?;
    for (rank, pack) in packs.iter().enumerate() {
        let Head { rank: has, fingerprint, .. } = pack.head();
        if (has.index(), has.count()) != (rank, cards) || *fingerprint != packs[0].head().fingerprint {
            return Err(format!("{}: rank{rank}.hpk belongs to another pack", options.pack.display()));
        }
    }
    Ok(packs)
}

fn with<F: Family>(options: &Options, packs: Vec<Pack>) -> Result<(), String> {
    let family = F::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?;
    let pictures = packs[0].head().pictures;
    loaded(options, packs, family, pictures)
}

fn picture_place(head: &Head, device: u64) -> Result<Option<&'static str>, String> {
    if head.family != muse::FAMILY || !head.pictures {
        return Ok(None);
    }
    let last = head.weight("vision_projection.weight").map_err(|e| e.to_string())?;
    Ok(Some(if (last.offset as u64) < device { "card" } else { "host" }))
}

fn loaded<F: Family>(options: &Options, packs: Vec<Pack>, family: F, pictures: bool) -> Result<(), String> {
    let is_nano = packs[0].head().family == nano::FAMILY;
    if is_nano && options.command == Command::Check {
        let head = packs[0].head();
        let tokenizer = text::Tokenizer::load(options.pack.join(&head.tokenizer)).map_err(|e| e.to_string())?;
        text::form(&head.family, tokenizer).map_err(|e| e.to_string())?;
    }
    match options.command {
        Command::Check => {
            let head = packs[0].head();
            if head.family == qwen4::FAMILY && head.sizes.get("host_tables") != Some(&pack::qwen4::host_tables().into()) {
                return Err("missing or incorrect PLE host table size, rebuild this pack".into());
            }
            let mut fit = family.fit(options.without_a_card(), &options.wishes)?;
            if let Some(tail) = fit.parts.first().and_then(model::Part::replicated_tail) {
                let ranks = fit.parts.len();
                let cards = if options.cards.is_empty() { ranks } else { options.cards.len() };
                if !cards.is_multiple_of(ranks) {
                    return Err(format!("cannot split {cards} cards into teams of {ranks}"));
                }
                let pinned = runner::host_span(model::Part::plan(&fit.parts[0])).map_err(|e| e.to_string())?;
                let total = pinned.checked_mul((cards / ranks) as u64).ok_or("host weight size overflow")?;
                println!("host weights {} bytes shared across ranks, {pinned} bytes pinned per team, {total} bytes pinned in all", tail.bytes);
            } else {
                host_weights(head)?;
            }
            if is_nano {
                // Only a bound plan includes the optional projected vocabulary.
                for part in &mut fit.parts {
                    model::Part::bind(part, &options.pack)?;
                }
            }
            if let Some(tower) = picture_place(head, model::Part::plan(&fit.parts[0]).weights.bytes)? {
                println!("Muse picture tower on {tower}");
            }
            audit(&fit, options)
        },
        Command::Time => time::run(&family, &packs, options),
        Command::Words => {
            let started = begin(family, packs, options)?(Phrases::default())?;
            let told = words::run(&*started.engine, options.together, |_| Ok(()));
            started.end();
            told
        }
        Command::Serve => serve(options, Head { pictures, ..packs[0].head().clone() }, || begin(family, packs, options)),
    }
}

fn deepseek_request(q: &talk::Question) -> Result<(), String> {
    if !deepseek::plain(&q.draw) {
        return Err("DeepSeek samples at a temperature with top_p=1, top_k=0 and min_p=0".into());
    }
    if q.more.as_ref().is_some_and(|more| more.changes_scores()) {
        return Err("DeepSeek does not support score edits, constraints or log probabilities".into());
    }
    // The door alone names pictures. Their word in the vocabulary names none.
    if !q.prompt.iter().all(|&word| deepseek::text(word) || talk::pictures::is_cell(word)) {
        return Err("DeepSeek 1214 takes text tokens, and pictures as image blocks of a chat".into());
    }
    Ok(())
}

/// What makes words of a conversation.
fn form(options: &Options, head: &Head) -> Result<Arc<dyn text::Form>, String> {
    let tokenizer = text::Tokenizer::load(options.pack.join(&head.tokenizer)).map_err(|why| format!("{}: {why}", head.tokenizer))?;
    Ok(match head.family.as_str() {
        qwen4::FAMILY => Arc::new(qwen4::Chat::new(tokenizer)?),
        _ => Arc::new(text::form(&head.family, tokenizer).map_err(|why| why.to_string())?),
    })
}

fn serve<'a>(options: &Options, head: Head, start: impl FnOnce() -> Result<Load<'a>, String>) -> Result<(), String> {
    web::shutdown::install().map_err(|e| e.to_string())?;
    watch::before_the_end(web::shutdown::finish);
    let listener = TcpListener::bind((options.host.as_str(), options.port)).map_err(|why| format!("{}:{}: {why}", options.host, options.port))?;
    // A vocabulary takes half a second. It is read while the cards open, and nothing is loaded for one that cannot be read.
    let (load, form) = std::thread::scope(|scope| {
        let form = scope.spawn(|| form(options, &head));
        (start(), form.join().expect("no form panics"))
    });
    let form = form?;
    let started = load?(Phrases::new(form.phrases()))?;
    let engine: Arc<dyn Engine> = started.engine.clone();
    signals::at_end(move |sender| {
        web::shutdown::begin();
        eprintln!("honeypot: process {sender} says that it is to end, and it does when the cards have done what is under way");
        started.end();
        std::process::exit(0);
    }).map_err(|why| why.to_string())?;
    eprintln!("honeypot: {} answers on http://{}:{}", engine.facts().name, options.host, options.port);
    let mut model = web::Model::new(engine, form);
    if head.family == nano::FAMILY { model = model.with_plain_forms(); }
    if head.family == pack::deepseek::FAMILY { model = model.with_deepseek_messages().with_check(deepseek_request); }
    if head.pictures { model = model.with_pictures(pack::sha256, !options.on_paper()); }
    let door = web::Door::new(vec![model]).map_err(|why| why.to_string())?;
    door.with_key(options.key.clone()).with_serving_tag(options.serving_tag.clone()).serve(listener).map_err(|why| why.to_string())
}

fn begin<'a, F: Family + 'a>(family: F, packs: Vec<Pack>, options: &'a Options) -> Result<Load<'a>, String> {
    if options.on_paper() { Ok(Box::new(|phrases| on_paper::start(family, packs, options, phrases))) } else { start::start(family, packs, options) }
}

/// Everything that can be known without a card: does the pack fit, and is every round it would run in order?
fn check<S: desk::Model, F: Family<S>>(family: &F, options: &Options) -> Result<(), String> {
    audit(&family.fit(options.without_a_card(), &options.wishes)?, options)
}

fn audit<P: model::Part, S: desk::Model>(fit: &model::Fit<P, S>, options: &Options) -> Result<(), String> {
    if let Some(bytes) = options.host_room {
        let ranks = fit.parts.len();
        let cards = if options.cards.is_empty() { ranks } else { options.cards.len() };
        if ranks == 0 || !cards.is_multiple_of(ranks) {
            return Err(format!("cannot split {cards} cards into teams of {ranks}"));
        }
        let teams = cards / ranks;
        let (plan, pools) = fit.store(bytes / teams as u64)?;
        let mut pinned = 0;
        for p in pools {
            pinned += runner::PageLayout::new(plan, p.common, p.window).map_err(|e| e.to_string())?.bytes().next_multiple_of(4096);
        }
        println!("host store {} bytes across {cards} cards, {teams} teams with {} common and {} window pages each",
            pinned * teams, plan.common.pages, plan.window.pages);
    }
    for (card, part) in fit.parts.iter().enumerate() {
        let plan = part.plan();
        let rounds: Vec<_> = part.recorded().into_iter().chain(part.others()).collect();
        for shape in &rounds {
            plan.audit(&part.steps(shape)).map_err(|why| format!("card {card}, {shape:?}: {why}"))?;
        }
        println!("card {card}: {} bytes, {} of them weights; {} rounds in order", plan.here, plan.weights.bytes, rounds.len());
    }
    let (batching, settings) = (&fit.batching, &fit.settings);
    if let Some(plan) = batching.batching() {
        println!("{} tokens per chat, {} slots and {} shared pages", settings.longest.0, settings.slots, plan.common);
    } else {
        println!("{} tokens per chat and {} slots", settings.longest.0, settings.slots);
    }
    Ok(())
}

/// The family with the processor's share as it was asked for, or as such a pack has it by itself.
fn shared(family: deepseek::DeepSeek, options: &Options) -> Result<deepseek::DeepSeek, String> {
    match options.processor {
        None => Ok(family),
        Some(on) => family.with_processor(on),
    }
}

fn engram(family: deepseek::DeepSeek, head: &Head, options: &Options) -> Result<(deepseek::DeepSeek, bool), String> {
    let choice = options.engram.unwrap_or_default();
    let folder = options.engram_dir.clone().unwrap_or_else(|| options.pack.join("engram"));
    let tables = head.sizes.get("host_tables").ok_or("missing DeepSeek host tables")?
        .at("host_tables").object().map_err(|e| e.to_string())?;
    let experts = tables.get("routed").map(|v| v.at("routed").whole::<u64>()).transpose().map_err(|e| e.to_string())?.unwrap_or(0);
    let files = (options.plan.is_none() || options.engram_dir.is_some()).then_some(folder.as_path());
    let launch = options.command != Command::Check;
    let teams = if options.cards.is_empty() { 1 } else { (options.cards.len() / family.cards()).max(1) };
    let chats = options.wishes.chats.unwrap_or(3);
    let cards = family.cards() * teams;
    let recorded = family.recorded_rounds(chats);
    let stages = family.host_bytes().next_multiple_of(4096) * teams as u64;
    let budget = choice.budget(files, experts * teams as u64, stages, cards, recorded, launch)?;
    if launch {
        if !budget.fits {
            return Err(budget.plan);
        }
        eprintln!("{} Tables in {}.", budget.plan, folder.display());
    } else {
        println!("{}", budget.plan);
        if budget.fits && budget.mode == deepseek::Engram::Drive {
            deepseek::probe_drive(files)?;
        }
    }
    Ok((family.with_engram(budget.mode, folder)?, budget.fits))
}

fn check_stages(heads: &[&Head], options: &Options) -> Result<(), String> {
    let family = shared(deepseek::DeepSeek::read(heads)?, options)?;
    if !options.cards.is_empty() {
        family.check_cards(options.cards.len())?;
    }
    // A pack that is to be written may get its pictures later, so the plan has room for them.
    let family = if options.plan.is_some() { family.planning_pictures() } else { family.with_pictures(&options.pack, heads[0])? };
    let (family, fits) = engram(family, heads[0], options)?;
    host_weights(heads[0])?;
    let active = family.host_bytes();
    println!("host stage buffers {active} bytes, {} pinned", active.next_multiple_of(4096));
    check(&family, options)?;
    if !fits {
        return Err("selected Engram mode does not fit on this host".into());
    }
    Ok(())
}

fn host_weights(head: &Head) -> Result<u64, String> {
    let mut sum = 0u64;
    if let Some(tables) = head.sizes.get("host_tables") {
        for (name, size) in tables.at("host_tables").object().map_err(|e| e.to_string())?.iter() {
            let n = size.at(name).whole::<u64>().map_err(|e| e.to_string())?;
            if name.is_empty() || n == 0 { return Err("invalid host table".into()); }
            sum = sum.checked_add(n).ok_or("host table size overflow")?;
            println!("host table {name} {n} bytes");
        }
    }
    println!("host weights {sum} bytes shared across ranks (logical size)");
    Ok(sum)
}

#[test]
fn staged_capacity() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../deepseek/tests/1214.json");
    let config = json::parse(&std::fs::read(path).unwrap()).unwrap();
    let sizes = config.at("config").object().unwrap();
    for cards in [8, 12] {
        let choices = if cards == 8 {pack::deepseek::Choices::mia()} else {pack::deepseek::Choices::published()};
        let image = pack::deepseek::Image::with_choices(&deepseek::Sizes::read(sizes).unwrap(), pack::Rank::new(0, cards).unwrap(), &choices).unwrap();
        let digest = include_str!("../../deepseek/tests/index.sha256").trim();
        let head = image.reserved_head(sizes.clone(), digest).unwrap();
        assert_eq!(host_weights(&head).unwrap(), (384006168 + 384016682) * 264 + 129280 * 4);
        let family = deepseek::DeepSeek::with_choices(sizes, cards, &choices).unwrap();
        let args = |room: u64| {
            let argv = ["check", path, "--chats", "3", "--longest", "1048576", "--room"];
            Options::read(argv.map(String::from).into_iter().chain([room.to_string()])).unwrap()
        };
        assert!(check(&family, &args(26000000000)).is_err());
        check(&family, &args(31998 << 20)).unwrap();
    }
}

#[test]
fn deepseek_sh_resolves_relative_engram_dir_from_caller_cwd() {
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::process::Command;

    let root = std::env::temp_dir().join(format!("honeypot-drive4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let repo = root.join("repo");
    let caller = root.join("caller dir");
    let tables = caller.join("my tables");
    for d in [repo.join("scripts"), repo.join("out/build/release"), repo.join("out/packs/deepseek-12"), tables.clone()] {
        std::fs::create_dir_all(&d).unwrap();
    }
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
    for name in ["deepseek.sh", "common.sh"] {
        std::fs::copy(src.join(name), repo.join("scripts").join(name)).unwrap();
    }
    std::fs::write(repo.join("out/packs/deepseek-12/rank0.hpk"), "pack").unwrap();
    let fake = repo.join("out/build/release/honeypot");
    std::fs::write(
        &fake,
        "#!/usr/bin/env bash\nset -e\nwhile (($#)); do\n  if [[ $1 == --engram-dir ]]; then\n    printf 'DIR=%s\\n' \"$2\"\n    [[ -d $2 ]] && echo 'EXISTS=1' || echo 'EXISTS=0'\n    exit 0\n  fi\n  shift\ndone\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();

    let out = Command::new(repo.join("scripts/deepseek.sh"))
        .args(["--settings", "12"])
        .current_dir(&caller)
        .env_remove("HONEYPOT_HOME")
        .env("ENGRAM", "drive")
        .env("ENGRAM_DIR", "my tables")
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{text}");
    assert!(text.contains("EXISTS=1"), "relative ENGRAM_DIR did not resolve against caller cwd: {text}");

    // Also resolve a non-existent relative ENGRAM_DIR (with spaces) to its full path from caller cwd.
    let missing = Command::new(repo.join("scripts/deepseek.sh"))
        .args(["--settings", "12"])
        .current_dir(&caller)
        .env_remove("HONEYPOT_HOME")
        .env("ENGRAM", "drive")
        .env("ENGRAM_DIR", "missing tables/sub")
        .output()
        .unwrap();
    let mtext = format!("{}{}", String::from_utf8_lossy(&missing.stdout), String::from_utf8_lossy(&missing.stderr));
    let expected = caller.join("missing tables/sub");
    let _ = std::fs::remove_dir_all(&root);
    assert!(missing.status.success(), "{mtext}");
    assert!(mtext.contains(&format!("DIR={}", expected.display())) && mtext.contains("EXISTS=0"), "{mtext}");
}

#[test]
fn deepseek_sh_does_not_save_drive_when_drive_probe_fails() {
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::process::Command;

    let root = std::env::temp_dir().join(format!("honeypot-drive7-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let repo = root.join("repo");
    for d in [repo.join("scripts"), repo.join("out/build/release"), repo.join("out/packs/deepseek-12")] {
        std::fs::create_dir_all(&d).unwrap();
    }
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
    for name in ["deepseek.sh", "common.sh"] {
        std::fs::copy(src.join(name), repo.join("scripts").join(name)).unwrap();
    }
    std::fs::write(repo.join("out/packs/deepseek-12/rank0.hpk"), "pack").unwrap();
    let fake = repo.join("out/build/release/honeypot");
    // auto picks memory and exits 0 without probing io_uring; explicit drive fails io_uring probe.
    std::fs::write(
        &fake,
        "#!/usr/bin/env bash\nset -e\nmode=\nwhile (($#)); do\n  [[ $1 == --engram ]] && mode=$2\n  shift\ndone\nif [[ $mode == drive ]]; then\n  echo 'honeypot: io_uring_setup refused (EPERM; Docker default seccomp)' >&2\n  exit 1\nfi\nprintf 'Engram auto chose memory.\\nEngram bytes 213689598976 17040496400 520000000000 203073081344 unlimited\\n'\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();

    let script = repo.join("scripts/deepseek.sh");
    let py = "import os, pty, subprocess, sys\n\
        m, s = pty.openpty()\n\
        env = {k: v for k, v in os.environ.items() if k not in ('HONEYPOT_HOME', 'ENGRAM', 'ENGRAM_DIR', 'PICTURES', 'OPTIONS')}\n\
        env['BASH_FUNC_ulimit%%'] = '() { :; }'\n\
        p = subprocess.Popen([sys.argv[1], '--settings', '12'], env=env, stdin=s, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n\
        os.close(s)\n\
        os.write(m, b'n\\n')\n\
        out, _ = p.communicate(timeout=10)\n\
        os.close(m)\n\
        print(out, end='')\n\
        sys.exit(p.returncode)\n";
    let out = Command::new("python3").args(["-c", py, script.to_str().unwrap()]).output().unwrap();
    let saved = repo.join("out/packs/deepseek-12.engram").exists();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(!out.status.success(), "expected failing drive check: {text}");
    assert!(!saved, "deepseek.sh saved broken 'drive' setting before drive check succeeded: {text}");

    // Also verify the serve path prints stdout from a failing second check (never swallows it to /dev/null) and saves nothing.
    for d in [repo.join("bin"), repo.join("out/packs/deepseek-4"), repo.join("out/build/release/kernels"), repo.join("crates"), repo.join("kernels")] {
        std::fs::create_dir_all(&d).unwrap();
    }
    std::fs::write(repo.join("Cargo.toml"), "1").unwrap();
    std::fs::write(repo.join("Cargo.lock"), "1").unwrap();
    std::fs::write(repo.join("rust-toolchain.toml"), "1").unwrap();
    for stub in [repo.join("build.sh"), repo.join("kernels/build.sh")] {
        std::fs::write(&stub, "#!/usr/bin/env bash\n").unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    std::fs::write(repo.join("out/packs/deepseek-4/rank0.hpk"), "pack").unwrap();
    std::fs::write(repo.join("out/build/release/pack"), "#!/usr/bin/env bash\n").unwrap();
    std::fs::write(repo.join("out/build/release/kernels/libhoneypot_round.so"), "so").unwrap();
    let smi = repo.join("bin/nvidia-smi");
    std::fs::write(&smi, "#!/usr/bin/env bash\necho \"00000000:1$2:00.0, Tesla V100-SXM2-32GB, 32768, 4\"\n").unwrap();
    std::fs::set_permissions(&smi, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(
        &fake,
        "#!/usr/bin/env bash\nset -e\nmode=\nwhile (($#)); do\n  [[ $1 == --engram ]] && mode=$2\n  shift\ndone\nif [[ $mode == drive ]]; then\n  echo 'Engram drive does not fit: card plan failed.'\n  exit 1\nfi\nprintf 'Engram auto chose memory.\\nEngram bytes 213689598976 17040496400 520000000000 203073081344 unlimited\\n'\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let py_serve = "import os, pty, subprocess, sys\n\
        m, s = pty.openpty()\n\
        env = {k: v for k, v in os.environ.items() if k not in ('HONEYPOT_HOME', 'ENGRAM', 'ENGRAM_DIR', 'PICTURES', 'OPTIONS')}\n\
        env['PATH'] = sys.argv[2] + ':' + env['PATH']\n\
        env['BASH_FUNC_ulimit%%'] = '() { :; }'\n\
        p = subprocess.Popen([sys.argv[1], '0', '1', '2', '3'], env=env, stdin=s, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n\
        os.close(s)\n\
        os.write(m, b'n\\n')\n\
        out, _ = p.communicate(timeout=10)\n\
        os.close(m)\n\
        print(out, end='')\n\
        sys.exit(p.returncode)\n";
    let sout = Command::new("python3")
        .args(["-c", py_serve, script.to_str().unwrap(), repo.join("bin").to_str().unwrap()])
        .output()
        .unwrap();
    let saved4 = repo.join("out/packs/deepseek-4.engram").exists();
    let stext = format!("{}{}", String::from_utf8_lossy(&sout.stdout), String::from_utf8_lossy(&sout.stderr));
    let _ = std::fs::remove_dir_all(&root);
    assert!(!sout.status.success(), "expected failing drive check on serve: {stext}");
    assert!(!saved4, "deepseek.sh saved 'drive' on serve when second check failed: {stext}");
    assert!(stext.contains("card plan failed"), "serve swallowed failing second check output: {stext}");
}
