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
    let load = load?;
    let form = form?;
    let phrases = Phrases::new(form.phrases());
    // Build grammar tries in the shadow of weight loading for families that support constrained output.
    let prebuild = head.family != pack::deepseek::FAMILY;
    let (started, words) = std::thread::scope(|scope| {
        let words = prebuild.then(|| scope.spawn(|| web::Words::build(&*form)));
        let started = load(phrases);
        let words = words.and_then(|h| h.join().expect("grammar words does not panic"));
        (started, words)
    });
    let started = started?;
    let engine: Arc<dyn Engine> = started.engine.clone();
    signals::at_end(move |sender| {
        use std::io::Write;
        let began = std::time::Instant::now();
        web::shutdown::begin();
        eprintln!("honeypot: process {sender} says that it is to end, and it does when the cards have done what is under way");
        let (desk, cards) = started.end_timed();
        let t_streams = std::time::Instant::now();
        web::shutdown::finish();
        let streams = t_streams.elapsed();
        eprintln!(
            "honeypot: stopped in {:.1} ms (desk {:.1} ms, cards+archive {:.1} ms, streams {:.1} ms); leaving without driver teardown",
            began.elapsed().as_secs_f64() * 1e3,
            desk.as_secs_f64() * 1e3,
            cards.as_secs_f64() * 1e3,
            streams.as_secs_f64() * 1e3,
        );
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        watch::end_clean();
    }).map_err(|why| why.to_string())?;
    eprintln!("honeypot: {} answers on http://{}:{}", engine.facts().name, options.host, options.port);
    let mut model = web::Model::new(engine, form);
    if let Some(words) = words { model = model.with_words(words); }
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
    let room = options.without_a_card();
    let fit = family.fit(room, &options.wishes)?;
    model::check_room(&fit.parts, room)?;
    audit(&fit, options)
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
    let cards = fit.parts.len();
    for (card, part) in fit.parts.iter().enumerate() {
        let plan = part.plan();
        let block = model::block_bytes(part, card, cards)?;
        let rounds: Vec<_> = part.recorded().into_iter().chain(part.others()).collect();
        for shape in &rounds {
            part.audit(shape).map_err(|why| format!("card {card}, {shape:?}: {why}"))?;
        }
        println!("card {card}: {block} bytes ({} plan, {} of them weights); {} rounds in order", plan.here, plan.weights.bytes, rounds.len());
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
fn resident_exl3_eight_card_check() {
    use std::collections::BTreeMap;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../deepseek/tests/1214.json");
    let config = json::parse(&std::fs::read(path).unwrap()).unwrap();
    let sizes = config.at("config").object().unwrap();
    let parsed = deepseek::Sizes::read(sizes).unwrap();
    let digest = include_str!("../../deepseek/tests/index.sha256").trim();
    // Exact 40-layer V-8 counts (7,449 native words.rs + 7,911 EXL3 exl3-8r-v3).
    const V8: [(usize, usize, [usize; 4]); 40] = [
        (79, 305, [191139840, 191139840, 192430080, 192430080]),
        (140, 244, [177192960, 177192960, 177070080, 177070080]),
        (131, 253, [181555200, 181555200, 181002240, 181002240]),
        (130, 254, [173035520, 173035520, 172933120, 172933120]),
        (147, 237, [168284160, 168284160, 170680320, 170680320]),
        (162, 222, [163450880, 163450880, 161873920, 161873920]),
        (146, 238, [169820160, 169820160, 170434560, 170434560]),
        (181, 203, [147066880, 147066880, 146186240, 146186240]),
        (177, 207, [151408640, 151408640, 151060480, 151060480]),
        (199, 185, [135659520, 135659520, 135290880, 135290880]),
        (225, 159, [115998720, 115998720, 115138560, 115138560]),
        (232, 152, [110223360, 110223360, 110776320, 110776320]),
        (254, 130, [99676160, 99676160, 96993280, 96993280]),
        (246, 138, [99328000, 99328000, 99368960, 99368960]),
        (262, 122, [87511040, 87511040, 84275200, 84275200]),
        (228, 156, [108236800, 108236800, 107970560, 107970560]),
        (264, 120, [81920000, 81920000, 82677760, 82677760]),
        (275, 109, [73277440, 73277440, 72151040, 72151040]),
        (251, 133, [90316800, 90316800, 89763840, 89763840]),
        (223, 161, [108441600, 108441600, 107950080, 107950080]),
        (131, 253, [175718400, 175718400, 174489600, 174489600]),
        (150, 234, [159027200, 159027200, 159109120, 159109120]),
        (152, 232, [152678400, 152678400, 152555520, 152555520]),
        (172, 212, [133222400, 133222400, 134778880, 134778880]),
        (175, 209, [134123520, 134123520, 133693440, 133693440]),
        (144, 240, [148275200, 148275200, 147189760, 147189760]),
        (188, 196, [120975360, 120975360, 122511360, 122511360]),
        (184, 200, [123453440, 123453440, 122060800, 122060800]),
        (206, 178, [110735360, 110735360, 110632960, 110632960]),
        (206, 178, [106004480, 106004480, 105041920, 105041920]),
        (189, 195, [114974720, 114974720, 116162560, 116162560]),
        (206, 178, [102891520, 102891520, 101888000, 101888000]),
        (204, 180, [105246720, 105246720, 103956480, 103956480]),
        (221, 163, [92241920, 92241920, 94658560, 94658560]),
        (230, 154, [86609920, 86609920, 88309760, 88309760]),
        (198, 186, [103464960, 103464960, 102973440, 102973440]),
        (205, 179, [101335040, 101335040, 100679680, 100679680]),
        (127, 257, [182456320, 182456320, 184340480, 184340480]),
        (120, 264, [178626560, 178626560, 176558080, 176558080]),
        (89, 295, [200867840, 200867840, 199106560, 199106560]),
    ];
    let heads: Vec<_> = (0..8)
        .map(|r| {
            let rank = pack::Rank::new(r, 8).unwrap();
            let lane = r % 4;
            let specs: BTreeMap<_, _> = pack::deepseek::Stage::of(rank)
                .unwrap()
                .layers()
                .map(|i| (i, pack::deepseek::LayerExl3 { native: V8[i].0, held: V8[i].1, tr_words: V8[i].2[lane] }))
                .collect();
            let image = pack::deepseek::Image::with_exl3(&parsed, rank, specs).unwrap();
            image.reserved_head(sizes.clone(), digest).unwrap()
        })
        .collect();
    // No host routed expert table — only Engram tables + token map.
    assert_eq!(host_weights(&heads[0]).unwrap(), (384006168 + 384016682) * 264 + 129280 * 4);
    let head_refs: Vec<_> = heads.iter().collect();
    let family = deepseek::DeepSeek::read(&head_refs).unwrap();
    family.check_cards(8).unwrap();
    let args = |room: u64| {
        let argv = ["check", path, "--chats", "4", "--longest", "524288", "--room"];
        Options::read(argv.map(String::from).into_iter().chain([room.to_string()])).unwrap()
    };
    assert!(check(&family, &args(30_000 << 20)).is_err());
    // Stranger's eight 32 GB V100 cards (32,290 MiB usable), four chats of 524,288 tokens.
    let opts = args(32_290 << 20);
    let fit = family.fit(opts.without_a_card(), &opts.wishes).unwrap();
    assert!(!desk::Model::guesses_on(&fit.batching), "two boards gain nothing from a round begun early");
    audit(&fit, &opts).unwrap();
}

/// Serializes executable-file creation and child-process spawning across `honeypot` unit tests
/// so a sibling thread's `fork()` can never inherit an open write descriptor (`ETXTBSY`).
#[cfg(test)]
pub(crate) static EXEC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
fn write_exec(path: &std::path::Path, content: &str) {
    use std::os::unix::fs::PermissionsExt;
    let _guard = EXEC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::fs::write(path, content).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(test)]
fn copy_exec(from: &std::path::Path, to: &std::path::Path) {
    let _guard = EXEC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::fs::copy(from, to).unwrap();
}

#[cfg(test)]
fn run_exec(cmd: &mut std::process::Command) -> std::process::Output {
    let child = {
        let _guard = EXEC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap()
    };
    child.wait_with_output().unwrap()
}

#[test]
fn deepseek_sh_resolves_relative_engram_dir_from_caller_cwd() {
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
        copy_exec(&src.join(name), &repo.join("scripts").join(name));
    }
    std::fs::write(repo.join("out/packs/deepseek-12/rank0.hpk"), "pack").unwrap();
    let fake = repo.join("out/build/release/honeypot");
    write_exec(
        &fake,
        "#!/usr/bin/env bash\nset -e\nwhile (($#)); do\n  if [[ $1 == --engram-dir ]]; then\n    printf 'DIR=%s\\n' \"$2\"\n    [[ -d $2 ]] && echo 'EXISTS=1' || echo 'EXISTS=0'\n    exit 0\n  fi\n  shift\ndone\nexit 1\n",
    );

    let out = run_exec(
        Command::new(repo.join("scripts/deepseek.sh"))
            .args(["--settings", "12"])
            .current_dir(&caller)
            .env_remove("HONEYPOT_HOME")
            .env("ENGRAM", "drive")
            .env("ENGRAM_DIR", "my tables"),
    );
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{text}");
    assert!(text.contains("EXISTS=1"), "relative ENGRAM_DIR did not resolve against caller cwd: {text}");

    // Also resolve a non-existent relative ENGRAM_DIR (with spaces) to its full path from caller cwd.
    let missing = run_exec(
        Command::new(repo.join("scripts/deepseek.sh"))
            .args(["--settings", "12"])
            .current_dir(&caller)
            .env_remove("HONEYPOT_HOME")
            .env("ENGRAM", "drive")
            .env("ENGRAM_DIR", "missing tables/sub"),
    );
    let mtext = format!("{}{}", String::from_utf8_lossy(&missing.stdout), String::from_utf8_lossy(&missing.stderr));
    let expected = caller.join("missing tables/sub");
    let _ = std::fs::remove_dir_all(&root);
    assert!(missing.status.success(), "{mtext}");
    assert!(mtext.contains(&format!("DIR={}", expected.display())) && mtext.contains("EXISTS=0"), "{mtext}");
}

#[test]
fn deepseek_sh_does_not_save_drive_when_drive_probe_fails() {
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
        copy_exec(&src.join(name), &repo.join("scripts").join(name));
    }
    std::fs::write(repo.join("out/packs/deepseek-12/rank0.hpk"), "pack").unwrap();
    let fake = repo.join("out/build/release/honeypot");
    // auto picks memory and exits 0 without probing io_uring; explicit drive fails io_uring probe.
    write_exec(
        &fake,
        "#!/usr/bin/env bash\nset -e\nmode=\nwhile (($#)); do\n  [[ $1 == --engram ]] && mode=$2\n  shift\ndone\nif [[ $mode == drive ]]; then\n  echo 'honeypot: io_uring_setup refused (EPERM; Docker default seccomp)' >&2\n  exit 1\nfi\nprintf 'Engram auto chose memory.\\nEngram bytes 213689598976 17040496400 520000000000 203073081344 unlimited\\n'\n",
    );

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
    let out = run_exec(Command::new("python3").args(["-c", py, script.to_str().unwrap()]));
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
        write_exec(&stub, "#!/usr/bin/env bash\n");
    }
    std::fs::write(repo.join("out/packs/deepseek-4/rank0.hpk"), "pack").unwrap();
    write_exec(&repo.join("out/build/release/pack"), "#!/usr/bin/env bash\n");
    std::fs::write(repo.join("out/build/release/kernels/libhoneypot_round.so"), "so").unwrap();
    let smi = repo.join("bin/nvidia-smi");
    write_exec(&smi, "#!/usr/bin/env bash\necho \"00000000:1$2:00.0, Tesla V100-SXM2-32GB, 32768, 4\"\n");
    write_exec(
        &fake,
        "#!/usr/bin/env bash\nset -e\nmode=\nwhile (($#)); do\n  [[ $1 == --engram ]] && mode=$2\n  shift\ndone\nif [[ $mode == drive ]]; then\n  echo 'Engram drive does not fit: card plan failed.'\n  exit 1\nfi\nprintf 'Engram auto chose memory.\\nEngram bytes 213689598976 17040496400 520000000000 203073081344 unlimited\\n'\n",
    );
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
    let sout = run_exec(
        Command::new("python3").args(["-c", py_serve, script.to_str().unwrap(), repo.join("bin").to_str().unwrap()]),
    );
    let saved4 = repo.join("out/packs/deepseek-4.engram").exists();
    let stext = format!("{}{}", String::from_utf8_lossy(&sout.stdout), String::from_utf8_lossy(&sout.stderr));
    let _ = std::fs::remove_dir_all(&root);
    assert!(!sout.status.success(), "expected failing drive check on serve: {stext}");
    assert!(!saved4, "deepseek.sh saved 'drive' on serve when second check failed: {stext}");
    assert!(stext.contains("card plan failed"), "serve swallowed failing second check output: {stext}");
}

/// `DeepSeek::place` reserves the measured 51 MiB/slot + 64 MiB for 4-card CUDA graphs and packs expert
/// places into the rest of V100 memory; `check` must accept the 4-card 8-chat plan `fit` builds.
#[test]
fn copies_3_check_refuses_four_card_eight_chats_that_fit_builds() {
    let text = include_bytes!("../../deepseek/tests/1214.json");
    let config = json::parse(text).unwrap().at("config").object().unwrap().clone();
    let sizes = deepseek::Sizes::read(&config).unwrap();
    let digest = include_str!("../../deepseek/tests/index.sha256").trim();
    let heads: Vec<_> = (0..4)
        .map(|index| {
            deepseek::Image::with_planes(&sizes, pack::Rank::new(index, 4).unwrap())
                .unwrap()
                .reserved_head(config.clone(), digest)
                .unwrap()
        })
        .collect();
    let family = deepseek::DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
    let opts = Options::read(["check", "/tmp/fake-4c-pack", "--chats", "8", "--longest", "32768"].map(String::from).into_iter()).unwrap();
    let room = opts.without_a_card();
    let fit = family.fit(room, &opts.wishes).unwrap();
    model::check_room(&fit.parts, room).unwrap();
    check(&family, &opts).unwrap();
}

/// Unified recorded-graph reserve (`model::GRAPH_FIXED` 128 MiB above `V100` / 408 MiB against
/// 32,494 MiB + `model::GRAPH_PER_ROUND` 3.2 MiB/round, `answers/graph-mem2.txt`) is enforced in
/// both `fit` and `check`.
#[test]
fn copies_4_check_underestimates_fixed_driver_slab_and_disagrees_with_fit() {
    let text = include_bytes!("../../deepseek/tests/1214.json");
    let config = json::parse(text).unwrap().at("config").object().unwrap().clone();

    // With packed 12-card scales, 12c 14/29/40 6 x 1M fits on V100 with ~667 MiB to spare,
    // but a room only +6 MiB above `block_bytes` (omitting the ~467 MiB recorded-graph reserve)
    // must be rejected by both `fit` and `check`, as must 8 x 1M on a default V100.
    let f29 = deepseek::DeepSeek::with_planes_cut(&config, 29).unwrap();
    let opts6 = Options::read(["check", "/tmp/fake-12c29", "--chats", "6", "--longest", "1048576"].map(String::from).into_iter()).unwrap();
    let room = opts6.without_a_card();
    let fit6 = f29.fit(room, &opts6.wishes).unwrap();
    let max_block = fit6
        .parts
        .iter()
        .enumerate()
        .map(|(r, p)| model::block_bytes(p, r, 12).unwrap())
        .max()
        .unwrap();
    let tight_room = max_block + (6 << 20);
    assert!(f29.fit(tight_room, &opts6.wishes).is_err(), "fit accepted 12c 14/29/40 6 x 1M with only +6 MiB above block_bytes");
    let opts8 = Options::read(["check", "/tmp/fake-12c29", "--chats", "8", "--longest", "1048576"].map(String::from).into_iter()).unwrap();
    assert!(
        check(&f29, &opts8).is_err(),
        "check accepted 12c 14/29/40 8 x 1M on a default 32,210.5 MiB V100"
    );
}
