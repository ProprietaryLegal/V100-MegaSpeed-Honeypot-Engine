// SPDX-License-Identifier: Apache-2.0
// Attached by build.py to the same private worker that checks the three-layer cut.
// Its query and key scratch fits six rows. One allocation serves both stages.
use std::sync::Arc;
struct Cut {
    facts: talk::Facts,
    work: mpsc::Sender<(Vec<Word>, mpsc::Sender<talk::News>)>,
}
impl talk::Engine for Cut {
    fn facts(&self) -> &talk::Facts {
        &self.facts
    }
    fn health(&self) -> talk::Health {
        talk::Health::Well
    }
    fn ask(&self, q: Question) -> std::result::Result<talk::Answer, talk::Refusal> {
        assert_eq!(q.most, Rows(1));
        assert!(
            q.prompt.len() <= 6
                && !q.prompt.is_empty()
                && q.draw == Draw::Greedy
                && q.more.is_none()
        );
        let (send, news) = mpsc::channel();
        self.work.send((q.prompt.to_vec(), send)).unwrap();
        Ok(talk::Answer {
            news,
            listening: talk::Listening::new(|| {}),
        })
    }
}
fn main() -> Result<()> {
    card::prepare(card::Layout::Usual)?;
    let args: Vec<_> = env::args().collect();
    let root = Path::new(&args[1]);
    let libs = Kernels::open(Path::new(&args[2]))?;
    let lexicon = Lexicon::from_source(
        &fs::read(root.join("token-map.bin"))?,
        Checkpoint::open(root)?,
    )?;
    let tok = text::Tokenizer::load(root.join("tokenizer.json")).unwrap();
    let form = text::form("deepseek_v41", tok).unwrap();
    let (work, rx) = mpsc::channel();
    let cut = Cut {
        facts: talk::Facts {
            name: "deepseek-v4.1-flash".into(),
            longest: Pos(524288),
            words: 129280,
        },
        work,
    };
    let model = web::Model::new(Arc::new(cut), Arc::new(form))
        .with_deepseek_messages()
        .greedy_only()
        .with_check(|q| {
            if q.most != Rows(1)
                || q.prompt.is_empty()
                || q.prompt.len() > 6
                || q.prompt.iter().any(|w| w.0 >= 129280 || w.0 == 129264)
            {
                return Err("the cut takes 1 to 6 text tokens and generates one".into());
            }
            Ok(())
        });
    let door = web::Door::new(vec![model])?
        .with_serving_tag(Some(web::ServingTag::new("cut-1214").unwrap()));
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let [(bus, name)] = machine.cards()?.try_into().expect("one visible test card");
    assert!(name.contains("3090"));
    let listener = std::net::TcpListener::bind("127.0.0.1:19874")?;
    println!("ready");
    let server = std::thread::spawn(move || -> Result<()> {
        for _ in 0..2 {
            door.serve_connection(listener.accept()?.0)?;
        }
        Ok(())
    });
    machine.on(&bus, 0, |card| {
        run(card, &libs, root, lexicon, rx).map_err(|e| card::Fault::refused(e.to_string()))
    })?;
    server.join().unwrap()
}
fn run(
    card: &Card<'_>,
    libs: &Kernels,
    root: &Path,
    lexicon: Lexicon,
    rx: mpsc::Receiver<(Vec<Word>, mpsc::Sender<talk::News>)>,
) -> Result<()> {
    let stage = 0;
    // Allocate stage zero.
    let planes = env::var_os("DEEPSEEK_CUT_PLANES").unwrap();
    for (words, send) in rx {
        let mut input = vec![0; words.len() * 24 * 264];
        lexicon.gather(Table::BeforeOne, [Word(2); 3], &words, &mut input)?;
        gpu.load(table, 0, "embed", &[])?;
        input = gpu.run(0, &words, &input, table)?;
        gpu.plane(Path::new(&planes), "head", table)?;
        input = gpu.run(1, &words, &input, table)?;
        let result: Vec<_> = model::numbers(&input).collect();
        assert_eq!(result[2], 1);
        let word = Word(result[3].try_into().unwrap());
        send.send(talk::News::Read { known: Rows(0) }).unwrap();
        send.send(talk::News::Words(vec![word])).unwrap();
        send.send(talk::News::End(if word == Word(1) {
            talk::End::Word(word)
        } else {
            talk::End::Length
        }))
        .unwrap();
    }
    Ok(())
}
