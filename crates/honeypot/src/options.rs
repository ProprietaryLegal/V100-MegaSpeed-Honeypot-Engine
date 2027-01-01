// SPDX-License-Identifier: Apache-2.0
//! What was asked for on the command line.

use model::Wishes;
use std::path::PathBuf;
use std::str::FromStr;
use units::{Pos, Rows};

pub const HELP: &str = "\
honeypot serve PACK --card BUS ...    answers over HTTP, in the forms of OpenAI and of Anthropic
honeypot check PACK                   looks at a pack without a card: does it fit, are its rounds in order?
honeypot check SOURCE --plan N [--mia DIR]  check a proposed DeepSeek layout against checkpoint headers before writing
honeypot words PACK --card BUS ...    questions in words of the model from standard input, answers to standard output (one JSON object a line)
honeypot time PACK --card BUS [...]   how long a round takes, and each kind of step in it: as many cards as the pack has files

  --card BUS       where a card sits, as nvidia-smi names it (0000:1A:00.0); once for each card of the pack, in the order of its files.
                   Two or more times as many cards are two or more teams, each with the whole model: name one team after the other.
                   A question goes to the team that knows its chat, a new one to the team with the least to do
                   DeepSeek with experts in host memory takes a single team of four or eight cards.
                   \"paper\" instead: this computer's processor does what the card would do, right and very slowly
  --kernels DIR    the kernel libraries (kernels/ beside the program)
  --engram MODE    DeepSeek serve, words and check: memory (default, locked), drive (direct reads), auto (fit to host)
  --engram-dir DIR  folder containing the two Engram shards (PACK/engram)
  --name NAME      the model's name for the clients (the pack's folder)
  --host H         where to listen (127.0.0.1)
  --port N         (8000)
  --serving-tag TAG  serve only: identify this build in the x-ds-kit response header
  --api-key KEY    serve only: clients must name it. Better in the environment as HONEYPOT_API_KEY, for ps shows arguments; the option counts first
  --processor MODE  DeepSeek with experts in host memory: on (by itself where such a pack and this processor can) or off.
                   On, the processor computes missing experts that few words of a prompt ask for. Which ones depends on what
                   lies on the cards, and its sums differ from theirs in the last digits. Off, the cards compute them all
  --longest N      the most words of a chat (as many as fit)
  --chats N        so many chats of a team have an answer under way at the same time
  --windows N      so many chats of a team can be there with their windows
  --tower PLACE    Muse pictures: auto (default), card or host
  --cache BITS     Muse full attention: 16 (default) or 8. Windows always use 16
  --pass N         so many words of prompts are read at once
  --drafts N       at most N drafts per chat (0 turns drafting off, paper takes only 0)
  --chain          use a chain even for one chat
  --together       words only: all questions at once
  --stream-weights time only, one write on a small card, steps timed without weight transfers
  --behind N       time only: words that stand in the chat already (1000)
  --rounds CxR,..  time only: these rounds instead of the usual ones, each so many chats of so many rows (12x1,2x8)
  --text FILE      time only: a real text as the numbers of its words (as /tokenize gives them, with spaces between) instead of made-up words
  --drawn          time only: words drawn at temperature 1 instead of the best ones
  --host-room BYTES  pin this much at most across all cards for completed chats (off by default, serve and words)
                   Muse uses 212992 bytes per 16 words plus up to 129 window pages of 638976 bytes each
                   (966656 with draft layers). About 191 MB for 8192 words without drafts.
  --store DIR      private restart cache, requires --host-room. Write after draining, read before serving.
  --room BYTES     take no more of each card than this (all that is free; for check and paper what a V100 with 32 GB has)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Serve,
    Check,
    Words,
    Time,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub key: Option<web::ApiKey>,
    pub serving_tag: Option<web::ServingTag>,
    pub command: Command,
    pub pack: PathBuf,
    pub plan: Option<usize>,
    pub mia: Option<PathBuf>,
    pub engram: Option<deepseek::EngramChoice>,
    pub engram_dir: Option<PathBuf>,
    pub cards: Vec<String>,
    pub kernels: PathBuf,
    pub processor: Option<bool>,
    pub name: String,
    pub host: String,
    pub port: u16,
    pub wishes: Wishes,
    pub tower: muse::Tower,
    pub cache: Option<muse::Cache>,
    pub behind: u32,
    pub text: Option<PathBuf>,
    pub rounds: Vec<(u32, u32)>,
    pub drawn: bool,
    pub together: bool,
    pub stream_weights: bool,
    pub room: Option<u64>,
    pub host_room: Option<u64>,
    pub store: Option<PathBuf>,
}

/// A V100 with 32 GB has 34,089,730,048 bytes; the driver and the kernels take some 300 MB of them.
const V100: u64 = 33_775_157_248;

impl Options {
    /// What a model may have of a card where so many bytes are free.
    pub fn of(&self, free: u64) -> Result<u64, String> {
        match self.room {
            Some(room) if room > free => Err(format!("--room {room}: only {free} bytes are free on the card")),
            Some(room) => Ok(room),
            None => Ok(free),
        }
    }

    /// The same where there is no card.
    pub fn without_a_card(&self) -> u64 {
        self.room.unwrap_or(V100)
    }

    /// The processor does what a card would do.
    pub fn on_paper(&self) -> bool {
        self.cards == ["paper"]
    }

    pub fn read(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut arguments = arguments.peekable();
        let command = match arguments.next().as_deref() {
            Some("serve") => Command::Serve,
            Some("check") => Command::Check,
            Some("words") => Command::Words,
            Some("time") => Command::Time,
            Some(other) if other.starts_with("--api-key=") => return Err("use serve PACK --api-key KEY or HONEYPOT_API_KEY".into()),
            Some(other) => return Err(format!("{other} is nothing this program does")),
            None => return Err("nothing was asked for".into()),
        };
        let pack: PathBuf = arguments.next_if(|word| !word.starts_with("--")).ok_or("which pack?")?.into();
        let folder = pack.file_name().map(|name| name.to_string_lossy().into_owned());
        let beside = std::env::current_exe().ok().and_then(|program| Some(program.parent()?.join("kernels")));
        let mut options = Options {
            command,
            key: None,
            serving_tag: None,
            name: folder.unwrap_or_else(|| "model".into()),
            pack,
            plan: None,
            mia: None,
            engram: None,
            engram_dir: None,
            cards: vec![],
            kernels: beside.unwrap_or_else(|| "kernels".into()),
            processor: None,
            host: "127.0.0.1".into(),
            port: 8000,
            wishes: Wishes::default(),
            tower: muse::Tower::Auto,
            cache: None,
            behind: 1000,
            text: None,
            rounds: vec![],
            drawn: false,
            together: false,
            stream_weights: false,
            room: None,
            host_room: None,
            store: None,
        };
        while let Some(name) = arguments.next() {
            if name.starts_with("--api-key=") { return Err("use --api-key KEY or HONEYPOT_API_KEY".into()) }
            if name == "--stream-weights" && command == Command::Time {
                options.stream_weights = true;
                continue;
            }
            if name == "--drawn" && command == Command::Time {
                options.drawn = true;
                continue;
            }
            if name == "--chain" {
                options.wishes.chain = true;
                continue;
            }
            if name == "--together" {
                options.together = true;
                continue;
            }
            let value = arguments.next().ok_or_else(|| format!("{name} what?"))?;
            // Do not consume the flag as another option's value and then
            // echo the key in a diagnostic for the next option.
            if value == "--api-key" || value.starts_with("--api-key=") {
                return Err("missing option value before --api-key".into());
            }
            match name.as_str() {
                "--serving-tag" if command == Command::Serve => {
                    if options.serving_tag.is_some() { return Err("duplicate --serving-tag".into()) }
                    options.serving_tag = Some(web::ServingTag::new(&value)?);
                }
                "--api-key" if command == Command::Serve => {
                    if options.key.is_some() { return Err("duplicate --api-key".into()) }
                    options.key = Some(web::ApiKey::new(&value)?);
                }
                "--plan" if command == Command::Check && options.plan.is_none() => options.plan = Some(number(&name, &value)?),
                "--mia" if command == Command::Check && options.mia.is_none() => options.mia = Some(value.into()),
                "--engram" if command != Command::Time => {
                    if options.engram.is_some() { return Err("duplicate --engram".into()); }
                    options.engram = Some(match value.as_str() {
                        "memory" => deepseek::EngramChoice::Fixed(deepseek::Engram::Memory),
                        "drive" => deepseek::EngramChoice::Fixed(deepseek::Engram::Drive),
                        "auto" => deepseek::EngramChoice::Auto,
                        _ => return Err("--engram needs memory, drive or auto".into()),
                    });
                }
                "--engram-dir" if command != Command::Time => {
                    if options.engram_dir.is_some() { return Err("duplicate --engram-dir".into()); }
                    if value.is_empty() || value.starts_with("--") { return Err("--engram-dir needs a folder".into()); }
                    options.engram_dir = Some(value.into());
                }
                "--card" => options.cards.push(value),
                "--kernels" => options.kernels = value.into(),
                "--processor" if command != Command::Time => {
                    if options.processor.is_some() { return Err("duplicate --processor".into()) }
                    options.processor = Some(match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err("--processor needs on or off".into()),
                    });
                }
                "--name" => options.name = value,
                "--host" => options.host = value,
                "--port" => options.port = number(&name, &value)?,
                "--longest" => options.wishes.longest = Some(Pos(number(&name, &value)?)),
                "--chats" => options.wishes.chats = Some(number(&name, &value)?),
                "--windows" => options.wishes.windows = Some(number(&name, &value)?),
                "--cache" => options.cache = Some(match value.as_str() {
                    "8" => muse::Cache::Eight,
                    "16" => muse::Cache::Half,
                    _ => return Err(format!("--cache {value}: use 8 or 16")),
                }),
                "--tower" => options.tower = match value.as_str() {
                    "auto" => muse::Tower::Auto,
                    "host" => muse::Tower::Host,
                    "card" => muse::Tower::Card,
                    _ => return Err(format!("--tower {value}: use auto, host or card")),
                },
                "--drafts" => options.wishes.drafts = Some(Rows(number(&name, &value)?)),
                "--pass" => options.wishes.pass = Some(Rows(number(&name, &value)?)),
                "--behind" => options.behind = number(&name, &value)?,
                "--text" if command == Command::Time => options.text = Some(value.into()),
                "--rounds" if command == Command::Time => options.rounds = value.split(',').map(|round| {
                    let (chats, rows) = round.split_once('x').ok_or_else(|| format!("{name} {round}: chats x rows is wanted, as in 12x1"))?;
                    Ok((number(&name, chats)?, number(&name, rows)?))
                }).collect::<Result<_, String>>()?,
                "--room" => options.room = Some(number(&name, &value)?),
                "--host-room" => options.host_room = Some(number(&name, &value)?),
                "--store" => options.store = Some(value.into()),
                _ => return Err(format!("{name} is no option")),
            }
        }
        if command == Command::Serve && options.key.is_none() {
            options.key = match std::env::var("HONEYPOT_API_KEY") {
                Ok(key) => Some(web::ApiKey::new(&key)?),
                Err(std::env::VarError::NotPresent) => None,
                Err(_) => return Err("invalid HONEYPOT_API_KEY".into()),
            };
        }
        if options.store.is_some() && options.host_room.is_none() {
            return Err("--store requires --host-room".into());
        }
        if options.host_room.is_some() && (options.host_room == Some(0) || options.on_paper() || command == Command::Time) {
            return Err("--host-room requires positive bytes and a card plan for serve, words or check".into());
        }
        if options.on_paper() {
            if options.wishes.drafts.is_some_and(|rows| rows.0 != 0) {
                return Err("paper does not implement draft kernels".into());
            }
            options.wishes.drafts = Some(Rows(0));
        }
        if options.mia.is_some() && options.plan.is_none() { return Err("--mia needs --plan".into()); }
        Ok(options)
    }
}

fn number<N: FromStr>(name: &str, value: &str) -> Result<N, String> {
    value.parse().map_err(|_| format!("{name} {value}: a whole number in range is wanted"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Result<Options, String> {
        Options::read(line.split_whitespace().map(Into::into))
    }

    #[test]
    fn engram_is_one_explicit_choice() {
        for cmd in ["serve", "words", "check"] {
            let pick = |args| read(&format!("{cmd} pack {args}"));
            use deepseek::{Engram, EngramChoice::{Auto, Fixed}};
            assert_eq!(pick("").unwrap().engram.unwrap_or_default(), Fixed(Engram::Memory));
            assert_eq!(pick("--engram auto").unwrap().engram, Some(Auto));
            let drive = pick("--engram drive --engram-dir /tables").unwrap();
            assert_eq!(drive.engram, Some(Fixed(Engram::Drive)));
            assert_eq!(drive.engram_dir, Some(PathBuf::from("/tables")));
            assert_eq!(pick("--engram memory").unwrap().engram, Some(Fixed(Engram::Memory)));
            for bad in ["--engram disk", "--engram drive --engram memory", "--engram-dir --card", "--engram-dir x --engram-dir y"] {
                assert!(pick(bad).is_err(), "{cmd} {bad}");
            }
        }
        assert!(read("time pack --engram drive").is_err());
    }

    #[test]
    fn muse_cache() {
        assert_eq!(read("check pack").unwrap().cache, None);
        assert_eq!(read("serve pack --cache 8").unwrap().cache, Some(muse::Cache::Eight));
        assert_eq!(read("words pack --cache 16").unwrap().cache, Some(muse::Cache::Half));
        assert!(read("check pack --cache 4").is_err());
    }

    #[test]
    fn tower_placement() {
        assert_eq!(read("check pack").unwrap().tower, muse::Tower::Auto);
        assert_eq!(read("serve pack --tower host").unwrap().tower, muse::Tower::Host);
        assert_eq!(read("words pack --tower card").unwrap().tower, muse::Tower::Card);
        assert!(read("check pack --tower gpu").is_err());
    }

    #[test]
    fn serving_tag_is_one_header_value() {
        assert!(read("serve pack --serving-tag example-1").unwrap().serving_tag.is_some());
        assert!(read("check pack --serving-tag example-1").is_err());
        assert!(read("serve pack --serving-tag A --serving-tag B").is_err());
        for value in ["", "a b", "a\r\nx: s", "λ"] {
            assert!(web::ServingTag::new(value).is_err());
        }
    }

    #[test]
    fn key_never_prints() {
        let options = read("serve pack --card paper --api-key example-key").unwrap();
        assert!(!format!("{options:?}").contains("example-key"));
        assert!(read("check pack --api-key example-key").is_err());
        assert!(read("serve pack --api-key").is_err());
        for line in ["serve pack --api-key=example-key", "--api-key=example-key",
                     "serve pack --name --api-key example-key", "serve pack --port --api-key=example-key"] {
            assert!(!read(line).unwrap_err().contains("example-key"));
        }
    }

    #[test]
    fn the_processor_is_asked_once_and_plainly() {
        for command in ["serve", "words", "check"] {
            let asked = |more: &str| read(&format!("{command} pack {more}"));
            assert_eq!(asked("").unwrap().processor, None);
            assert_eq!(asked("--processor on").unwrap().processor, Some(true));
            assert_eq!(asked("--processor off").unwrap().processor, Some(false));
            for bad in ["--processor", "--processor no", "--processor on --processor off"] {
                assert!(asked(bad).is_err());
            }
        }
        assert!(read("time pack --processor off").is_err());
    }

    #[test]
    fn pages_are_explicit() {
        assert!(read("serve pack --store saved").is_err());
        assert!(read("words pack --host-room 0").is_err());
        assert!(read("serve pack --card paper --host-room 8").is_err());
        assert!(read("serve pack --host-room 500000000 --store saved").is_ok());
    }

    #[test]
    fn a_limit_on_drafts_including_none() {
        assert_eq!(read("check pack --drafts 0").unwrap().wishes.drafts, Some(Rows(0)));
        assert_eq!(read("time pack --drafts 4 --chain").unwrap().wishes.drafts, Some(Rows(4)));
        assert!(read("time pack --stream-weights").unwrap().stream_weights);
        let options = read("time pack --rounds 12x1,2x8 --drawn").unwrap();
        assert_eq!((options.rounds, options.drawn), (vec![(12, 1), (2, 8)], true));
        assert!(read("time pack --rounds 12").is_err() && read("serve pack --rounds 1x1").is_err());
        assert!(read("serve pack --stream-weights").is_err());
        assert!(read("time pack --chain").unwrap().wishes.chain);
        assert_eq!(read("check src --plan 8 --mia donor").unwrap().plan, Some(8));
        assert!(read("words src --plan 12").is_err());
        assert!(read("check src --mia donor").is_err());
        assert_eq!(read("words pack --card paper").unwrap().wishes.drafts, Some(Rows(0)));
        assert!(read("words pack --card paper --drafts 1").is_err());
        assert!(read("serve pack --drafts -1").is_err());
    }

    #[test]
    fn a_line_says_what_is_wanted() {
        let options = read("serve /packs/muse-1 --card 0000:1A:00.0 --card 0000:1B:00.0 --port 9000 --longest 100000").unwrap();
        assert_eq!((options.command, options.pack.to_str(), options.name.as_str(), options.port), (Command::Serve, Some("/packs/muse-1"), "muse-1", 9000));
        assert_eq!((options.cards.len(), options.wishes), (2, Wishes { longest: Some(Pos(100_000)), ..Wishes::default() }));
        for (line, why) in [("", "nothing was asked for"), ("bake x", "bake is nothing this program does"), ("serve", "which pack?"), ("serve --port 1", "which pack?"), ("check p --port", "--port what?"), ("check p --port 70000", "--port 70000: a whole number in range is wanted"), ("check p --fast 1", "--fast is no option")] {
            assert_eq!(read(line).unwrap_err(), why);
        }
    }
}
