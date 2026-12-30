// SPDX-License-Identifier: Apache-2.0
//! Conversations with pictures through the door, over both APIs, against the words the maker's own code makes of them (deepseek_pictures.py).
use json::Value;
use std::env::var;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, mpsc};
use talk::pictures::is_cell;
use talk::{Answer, End, Engine, Facts, Health, Listening, News, Pos, Question, Refusal, Rows, Word};

/// Keeps what it is asked and says one word.
struct Asked(Facts, Mutex<Option<Question>>);

impl Engine for Asked {
    fn facts(&self) -> &Facts {
        &self.0
    }
    fn health(&self) -> Health {
        Health::Well
    }
    fn ask(&self, question: Question) -> Result<Answer, Refusal> {
        *self.1.lock().unwrap() = Some(question);
        let (send, news) = mpsc::channel();
        for one in [News::Read { known: Rows(0) }, News::Words(vec![Word(1)]), News::End(End::Word(Word(1)))] {
            send.send(one).unwrap();
        }
        Ok(Answer { news, listening: Listening::new(|| ()) })
    }
}

/// Another name for every other text, and that is all this test needs of a digest.
fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut name = [0u8; 32];
    for (at, &byte) in bytes.iter().enumerate() {
        let at = at % 32;
        name[at] = name[at].rotate_left(3) ^ byte ^ name[(at + 31) % 32];
    }
    name
}

fn post(address: std::net::SocketAddr, path: &str, body: &str) -> Value {
    let mut wire = TcpStream::connect(address).unwrap();
    write!(wire, "POST {path} HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut reply = String::new();
    wire.read_to_string(&mut reply).unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200 "), "{path}: {reply}");
    json::parse(body.as_bytes()).unwrap()
}

fn ids(value: &Value, name: &str) -> Vec<u32> {
    value.at("").field(name).unwrap().list().unwrap().iter().map(|id| id.whole().unwrap()).collect()
}

#[test]
#[ignore = "needs VOCAB, the maker's tokenizer.json, and ROWS, what deepseek_pictures.py wrote"]
fn the_makers_words_and_pictures() {
    let form = text::form("deepseek_v41", text::Tokenizer::load(var("VOCAB").unwrap()).unwrap()).unwrap();
    let engine = Arc::new(Asked(Facts { name: "deepseek".into(), longest: Pos(524_288), words: 129_280 }, Mutex::new(None)));
    let model = web::Model::new(engine.clone(), Arc::new(form)).with_deepseek_messages().with_pictures(digest, true);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || web::Door::new(vec![model]).unwrap().serve(listener));

    let rows = std::fs::read_to_string(var("ROWS").unwrap()).unwrap();
    let mut seen = 0;
    for (number, line) in rows.lines().enumerate() {
        let row = json::parse(line.as_bytes()).unwrap();
        let want = ids(&row, "ids");
        let [openai, anthropic] = ["openai", "anthropic"].map(|api| row.at("").field(api).unwrap().value.to_string());
        let same = |got: &[u32], door: &str| {
            let differ = got.iter().zip(&want).position(|(a, b)| a != b);
            assert!(got.len() == want.len() && differ.is_none(), "conversation {number}, {door}: {} words, the maker's {}, the first other one at {differ:?}", got.len(), want.len());
        };
        // Without its limit the request of the one API is what the other door counts.
        let effort = openai.replacen("\"reasoning_effort\"", "\"stream\":false,\"max_tokens\":4,\"return_token_ids\":true,\"reasoning_effort\"", 1);
        same(&ids(&post(address, "/tokenize", &openai), "tokens"), "/tokenize");
        same(&ids(&post(address, "/v1/messages/tokenize", &anthropic), "ids"), "/v1/messages/tokenize");
        let counted: usize = post(address, "/v1/messages/count_tokens", &anthropic).at("").field("input_tokens").unwrap().whole().unwrap();
        assert_eq!(counted, want.len(), "conversation {number}");
        for (path, body) in [("/v1/chat/completions", &effort), ("/v1/messages", &anthropic)] {
            let answer = post(address, path, body);
            if path == "/v1/chat/completions" {
                same(&ids(&answer, "prompt_token_ids"), "the ids that the answer tells");
            }
            let question = engine.1.lock().unwrap().take().unwrap();
            same(&question.prompt.iter().map(|&word| if is_cell(word) { 129_264 } else { word.0 }).collect::<Vec<_>>(), path);
            let pictures = row.at("").field("pictures").unwrap();
            let mut cells = 0;
            for picture in pictures.list().unwrap() {
                let whole = |name| picture.field(name).unwrap().whole::<usize>().unwrap();
                let start = whole("start");
                let named = question.more.as_ref().unwrap().pictures.iter().find(|p| p.cell(question.prompt[start]) == Some(0)).unwrap();
                let grid = named.picture.grid();
                assert_eq!((grid.height, grid.width), (whole("lines"), whole("columns")), "conversation {number}, the picture at {start}");
                let sum = named.picture.samples().iter().zip(1u64..).fold(0u64, |sum, (&byte, at)| sum.wrapping_add(at * u64::from(byte)));
                assert_eq!(sum.to_string(), picture.field("sum").unwrap().text().unwrap(), "conversation {number}, the pixels at {start}");
                for at in 0..named.picture.cells() {
                    assert_eq!(named.cell(question.prompt[start + at]), Some(at));
                }
                cells += named.picture.cells();
                seen += 1;
            }
            assert_eq!(question.prompt.iter().filter(|word| is_cell(**word)).count(), cells, "conversation {number}");
        }
    }
    assert!(seen > 400, "{seen} pictures");
}
