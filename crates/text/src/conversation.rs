// SPDX-License-Identifier: Apache-2.0
//! A conversation as both APIs mean it, and an answer as both tell it. The web door makes the one and writes the other; a model's form stands between them.

use std::fmt;
use std::sync::Arc;
use units::Word;

/// Everything that decides which words the model reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Conversation {
    pub messages: Vec<Message>,
    pub tools: Vec<Tool>,
    pub choice: Choice,
    pub thinking: Thinking,
    /// Settings of the model's own form that a request may name (`chat_template_kwargs`), as they came. A form refuses one it does not know.
    pub own: json::Object,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    /// `system` and `developer`.
    System { text: String },
    User { parts: Vec<Part> },
    Assistant { thinking: Option<String>, text: String, calls: Vec<Call> },
    /// What a tool gave back. `call`: the number of the call it answers.
    Tool { call: String, parts: Vec<Part> },
    /// A later developer turn keeps its role. Instructions can also include media.
    Instruction { role: Instruction, parts: Vec<Part> },
    /// A timestamp the caller asked to show, already formatted for the header.
    TimedUser { timestamp: String, parts: Vec<Part> },
    Addressed { address: Address, thinking: Option<String>, content: Content, calls: Vec<Call> },
    /// An explicit tool name takes precedence over looking it up by call id.
    NamedTool { name: String, parts: Vec<Part> },
}

impl Message {
    /// What it holds in blocks.
    pub fn parts(&self) -> &[Part] {
        match self {
            Self::User { parts }
            | Self::Tool { parts, .. }
            | Self::NamedTool { parts, .. }
            | Self::Instruction { parts, .. }
            | Self::TimedUser { parts, .. }
            | Self::Addressed { content: Content::Parts(parts), .. } => parts,
            _ => &[],
        }
    }

    /// The files of its pictures.
    pub fn files(&self) -> impl Iterator<Item = &Arc<[u8]>> {
        self.parts().iter().filter_map(|part| if let Part::Picture(file) = part { Some(file) } else { None })
    }
}

/// Inkling treats an empty string and a list containing empty text differently.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instruction {
    System,
    Developer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Address {
    Default,
    /// Muse's recipient and, for a custom recipient, whether this ends the turn.
    To { recipient: String, end_turn: bool },
    /// Inkling can name the speaker in an assistant message.
    From(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    /// A picture as it came: the file's bytes, not yet looked at.
    Picture(Arc<[u8]>),
    Video(Arc<[u8]>),
}

/// A tool the model may call.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    /// JSON schema, the names in the order they came: models are sensitive to it.
    pub parameters: json::Object,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: json::Object,
}

/// Whether tools are called.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    /// As the model likes.
    Free,
    Never,
    /// At least one.
    Some,
    /// This one.
    This(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinking {
    /// As the model's own form has it when nothing is said.
    AsUsual,
    Off,
    On(Effort),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    AsUsual,
    Low,
    Medium,
    High,
}

/// A piece of an answer, in the order it is told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Thinking(String),
    Text(String),
    /// A call begins; its arguments follow in pieces of JSON text.
    Call { id: String, name: String },
    Arguments(String),
    CallEnds,
    /// A call that had begun cannot be finished; carries what the model wrote for it so far.
    CallBreaks(String),
}

/// A conversation this model cannot read, in words for whoever sent it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unreadable {
    /// Where in the conversation, as `messages[3]`.
    pub way: String,
    pub what: String,
}

impl fmt::Display for Unreadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.way, self.what)
    }
}
impl std::error::Error for Unreadable {}

/// Where a constrained answer begins and how the model spells a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    Unsupported,
    Muse,
    Qwen { after: Option<Word>, open: Word, close: Word },
}

/// How one model talks: its tokenizer and its chat form together.
pub trait Form: Send + Sync {
    /// The same tokenizer that renders this model's prompts, when available.
    fn tokenizer(&self) -> Option<&crate::Tokenizer> { None }
    /// A model with a fixed script can enforce a choice without a byte grammar.
    fn native_tool_choice(&self) -> bool { false }
    fn muse(&self) -> bool { false }
    /// The word that stands for a picture in this form's prompts, and later for each of its rows. None: a form without pictures.
    fn picture(&self) -> Option<Word> { None }
    /// The files of a conversation's pictures, one after the other as those words stand in its prompt.
    fn files<'a>(&self, conversation: &'a Conversation) -> Vec<&'a Arc<[u8]>> {
        conversation.messages.iter().flat_map(Message::files).collect()
    }
    fn script(&self, _: &Conversation) -> Script {
        if self.muse() { Script::Muse } else { Script::Unsupported }
    }
    /// The original bytes can be only part of a UTF-8 character.
    fn spelling(&self, word: Word) -> Option<Vec<u8>> {
        self.tokenizer()?.bytes(word).ok().map(<[u8]>::to_vec)
    }
    /// A word of the script. A plain answer shows none of them unless it is asked to.
    fn special(&self, word: Word) -> bool { self.tokenizer().is_some_and(|t| t.special(word)) }
    /// The words of a conversation, up to where the model is to go on.
    fn prompt(&self, conversation: &Conversation) -> Result<Vec<Word>, Unreadable>;
    /// The words of plain text (`/v1/completions`), without any form.
    fn plain(&self, text: &str) -> Vec<Word>;
    /// Each of these ends an answer.
    fn ends(&self) -> &[Word];
    /// Passages that the model writes in the same words each time, where its answer begins or one part of it ends and the next begins. Nobody sees them. Each begins with a word that
    /// stands nowhere else.
    fn phrases(&self) -> Vec<Vec<Word>> { vec![] }
    /// Reads one answer to this conversation. `stops`: texts that end it and are not told.
    fn reader(&self, conversation: &Conversation, stops: &[String]) -> Box<dyn Reader>;
    /// Reads plain text back.
    fn plain_reader(&self, stops: &[String]) -> Box<dyn Reader>;
}

/// Turns the words of one answer into pieces while they come. What could still become a stop text, a tag or half a sign is held back.
pub trait Reader: Send {
    /// Keep Muse commentary out of a constrained final answer.
    fn constrained(&mut self) {}
    /// True while a word can still contribute bytes to a later text piece.
    fn holds_text(&self) -> bool;
    fn read(&mut self, words: &[Word]) -> Heard;
    /// No word comes any more: what was held back.
    fn end(&mut self) -> Vec<Piece>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Heard {
    pub pieces: Vec<Piece>,
    /// A stop text came: the answer ends here, whatever words follow.
    pub stopped: Option<String>,
}
