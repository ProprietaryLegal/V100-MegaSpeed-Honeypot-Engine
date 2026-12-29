// SPDX-License-Identifier: Apache-2.0
//! Writes the C header and the Rust half of a kind. Both lay the fields in the same order, and both check the layout worked out here.

use crate::read::{Door, Field, Kind, Number, Sum, Use, What};
use std::fmt::Write;

const HEAD: &str = "made by doors-make from kernels/";

fn camel(name: &str) -> String {
    name.split('_').map(|part| part[..1].to_uppercase() + &part[1..]).collect()
}

fn c_type(of: Number) -> &'static str {
    match of {
        Number::I32 | Number::Bool => "int32_t",
        Number::U32 => "uint32_t",
        Number::U64 => "uint64_t",
        Number::F32 => "float",
    }
}

fn rust_type(of: Number) -> &'static str {
    match of {
        Number::I32 => "i32",
        Number::U32 => "u32",
        Number::U64 => "u64",
        Number::F32 => "f32",
        Number::Bool => "bool",
    }
}

/// Bytes and alignment of a field.
fn room(what: &What) -> (usize, usize) {
    match what {
        What::Number { of: Number::U64, times, .. } => (8 * times, 8),
        What::Number { times, .. } => (4 * times, 4),
        What::Memory { .. } => (8, 8),
    }
}

/// Where each field lies, and how many bytes the whole has.
fn layout(door: &Door) -> (Vec<usize>, usize) {
    let (mut at, mut widest, mut places) = (0usize, 1, vec![]);
    for field in &door.fields {
        let (bytes, aligned) = room(&field.what);
        at = at.next_multiple_of(aligned);
        places.push(at);
        at += bytes;
        widest = widest.max(aligned);
    }
    (places, at.next_multiple_of(widest))
}

/// A bracket as it was written, for people.
fn shown(sum: &Sum) -> String {
    match sum {
        Sum::Whole(n) => n.to_string(),
        Sum::Field(name) => name.clone(),
        Sum::Two(a, sign, b) => format!("({} {sign} {})", shown(a), shown(b)),
        Sum::Call(name, a, b) => format!("{name}({}, {})", shown(a), shown(b)),
    }
}

fn shown_size(size: &[Sum]) -> String {
    size.iter().fold(String::new(), |mut all, sum| {
        let text = shown(sum);
        let _ = write!(all, "[{}]", text.strip_prefix('(').and_then(|t| t.strip_suffix(')')).unwrap_or(&text));
        all
    })
}

fn shown_what(what: &What) -> String {
    match what {
        What::Number { range: Some((from, to)), .. } => format!("{from}..={to}"),
        What::Number { .. } => String::new(),
        What::Memory { use_, maybe, element, size, aligned } => {
            let use_ = match use_ {
                Use::In => "read",
                Use::Out => "written",
                Use::InOut => "read and written",
                Use::Work => "work space",
            };
            format!("{use_}: {} {}, at a multiple of {aligned}{}", element.name, shown_size(size), if *maybe { "; may be missing" } else { "" })
        }
    }
}

fn note(field: &Field) -> String {
    [shown_what(&field.what), field.says.clone()].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join(". ")
}

/// FNV-1a over what both halves were made from: another field, order, type, limit or size gives another number.
fn fingerprint(kind: &Kind) -> u64 {
    let mut text = kind.name.clone();
    for door in &kind.doors {
        let _ = write!(text, "|{}", door.name);
        for field in &door.fields {
            let of = if let What::Number { of, times, .. } = &field.what { format!("{}x{times}", rust_type(*of)) } else { String::new() };
            let _ = write!(text, ";{}:{of}:{}", field.name, shown_what(&field.what));
        }
    }
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |sum, byte| (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3))
}

pub fn header(kind: &Kind) -> String {
    let (name, big) = (&kind.name, kind.name.to_uppercase());
    let mut out = format!(
        "/* {HEAD}{name}/doors.def. Do not change it here. */\n#pragma once\n#include <stddef.h>\n#include <stdint.h>\n\n\
         /* The library gives this number back from {name}_doors(): the engine refuses one that was built for other doors. */\n\
         #define {big}_DOORS 0x{:016x}ull\n\n#ifdef __cplusplus\nextern \"C\" {{\n#define DOORS_CHECK static_assert\n#else\n#define DOORS_CHECK _Static_assert\n#endif\n\n\
         uint64_t {name}_doors(void);\n/* What must be ready once a card, before anything waits. 0 is good. */\nint32_t {name}_open(void* queue);\n\
         /* Why the last call of this thread was not good. */\nconst char* {name}_why(void);\n",
        fingerprint(kind)
    );
    for door in &kind.doors {
        let full = format!("{name}_{}", door.name);
        let (places, bytes) = layout(door);
        let _ = write!(out, "\n/* {} */\ntypedef struct {full}_t {{\n", door.says);
        for field in &door.fields {
            let declared = match &field.what {
                What::Number { of, times: 1, .. } => format!("{} {}", c_type(*of), field.name),
                What::Number { of, times, .. } => format!("{} {}[{times}]", c_type(*of), field.name),
                What::Memory { use_: Use::In, .. } => format!("const void* {}", field.name),
                What::Memory { .. } => format!("void* {}", field.name),
            };
            let note = note(field);
            let _ = if note.is_empty() { writeln!(out, "  {declared};") } else { writeln!(out, "  {declared}; /* {note} */") };
        }
        let _ = write!(out, "}} {full}_t;\nDOORS_CHECK(sizeof({full}_t) == {bytes}, \"layout\");\n");
        let (last, at) = (&door.fields[door.fields.len() - 1].name, places[places.len() - 1]);
        let _ = write!(out, "DOORS_CHECK(offsetof({full}_t, {last}) == {at}, \"layout\");\nint32_t {full}(const {full}_t* d, void* queue);\n");
    }
    out + "\n#undef DOORS_CHECK\n#ifdef __cplusplus\n}\n#endif\n"
}

/// The bracket in Rust: whole numbers of 64 bits, every step checked. `self_`: how a field is reached.
fn rust_sum(sum: &Sum) -> String {
    match sum {
        Sum::Whole(n) => format!("whole({n})"),
        Sum::Field(name) => format!("whole({name})"),
        Sum::Two(a, sign, b) => {
            let step = match sign {
                '+' => "plus",
                '-' => "less",
                '*' => "times",
                _ => "over",
            };
            format!("{step}({}, {})", rust_sum(a), rust_sum(b))
        }
        Sum::Call(name, a, b) => format!("{}({}, {})", if name == "up" { "up" } else { name }, rust_sum(a), rust_sum(b)),
    }
}

fn used<'a>(sum: &'a Sum, into: &mut Vec<&'a str>) {
    match sum {
        Sum::Whole(_) => {}
        Sum::Field(name) => {
            if !into.contains(&name.as_str()) {
                into.push(name);
            }
        }
        Sum::Two(a, _, b) | Sum::Call(_, a, b) => {
            used(a, into);
            used(b, into);
        }
    }
}

pub fn rust(kind: &Kind) -> String {
    let name = &kind.name;
    let mut out = format!(
        "// SPDX-License-Identifier: Apache-2.0\n// {HEAD}{name}/doors.def. Do not change it here.\n#![allow(clippy::too_many_arguments)]\n\nuse crate::parts::*;\n\n\
         /// The library of this kind, opened and fitting.\npub struct {} {{\n    why: Why,\n    ready: unsafe extern \"C\" fn(Handle) -> i32,\n",
        camel(name)
    );
    for door in &kind.doors {
        let _ = writeln!(out, "    {}: unsafe extern \"C\" fn(*const Raw{}, Handle) -> i32,", door.name, camel(&door.name));
    }
    let _ = write!(
        out,
        "}}\n\nimpl {0} {{\n    pub(crate) fn open(folder: &Path) -> Done<Self> {{\n        let library = Library::own(&file(folder, \"{name}\")?)?;\n        \
         // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.\n        unsafe {{\n            \
         fits(\"{name}\", library.entry::<unsafe extern \"C\" fn() -> u64>(\"{name}_doors\")?(), 0x{1:016x})?;\n            Ok(Self {{\n                why: library.entry(\"{name}_why\")?,\n                ready: library.entry(\"{name}_open\")?,\n",
        camel(name),
        fingerprint(kind)
    );
    for door in &kind.doors {
        let _ = writeln!(out, "                {}: library.entry(\"{name}_{0}\")?,", door.name);
    }
    out += "            })\n        }\n    }\n";
    let _ = write!(
        out,
        "\n    /// Makes ready on this card what must be ready before anything waits.\n    pub(crate) fn prepare(&self, queue: Handle) -> Done {{\n        \
         // SAFETY: as above.\n        unsafe {{ answer(\"{name}_open\", (self.ready)(queue), self.why) }}\n    }}\n}}\n"
    );
    for door in &kind.doors {
        rust_door(&mut out, kind, door);
    }
    out
}

fn rust_door(out: &mut String, kind: &Kind, door: &Door) {
    let (big, full) = (camel(&door.name), format!("{}_{}", kind.name, door.name));
    let (places, bytes) = layout(door);
    let _ = write!(out, "\n/// {}\n#[derive(Clone, Copy, Debug, PartialEq)]\npub struct {big} {{\n", door.says);
    for field in &door.fields {
        let note = note(field);
        if !note.is_empty() {
            let _ = writeln!(out, "    /// {note}");
        }
        let kind = match &field.what {
            What::Number { of, times: 1, .. } => rust_type(*of).to_string(),
            What::Number { of, times, .. } => format!("[{}; {times}]", rust_type(*of)),
            What::Memory { maybe: true, .. } => "Option<Spot>".into(),
            What::Memory { .. } => "Spot".into(),
        };
        let _ = writeln!(out, "    pub {}: {kind},", field.name);
    }
    let _ = write!(out, "}}\n\n#[repr(C)]\npub(crate) struct Raw{big} {{\n");
    for field in &door.fields {
        let kind = match &field.what {
            What::Number { of: Number::Bool, times: 1, .. } => "i32".to_string(),
            What::Number { of: Number::Bool, times, .. } => format!("[i32; {times}]"),
            What::Number { of, times: 1, .. } => rust_type(*of).to_string(),
            What::Number { of, times, .. } => format!("[{}; {times}]", rust_type(*of)),
            What::Memory { .. } => "u64".into(),
        };
        let _ = writeln!(out, "    {}: {kind},", field.name);
    }
    let last = door.fields.len() - 1;
    let _ = write!(
        out,
        "}}\nconst _: () = assert!(size_of::<Raw{big}>() == {bytes} && std::mem::offset_of!(Raw{big}, {}) == {});\n\nimpl {big} {{\n    pub const NAME: &'static str = \"{full}\";\n",
        door.fields[last].name, places[last]
    );
    for field in &door.fields {
        let What::Memory { element, size, .. } = &field.what else { continue };
        let mut names = vec![];
        size.iter().for_each(|sum| used(sum, &mut names));
        let arguments: Vec<String> = names
            .iter()
            .map(|name| {
                let Some(What::Number { of, .. }) = door.fields.iter().find(|f| f.name == *name).map(|f| &f.what) else { unreachable!("checked by the reader") };
                format!("{name}: {}", rust_type(*of))
            })
            .collect();
        let sizes: Vec<String> = size.iter().map(rust_sum).collect();
        let _ = write!(
            out,
            "\n    /// So many bytes `{}` has; none if the numbers make no size.\n    pub fn {}_bytes({}) -> Option<u64> {{\n        bytes({}, &[{}])\n    }}\n",
            field.name,
            field.name,
            arguments.join(", "),
            element.bits,
            sizes.join(", ")
        );
    }
    out.push_str("\n    /// Whether numbers and places are what the door takes.\n    pub fn check(&self) -> Result<(), String> {\n");
    for field in &door.fields {
        match &field.what {
            What::Number { of, times, range: Some((from, to)) } => {
                let show = if *of == Number::F32 { (format!("{from}f32"), format!("{to}f32")) } else { (from.clone(), to.clone()) };
                let each = if *times == 1 { format!("[self.{}]", field.name) } else { format!("self.{}", field.name) };
                let _ = writeln!(out, "        range(\"{}\", &{each}, {}..={})?;", field.name, show.0, show.1);
            }
            What::Number { .. } => {}
            What::Memory { maybe, size, aligned, .. } => {
                let mut names = vec![];
                size.iter().for_each(|sum| used(sum, &mut names));
                let arguments: Vec<String> = names.iter().map(|name| format!("self.{name}")).collect();
                let call = format!("Self::{}_bytes({})", field.name, arguments.join(", "));
                let _ = if *maybe {
                    writeln!(out, "        self.{0}.map_or(Ok(()), |spot| spot.takes(\"{0}\", {call}, {aligned}))?;", field.name)
                } else {
                    writeln!(out, "        self.{0}.takes(\"{0}\", {call}, {aligned})?;", field.name)
                };
            }
        }
    }
    out.push_str("        Ok(())\n    }\n\n    /// What it reads and what it writes, as much as it really touches.\n    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {\n");
    // a place that may be missing makes a list of what is there
    let gaps = door.fields.iter().any(|field| matches!(field.what, What::Memory { maybe: true, .. }));
    out.push_str(if gaps { "        [\n" } else { "        vec![\n" });
    for field in &door.fields {
        let What::Memory { use_, maybe, size, .. } = &field.what else { continue };
        let use_ = match use_ {
            Use::In => "In",
            Use::Out => "Out",
            Use::InOut => "InOut",
            Use::Work => "Work",
        };
        let mut names = vec![];
        size.iter().for_each(|sum| used(sum, &mut names));
        let arguments: Vec<String> = names.iter().map(|name| format!("self.{name}")).collect();
        let call = format!("Self::{}_bytes({})", field.name, arguments.join(", "));
        let _ = if *maybe {
            writeln!(out, "            self.{0}.map(|spot| (Use::{use_}, \"{0}\", spot.first({call}))),", field.name)
        } else if gaps {
            writeln!(out, "            Some((Use::{use_}, \"{0}\", self.{0}.first({call}))),", field.name)
        } else {
            writeln!(out, "            (Use::{use_}, \"{0}\", self.{0}.first({call})),", field.name)
        };
    }
    out.push_str(if gaps { "        ].into_iter().flatten().collect()\n    }\n\n" } else { "        ]\n    }\n\n" });
    let _ = write!(
        out,
        "    /// What the library is given.\n    pub(crate) fn raw(&self, ground: &Ground) -> Done<Raw{big}> {{\n        self.check().map_err(|what| refused(Self::NAME, what))?;\n        Ok(Raw{big} {{\n"
    );
    for field in &door.fields {
        let value = match &field.what {
            What::Number { of: Number::Bool, times: 1, .. } => format!("i32::from(self.{})", field.name),
            What::Number { of: Number::Bool, .. } => format!("self.{}.map(i32::from)", field.name),
            What::Number { .. } => format!("self.{}", field.name),
            What::Memory { maybe: true, .. } => format!("self.{0}.map_or(Ok(0), |spot| ground.address(spot))?", field.name),
            What::Memory { .. } => format!("ground.address(self.{})?", field.name),
        };
        let _ = writeln!(out, "            {}: {value},", field.name);
    }
    let _ = write!(
        out,
        "        }})\n    }}\n\n    pub(crate) fn go(&self, of: &{}, ground: &Ground, queue: Handle) -> Done {{\n        let raw = self.raw(ground)?;\n        \
         // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).\n        \
         answer(Self::NAME, unsafe {{ (of.{})(&raw, queue) }}, of.why)\n    }}\n}}\n",
        camel(&kind.name),
        door.name
    );
}

/// made/mod.rs: all kinds together.
pub fn list(kinds: &[Kind]) -> String {
    let mut out = format!("// SPDX-License-Identifier: Apache-2.0\n// {HEAD}*/doors.def. Do not change it here.\n\nuse crate::parts::*;\n\n");
    for kind in kinds {
        let _ = writeln!(out, "pub mod {};", kind.name);
    }
    out.push_str("\n/// Every library, opened.\npub struct Kernels {\n");
    for kind in kinds {
        let _ = writeln!(out, "    {0}: {0}::{1},", kind.name, camel(&kind.name));
    }
    out.push_str("}\n\n/// One card program with everything it needs: plain data, so that a round is a list that can be looked at without a card.\n#[derive(Clone, Copy, Debug, PartialEq)]\npub enum Launch {\n");
    let doors = || kinds.iter().flat_map(|kind| kind.doors.iter().map(move |door| (kind, door, format!("{}{}", camel(&kind.name), camel(&door.name)))));
    for (kind, door, full) in doors() {
        let _ = writeln!(out, "    {full}({}::{}),", kind.name, camel(&door.name));
    }
    out.push_str("}\n");
    for (kind, door, full) in doors() {
        let _ = write!(out, "impl From<{0}::{1}> for Launch {{\n    fn from(door: {0}::{1}) -> Self {{\n        Launch::{full}(door)\n    }}\n}}\n", kind.name, camel(&door.name));
    }
    out.push_str("\nimpl Kernels {\n    /// Opens the libraries in this folder; one that was built for other doors is refused.\n    pub fn open(folder: &Path) -> Done<Self> {\n        Ok(Self {\n");
    for kind in kinds {
        let _ = writeln!(out, "            {0}: {0}::{1}::open(folder)?,", kind.name, camel(&kind.name));
    }
    out.push_str("        })\n    }\n\n    /// Makes ready on this card what must be ready before anything waits. Once a card, at the start.\n    pub fn prepare<'id>(&self, on: &impl Orders<'id>) -> Done {\n");
    for kind in kinds {
        let _ = writeln!(out, "        self.{}.prepare(on.handle())?;", kind.name);
    }
    out.push_str("        Ok(())\n    }\n\n    /// Puts one program in line.\n    pub fn launch<'id>(&self, on: &impl Orders<'id>, ground: &Ground<'id>, launch: &Launch) -> Done {\n        match launch {\n");
    for (kind, _, full) in doors() {
        let _ = writeln!(out, "            Launch::{full}(door) => door.go(&self.{}, ground, on.handle()),", kind.name);
    }
    out.push_str("        }\n    }\n}\n\nimpl Launch {\n");
    for (what, gives, body) in [("name", "&'static str", ""), ("check", "Result<(), String>", "check"), ("touches", "Vec<(Use, &'static str, Spot)>", "touches")] {
        let _ = write!(out, "    pub fn {what}(&self) -> {gives} {{\n        match self {{\n");
        for (kind, door, full) in doors() {
            let _ = if body.is_empty() {
                writeln!(out, "            Launch::{full}(_) => {}::{}::NAME,", kind.name, camel(&door.name))
            } else {
                writeln!(out, "            Launch::{full}(door) => door.{body}(),")
            };
        }
        out.push_str("        }\n    }\n");
    }
    out + "}\n"
}
