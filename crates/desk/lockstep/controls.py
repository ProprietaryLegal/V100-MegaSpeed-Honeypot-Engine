# SPDX-License-Identifier: Apache-2.0
"""Does the test notice? For every rule below the desk is built once more with that one rule changed. Each of these desks must be caught.

    controls.py SCRATCH build       builds them (plain Python, cargo on the path)
    controls.py SCRATCH run I N     plays courses with every N-th of them from the I-th until today's engine disagrees
    controls.py SCRATCH walk        the same for the walk through all states and for the streams: they must find what is wrong
    controls.py SCRATCH pages       spoil each of the page and batch rules below
    controls.py SCRATCH windows     measure the opposite window priority on the same follow-ups"""
import os, shutil, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

DESK = Path(__file__).resolve().parents[1]
CHANGED = [  # the rule, its file, what stands there, what stands there instead
    ("three orders under way while nothing is cut", "policy.rs", "if self.flight.len() >= self.stages() {\n            return Turn::Wait;", "if self.flight.len() + 1 >= self.stages() {\n            return Turn::Wait;"),
    ("first come, first served", "policy.rs", "self.waiting.iter().find(", "self.waiting.iter().rev().find("),
    ("the first who is owed a round gets it", "policy.rs", "self.owed.iter().find(ready)", "self.owed.iter().rev().find(ready)"),
    ("the slot where its rows reach furthest", "policy.rs", "(Reverse(start.at()), copied(start))", "(start.at(), copied(start))"),
    ("prompt probabilities use nothing read before", "policy.rs", "if ask.every_row {", "if false {"),
    ("a chat not read to its end leaves nothing", "desk.rs", "let whole = record.done.0 as usize >= record.prompt.len();", "let whole = true;"),
    ("an end word counts before the length", "desk.rs", "if r.chat.ask.question.ends.contains(&word) { Some(Finish::EndWord(word)) } else { full.then_some(Finish::Length) }", "if full { Some(Finish::Length) } else { r.chat.ask.question.ends.contains(&word).then_some(Finish::EndWord(word)) }"),
    ("as many under way as chats write, and two", "policy.rs", "self.flight.len() >= writers + 2", "self.flight.len() >= writers + 1"),
    ("two parts under way beside writers", "policy.rs", "parts < 2", "parts < 1"),
    ("after a part every writer is owed a round", "desk.rs", ".filter(|chat| self.had.contains(chat))", ".filter(|chat| self.had.contains(chat)).take(1)"),
    ("next is the one whose last order is oldest", "policy.rs", "min_by_key(|r| r.last)", "min_by_key(|r| r.chat.no)"),
    ("ends of prompts before anything else", "policy.rs", "        readers.retain(|r| self.stretch(r) == furthest);\n", ""),
    ("nobody comes in while an end is read", "policy.rs", "furthest == Stretch::Head && (", "("),
    ("a second chunk before somebody new", "policy.rs", "chunks == Chunks::Whole && self.chunks_in_a_row == 1", "false"),
    ("the chunks that end a prompt are no turn", "desk.rs", "self.reader_was_last |= self.stretch(r) == Stretch::Head;", "self.reader_was_last = true;"),
    ("those who wait and those who read take turns", "policy.rs", "self.reader_was_last && !second", "!second"),
    ("in parts for a minute after company", "policy.rs", "now.0 - at.0 <= self.settings.company_us", "now.0 - at.0 <= self.settings.company_us - 500_000"),
    ("fewer chunks in the lanes than stages", "lanes.rs", "sum::<usize>() < self.0.len()", "sum::<usize>() + 1 < self.0.len()"),
    ("one landing place between two boards", "lanes.rs", "wanted.min(of - u8::from(taken[stage]))", "wanted.min(of)"),
    ("the last hop takes two parts", "deepseek_v41.rs", "lag: vec![1, 2]", "lag: vec![1, 1]"),
    ("the first stage that works answers a part", "desk.rs", "first.unwrap_or(work.len() - 1)", "(work.len() - 1)"),
    ("reads of one length are lined up", "policy.rs", "if chunks == Chunks::Whole { self.lineup() } else { Lineup::None }", "Lineup::None"),
    ("one that comes near their end is let in", "lineup.rs", "return if begun { Lineup::LetIn } else { Lineup::LongestFirst };", "return Lineup::None;"),
    ("only answers of 64 words or more", "lineup.rs", "const LONG_ANSWER: u32 = 64;", "const LONG_ANSWER: u32 = 20;"),
    ("only what came within a second", "lineup.rs", "const TOGETHER_US: u64 = 1_000_000;", "const TOGETHER_US: u64 = 5_000_000;"),
    ("four or more long reads", "lineup.rs", "&& self.many_long()", "&& false"),
    ("not again after a crowd", "lineup.rs", "if self.crowd().is_empty() {", "if true {"),
    ("a chat awaits the slot it goes on in", "policy.rs", "w.chat.ask.alone || !self.awaits_a_slot(&w.chat)", "true"),
    ("alone means alone", "policy.rs", "&& !alone_runs && (empty || !alone_is_next)", ""),
    ("the slot given back longest ago", "policy.rs", "Holds::Kept { since, .. } = slot.holds { since }", "Holds::Kept { .. } = slot.holds { 1 }"),
    ("a slot stays with a chunk in the lanes", "desk.rs", "if self.lanes.holds(chat) {", "if false {"),
    ("never past the longest chat", "desk.rs", ".min(end - r.done.0)", ""),
    ("124 rows back at most", "deepseek_v41.rs", "RING - WINDOW - 5", "RING - WINDOW - 30"),
    ("one step of 16 is read again", "deepseek_v41.rs", ".checked_sub(STEP)?", ".checked_sub(0)?"),
    ("the copy from the end of the last prompt", "deepseek_v41.rs", ".filter(|copy| words.starts_with(&copy.prompt))?", ".filter(|_| false)?"),
    ("the copy goes when a chat starts before its end", "deepseek_v41.rs", ".filter(|copy| at >= copy.ring.end)", ""),
    ("the ring behind a skipped chunk", "deepseek_v41.rs", "            from = from.max(to.0 + CONE);\n", ""),
    ("skipped only 3,072 rows before the end", "deepseek_v41.rs", "to + TAIL <= r.end.0;", "to + TAIL < r.end.0;"),
    ("places 1 to 4 and every eighth are saved", "deepseek_v41.rs", "(chunks <= 4 || chunks.is_multiple_of(8))", "chunks <= 4"),
    ("only from a start that others share", "deepseek_v41.rs", "skipped && r.from_edge && ", "skipped && "),
    ("parts of 30 ms", "deepseek_v41.rs", "const PART_MS: f64 = 30.0;", "const PART_MS: f64 = 30.5;"),
    ("fewer than 64 rows never stand alone", "deepseek_v41.rs", "if rows < GRAIN && left > rows { rows + size } else { rows }", "rows"),
]
WALK = [  # the same for the walk (src/walk.rs), with the cast that shows it, and for tests/streams.rs
    ("today's rule: the chunks that end a prompt are a turn", "35", "desk.rs", "self.reader_was_last |= self.stretch(r) == Stretch::Head;", "self.reader_was_last = true;"),
    ("today's rule: the chunks that end a prompt are a turn", "streams", "desk.rs", "self.reader_was_last |= self.stretch(r) == Stretch::Head;", "self.reader_was_last = true;"),
    ("today's rule: who wants to be alone goes first", "9", "policy.rs", "self.waiting.iter().find(|w|", "self.waiting.iter().filter(|w| w.chat.ask.alone).chain(&self.waiting).find(|w|"),
    ("a writer is owed a round after every part", "0", "desk.rs", "                self.owed.extend(self.running.iter().map(|r| r.chat.no).filter(|chat| self.had.contains(chat)));\n                self.had.clear();\n", ""),
    ("a slot stays with a chunk in the lanes", "0", "desk.rs", "if self.lanes.holds(chat) {", "if false {"),
    ("chunks in the lanes go on when nobody writes", "0", "policy.rs", "if self.flight.len() >= self.stages() { Turn::Wait } else { self.next_part(parts) }", "if self.flight.len() >= self.stages() || self.running.is_empty() { Turn::Wait } else { self.next_part(parts) }"),
]


PAGES = [
    ("publish before both ranks", "store.rs", "if !m.heard.iter().all(|b| *b)", "if false", "every_transfer_event"),
    ("save without pin", "store.rs", "self.shelves[k].pin(no);\n                let block", "let block", "every_transfer_event"),
    ("refuse seven successes", "copies.rs", "if right < ORDINARY", "if right <= ORDINARY", "a_good_card_displaces_bad_copies_and_wide_requires_evidence"),
    ("six word threshold", "copies.rs", "if same < KEY {", "if same < KEY + 1 {", "require_the_entire_continuation_and_prefer_length_then_recency"),
    ("missing window", "pages.rs", "        hit\n    }", "        if hit.window_end == Pos::ZERO { hit.at = Pos(last.min(hit.common.0).saturating_sub(self.back)); } hit\n    }", "every_small_batch"),
    ("reference count", "pages.rs", "c.users += 1;", "c.users += 2;", "every_small_batch"),
    ("window edge", "pages.rs", "while line.first < low {", "while line.first + 1 < low {", "every_small_batch"),
    ("shared producer", "pages.rs", "line.read_only = line.read_only.max(r.done);", "", "every_small_batch"),
    ("reader progress", "pages.rs", "book.through = r.done;", "if !r.reads() { book.through = r.done; }", "every_small_batch"),
    ("oldest page", "pages.rs", "self.idle.pop_first()", "self.idle.pop_last()", "pages_survive_slot_reuse_and_the_oldest_idle_page_goes_first"),
    ("window priority", "windows.rs", "if starts && page.place {", "if starts && !page.place {", "the_middle_of_a_text_goes_before_any_end"),
    ("a place keeps its window", "windows.rs", "self.back - 1);", "self.back / 2);", "the_middle_of_a_text_goes_before_any_end"),
    ("admission", "pages.rs", "prompt.0.saturating_add(ahead.0)", "u32::MAX", "omitted_limit_reserves_only_the_prompt_and_1024_rows"),
    ("oldest survivor", "desk.rs", "self.end(at);\n        if let Some(index)", "self.end(0);\n        if let Some(index)", "every_small_batch"),
    ("delivery length", "desk.rs", "q.most.0 -= answer.len() as u32;", "", "the_newest_writer_resumes_at_the_next_word_before_a_later_arrival"),
    ("window capacity", "pages.rs", "capacity.saturating_sub(back).saturating_sub(PAGE - 1).max(1)", "u32::MAX", "a_longer_resumed_prompt_still_fits_a_narrow_window"),
    ("window width", "pages.rs", "desk.writer_width(n).0", "plan.max_write().0", "the_whole_write_pass_is_not_charged_to_each_window"),
    ("tree order", "desk.rs", "d.words.truncate(keep);", "d.words.reverse(); d.words.truncate(keep);", "the_next_turn_contains_the_accepted_tree_path_only"),
    ("writer turn", "batching.rs", " && !self.reader_was_last;", ";", "a_change_in_draft_width_cannot_put_two_reads_before_the_same_writer"),
]


def changed(scratch, file, old, new):
    """A copy of the desk in which this text is replaced."""
    # The desk inherits its package and dependencies from this workspace.
    root = Path(tempfile.mkdtemp(dir=scratch))
    shutil.copy(DESK.parents[1] / "Cargo.toml", root)
    place = root / "crates/desk"
    shutil.copytree(DESK, place, ignore=shutil.ignore_patterns("*.py", "*.md", "target"))
    for other in DESK.parent.iterdir():
        if other != DESK: (place.parent / other.name).symlink_to(other, target_is_directory=True)
    text = (place / "src" / file).read_text()
    if text.count(old) != 1: sys.exit(f"{file}: {old!r} stands there {text.count(old)} times")
    (place / "src" / file).write_text(text.replace(old, new))
    return place


def cargo(scratch, place, *what, behind=(), **more):
    env = {**os.environ, "CARGO_TARGET_DIR": str(scratch / "changed-target"), "CARGO_RESOLVER_LOCKFILE_PATH": str(place.parents[1] / "Cargo.lock"), **more}
    try:
        return subprocess.run(["cargo", *what, "--offline", "-j", "2", *behind], cwd=place, env=env, capture_output=True, text=True)
    finally:
        shutil.rmtree(place.parents[1])


def pages(scratch):
    for rule, file, old, new, test in PAGES:
        target = ["--lib"] if file in ("store.rs", "copies.rs") or test == "every_small_batch" else ["--test", "together"]
        done = cargo(scratch, changed(scratch, file, old, new), "test", *target, test)
        if done.returncode != 101 or not any(line.startswith("test ") and line.endswith(test + " ... FAILED") for line in done.stdout.splitlines()):
            sys.exit(f"{rule}: expected {test} to catch the fault\n{done.stdout}\n{done.stderr}")
        print(f"{rule} caught by {test}", flush=True)


def windows(scratch):
    edit, = (fields[1:4] for fields in PAGES if fields[0] == "window priority")
    done = cargo(scratch, changed(scratch, *edit), "run", "--release", "--example", "desk-sim")
    if done.returncode:
        sys.exit(done.stderr)
    print("\n".join(row for row in done.stdout.splitlines() if row.startswith("window pages")))


def build(scratch):
    for number, (_, *edit) in enumerate(CHANGED):
        done = cargo(scratch, changed(scratch, *edit), "build")
        if done.returncode: sys.exit(f"{edit}\n{done.stderr}")
        shutil.copy(scratch / "changed-target/debug/desk-lines", scratch / f"changed-{number}")
    print(f"{len(CHANGED)} changed desks built")


def walk(scratch):
    missed = 0
    for rule, test, *edit in WALK:
        place = changed(scratch, *edit)
        if test == "streams": done = cargo(scratch, place, "test", "--test", test)
        else: done = cargo(scratch, place, "test", "--lib", "the_whole_walk", behind=("--", "--ignored"), CAST=test)
        missed += "1 failed" not in done.stdout
        found = next((line for line in done.stdout.splitlines() if any(sign in line for sign in ("can wait for good", "stood still", "no way on", "a slot is", "a chunk"))), "NOT NOTICED")
        print(f"{rule:55s} {found[:140]}", flush=True)
    return missed


def run(scratch, first, every):
    import courses, lockstep, situations
    missed = 0
    for number in range(first, len(CHANGED), every):
        desk, seen, caught = lockstep.Desk(scratch / f"changed-{number}"), Counter(), None
        todo = [courses.course(seed) for seed in range(60)] + situations.situations()
        for played, course in enumerate(todo, 1):
            try: lockstep.Lockstep(desk, course, seen).run()
            except (lockstep.Different, BrokenPipeError) as d:  # a desk that finds its own mistake ends, and the pipe breaks
                caught = f"after {played:3d}, in {course.kind} {course.seed}: {str(d).splitlines()[-1][:110]}"
                break
        missed += caught is None
        print(f"{CHANGED[number][0]:50s} {caught or 'NOT NOTICED'}", flush=True)
    return missed


if __name__ == "__main__":
    scratch, what = Path(sys.argv[1]).resolve(), sys.argv[2]
    if what == "pages": pages(scratch)
    if what == "windows": windows(scratch)
    if what == "build": build(scratch)
    if what == "run": sys.exit(1 if run(scratch, *map(int, sys.argv[3:])) else 0)
    if what == "walk": sys.exit(1 if walk(scratch) else 0)
