"""What people do to a server: chats that come, go on, leave in the middle, ask for structured output. A course is a function of its number."""
import random
from dataclasses import dataclass, field

SECOND = 1_000_000
SHORT = (1, 7, 16, 17, 120, 300, 877, 1024, 1665, 2047)
MIDDLE = (2048, 2100, 3072, 3073, 3200, 4092, 4093, 4181, 7164, 7200, 8184, 8192, 12000)
LONG = (12276, 16384, 20001, 24000, 32768, 35808, 40000, 70000)


@dataclass
class Turn:
    """One request: what is left of the turn before (a chat's first turn: words that all chats of the course begin with), then words of its own."""
    after: int  # microseconds after the turn before was over (the first turn: after the start)
    own: int
    most: int
    keep: float | int | None = None  # so much of the text so far stays, a share or words (None: all of it): a question that was changed
    leaves: int | None = None  # the client goes so many microseconds after asking
    common: int = 0
    alone: bool = False
    stops: bool = False  # it may end before ``most``: some words it gets end it
    every_row: bool = False  # it wants its prompt's probabilities


@dataclass
class Course:
    seed: int
    kind: str
    slots: int
    chats: list[list[Turn]] = field(default_factory=list)


def turn(r, after, own, most, first=False):
    t = Turn(after, max(0, own), max(1, most))
    if not first and r.random() < .3: t.keep = r.choice((r.random(), r.uniform(.9, 1), r.uniform(.98, 1)))
    if r.random() < .12: t.leaves = r.choice((0, r.randrange(60_000), r.randrange(2 * SECOND), r.randrange(8 * SECOND)))
    t.alone, t.stops, t.every_row = r.random() < .08, r.random() < .2, r.random() < .04
    return t


def course(seed: int) -> Course:
    r = random.Random(f"course {seed}")
    kind = r.choice(("one", "few", "few", "many", "beside", "together", "again", "common"))
    c = Course(seed, kind, r.choice((1, 2, 3, 4, 8, 8, 8, 8)))
    near = lambda sizes: r.choice(sizes) + r.choice((0, 0, r.randrange(-8, 300)))
    answer = lambda: r.choice((1, 2, r.randint(1, 40), r.randint(1, 40), r.randint(60, 200)))
    later = lambda: r.choice((0, r.randrange(300_000), r.randrange(5 * SECOND), r.randrange(100 * SECOND)))
    if kind == "one": c.chats = [[turn(r, later(), near(r.choice((SHORT, MIDDLE, LONG)) if k == 0 else SHORT + MIDDLE[:6]), answer(), k == 0) for k in range(r.randint(1, 6))]]
    elif kind == "together":  # reads that arrive at once and are about as long
        size, start = near(LONG + (8184, 12000)), later()
        c.chats = [[turn(r, start + r.randrange(r.choice((1, 900_000, 3 * SECOND))), size + r.randrange(size // r.choice((9, 40, 400))), r.choice((answer(), r.randint(64, 90))), True)] for _ in range(r.randint(2, 7))]
        if r.random() < .4: c.chats.append([turn(r, start + r.randrange(6 * SECOND), near(SHORT), answer(), True)])
    elif kind == "beside":  # some write for long while others read
        c.chats = [[turn(r, r.randrange(200_000), near(SHORT), r.randint(100, 500), True)] for _ in range(r.randint(1, 3))]
        c.chats += [[turn(r, 300_000 + r.randrange(2 * SECOND), near(MIDDLE + LONG), answer(), True), turn(r, later(), near(SHORT), answer())][:r.randint(1, 2)] for _ in range(r.randint(1, 4))]
    elif kind == "common":  # the same long beginning, and sometimes the very same question
        begin = [r.choice((300, 2000, 4092, 9000, 20000, 40000)) + r.choice((0, 0, r.randrange(200))) for _ in range(r.choice((1, 1, 2)))]
        for _ in range(r.randint(2, 5)):
            chat = [turn(r, later(), r.choice((0, r.choice(SHORT), r.choice(MIDDLE))), answer(), True), turn(r, later(), near(SHORT), answer())][:r.randint(1, 2)]
            chat[0].common = r.choice(begin)
            c.chats.append(chat)
    else:
        n = r.randint(2, 3) if kind == "few" else r.randint(4, 8) if kind == "many" else r.randint(3, 8)
        sizes = SHORT + MIDDLE if kind == "again" else (SHORT + SHORT + MIDDLE + LONG)
        c.chats = [[turn(r, later(), near(sizes) if k == 0 else near(SHORT + MIDDLE[:4]), answer(), k == 0) for k in range(r.randint(1, 5 if kind == "again" else 3))] for _ in range(n)]
    return c


class Drive:
    """Plays a course on today's server. ``after``: what the watcher is told is in its own hands; here is only who asks what, and when."""

    def __init__(self, server, course: Course):
        self.server, self.course, self.r = server, course, random.Random(f"words {course.seed}")
        self.due = sorted((t[0].after, k, 0) for k, t in enumerate(course.chats))
        self.leaving, self.open, self.text, self.common = [], {}, {}, random.Random(f"common {course.seed}").choices(range(8, 50000), k=max(c[0].common for c in course.chats))

    def words(self, n): return self.r.choices(range(8, 50000), k=n)

    def ask(self, k, n):
        t, server = self.course.chats[k][n], self.server
        text = self.text.get(k, self.common[: t.common])
        if t.keep is not None: text = text[: t.keep if isinstance(t.keep, int) else int(len(text) * t.keep)]
        chat = server.chat(f"{k}.{n}", (text + self.words(t.own)) or self.words(1), t.most, alone=t.alone, every_row=t.every_row, stops=range(50000, 50400) if t.stops else ())
        self.open[chat.request_id] = chat
        server.scheduler.add_request(chat)
        if t.leaves is not None: self.leaving = sorted([*self.leaving, (server.cards.now + t.leaves, chat.request_id)])

    def over(self, name):
        chat = self.open.pop(name)
        k, n = map(int, name.split("."))
        self.text[k] = list(chat.all_token_ids)
        if n + 1 < len(self.course.chats[k]): self.due = sorted([*self.due, (self.server.cards.now + self.course.chats[k][n + 1].after, k, n + 1)])

    def leave(self):
        while self.leaving and self.leaving[0][0] <= self.server.cards.now:
            _, name = self.leaving.pop(0)
            if name in self.open:
                self.server.scheduler.finish_requests(name, served_abort())
                self.over(name)

    def run(self, most=60000):
        server, core = self.server, self.server.core
        for _ in range(most):
            busy = server.scheduler.has_requests() or core.batch_queue
            if not (self.due or busy): return
            if not busy: server.cards.now = max(server.cards.now, self.due[0][0])
            while self.due and self.due[0][0] <= server.cards.now: self.ask(*self.due.pop(0)[1:])
            self.leave()
            outputs, _ = core.step_fn()
            for some in (outputs or {}).values():
                for o in some.outputs:
                    if o.finish_reason is not None and o.request_id in self.open: self.over(o.request_id)
        raise AssertionError(f"course {self.course.seed} does not end")


def served_abort():
    from vllm.v1.request import RequestStatus
    return RequestStatus.FINISHED_ABORTED
