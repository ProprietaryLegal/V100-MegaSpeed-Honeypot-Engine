"""The situations of today's own tests of the scheduler, as courses, and one that no test had. Where a test has its times from a bed of its own, the moment that matters is found here by trying several."""
from courses import SECOND, Course, Turn

READ, CHUNK = 127642, 4092  # the measured report length, and one step
MS = 1000


def at_once(name, *asked):
    """Chats that ask once: (milliseconds, words of the prompt, words of the answer)."""
    return Course(name, "situation", 8, [[Turn(at * MS, prompt, most)] for at, prompt, most in asked])


def situations():
    s = []
    say = lambda name, *asked: s.append(at_once(name, *asked))
    mixed = lambda k, rounds: [(0, 16, rounds)] * (k - 1) + [(400, READ, 1)]
    # Writers beside a long read, reads together, a short question between
    for k in (2, 3, 4):
        for rounds in (266, 1020): say(f"{k - 1} write {rounds}, one reads", *mixed(k, rounds))
    for k in (2, 3): say(f"{k - 1} write, one reads, a question at 5.5 s", *mixed(k, 266), (5500, 877, 54))
    for k in (1, 2, 3, 4):
        say(f"{k} reports for one word", *[(0, READ, 1)] * k)
        say(f"{k} short ones", *[(0, 16, 205)] * k)
        say(f"{k - 1} reports and a question", *[(0, READ, 1)] * (k - 1), (400, 877, 54))
    for k in (4, 5, 6, 7, 8): say(f"{k} equal reports", *[(0, READ, 205)] * k)
    say("eight reports, each a step shorter", *[(0, READ - CHUNK * i, 205) for i in range(8)])
    say("four reports, one half as long", (0, READ // 2, 205), *[(0, READ, 205)] * 3)
    say("eight short ones", *[(0, 16, 205)] * 8)
    say("ten chats for eight slots", *[(0, READ // 4, 205)] * 10)
    say("up to the longest chat", (0, 524288 - 205, 1000))
    for sizes in ((95825, 112500, 94935, 97809), (93629, 97923, 99811, 98170, 108902, 96481, 95583, 95639)): say(f"{len(sizes)} real reports", *[(0, n, 205) for n in sizes])
    for t in (3000, 55000): say(f"four reports, a question at {t} ms", *[(0, READ, 205)] * 4, (t, 877, 54))
    for order in ((0, 400), (400, 0)):
        for prompt in (4 * CHUNK, READ): say(f"two write, {prompt} words read, {order}", (order[0], 16, 266), (order[0], 16, 266), (order[1], prompt, 266))
    # Two to four reads of one length
    for n in (8192, 16384, 32768, 65536, 131072):
        for k in (2, 3, 4): say(f"{k} times {n}", *[(0, n, 86)] * k)
    for n in (8192, 32768): say(f"three times {n}, short answers", *[(0, n, 24)] * 3)
    for k in (5, 8): say(f"{k} times 32768", *[(0, 32768, 86)] * k)
    for n in (32768, 131072):
        say(f"{n} and half of it", (0, n, 86), (0, n // 2, 86))
        say(f"one writes, {n} read", (0, 877, 266), (400, n, 86))
        say(f"{n} and the same 3 s later", (0, n, 86), (3000, n, 86))
    for k in (2, 3, 4):
        for delay in (1, 100, 1000, 1001): say(f"{k} times 8192, the others {delay} ms later", (0, 8192, 86), *[(delay, 8192, 86)] * (k - 1))
    for n in (8192, 32768, 127642):
        for delay in (5, 100, 400): say(f"three times {n}, {delay} ms apart", *[(delay * i, n, 86) for i in range(3)])
        for at in (3000, 5500): say(f"three times {n}, a question at {at} ms", *[(0, n, 86)] * 3, (at, 877, 54))
    # a late one while the readers are about to answer: every 400 ms over their last steps
    for n, k, first, last in ((32768, 2, 5200, 7600), (32768, 3, 8000, 11200), (32768, 4, 11200, 14800), (8192, 4, 1200, 4400)):
        for at in range(first, last, 400):
            for late in (877, 4181, 32768): say(f"{k} times {n}, {late} words at {at} ms", *[(0, n, 86)] * k, (at, late, 86))
    for before in (8192, 32768, READ):  # it goes on with a chat the server knows
        for at in (6000, 9000, 10000): s.append(Course(f"three times 32768, a chat of {before} goes on at {at} ms", "situation", 8, [[Turn(80 * SECOND, 32768, 86)] for _ in range(3)] + [[Turn(0, before, 1), Turn(80 * SECOND - before * 130 + at * MS, 877, 86)]]))
    # A read cut into slices
    for after in (30, 59, 60, 61): s.append(Course(f"alone again {after} s after company", "situation", 8, [[Turn(0, 100, 5), Turn(after * SECOND - 20 * MS, 20000, 20), Turn(0, 9000, 5)], [Turn(0, 100, 5)]]))
    for leaves in (100, 300, 700, 1200):  # it goes on where it was stopped while a chunk is in the lanes
        for more in (0, 50, 5000): s.append(Course(f"stopped after {leaves} ms, asked again with {more} more", "situation", 3, [[Turn(200 * MS, 24000, 50, leaves=leaves * MS), Turn(0, more, 50)], [Turn(0, 50, 300)]]))
    for own in (0, 7, 300):  # the same text asked twice
        for later in (0, 100, 2000): s.append(Course(f"one text twice, {later} ms apart, {own} words of their own", "situation", 8, [[Turn(later * MS * k + 100 * MS, own, 30, common=9000)] for k in range(2)] + [[Turn(0, 50, 200)]]))
    # A prompt that ends soon after the end of the last one, whose answer was short or long
    for answer in (40, 200):
        for more in (1, 5, 11, 12, 28, 40): s.append(Course(f"340 words, {answer} words of answer, then the question and {more} more", "situation", 2, [[Turn(0, 340, answer), Turn(1000, more, 9, keep=340)]]))
    # A ring stopped behind its first, skipped chunk; then the question before that, changed
    for own in (3172, 3300, 7000): s.append(Course(f"stopped behind a chunk of {own - 3072} rows, then the question before", "situation", 2, [[Turn(0, 1000, 5), Turn(1000, own, 5, leaves=60 * MS), Turn(20 * MS, 50, 5, keep=1000)], [Turn(0, 50, 400)]]))
    # Places saved in a long read, found by others when the slot has gone to somebody else
    for common in (4092, 8184, 9000, 24000, 40000):
        for slots in (1, 2): s.append(Course(f"{common} words in common, {slots} slots", "situation", slots, [[Turn(20 * SECOND * k, own, 5, common=common)] for k, own in enumerate((3500, 5000, 877, 12000))]))
    # A long read while two clients send middle-sized prompts one after the other.
    for words in (3000, 7164):
        for answer in (1, 10): s.append(Course(f"one reads, two clients send {words} words ten times for {answer}", "situation", 8, [[Turn(0, 70000, 5)]] + [[Turn(1000 + k, words, answer)] + [Turn(0, words, answer, keep=0)] * 9 for k in range(2)]))
    return s
