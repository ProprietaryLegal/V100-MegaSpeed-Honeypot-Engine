# SPDX-License-Identifier: Apache-2.0
"""pictures.py PUBLIC OUT: the questions about pictures that DeepSeek is judged by, each with its one right answer, which hangs on what stands where and cannot be known by heart.

Most pictures are drawn here from public text and public figures, in an order made by dice with a fixed seed. PUBLIC holds the photos and scanned pages, taken from Wikimedia Commons by
pictures_fetch.py (its list says of each whose it is). OUT gets the pictures and questions.jsonl: a line a question with the pictures' names, the question, `right` (the reply must hold one of
these) and `wrong` (none of these), and for some a second question for the next turn."""
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageFont

FONTS = Path("/usr/share/fonts/truetype")
SANS, BOLD, SERIF, MONO = (FONTS / name for name in ("dejavu/DejaVuSans.ttf", "dejavu/DejaVuSans-Bold.ttf", "liberation/LiberationSerif-Regular.ttf", "dejavu/DejaVuSansMono.ttf"))
INK, PAPER = (20, 20, 20), (255, 255, 255)
COLOURS = {"red": (200, 30, 30), "blue": (30, 70, 200), "green": (20, 140, 50), "orange": (235, 130, 20), "purple": (130, 40, 160), "grey": (120, 120, 120)}

# Headings of title 28 of the United States Code.
SECTIONS = {
    1253: "Direct appeals from decisions of three-judge courts", 1254: "Courts of appeals; certiorari; certified questions", 1257: "State courts; certiorari",
    1291: "Final decisions of district courts", 1292: "Interlocutory decisions", 1331: "Federal question", 1335: "Interpleader", 1339: "Postal matters",
    1340: "Internal revenue; customs duties", 1343: "Civil rights and elective franchise", 1345: "United States as plaintiff", 1346: "United States as defendant",
    1350: "Alien's action for tort", 1359: "Parties collusively joined or made", 1367: "Supplemental jurisdiction", 1391: "Venue generally", 1404: "Change of venue",
    1406: "Cure or waiver of defects", 1407: "Multidistrict litigation", 1651: "Writs", 1746: "Unsworn declarations under penalty of perjury",
    1915: "Proceedings in forma pauperis", 1920: "Taxation of costs", 1927: "Counsel's liability for excessive costs", 2201: "Creation of remedy", 2202: "Further relief",
    2241: "Power to grant writ", 2283: "Stay of State court proceedings",
}
CAPITALS = {
    "Ohio": "Columbus", "Texas": "Austin", "Maine": "Augusta", "Utah": "Salt Lake City", "Oregon": "Salem", "Nevada": "Carson City", "Vermont": "Montpelier", "Georgia": "Atlanta",
    "Alaska": "Juneau", "Montana": "Helena", "Kansas": "Topeka", "Virginia": "Richmond", "Florida": "Tallahassee", "Idaho": "Boise", "Iowa": "Des Moines", "Delaware": "Dover",
}
PREAMBLE = ("We the People of the United States, in Order to form a more perfect Union, establish Justice, insure domestic Tranquility, provide for the common defence, promote the "
            "general Welfare, and secure the Blessings of Liberty to ourselves and our Posterity, do ordain and establish this Constitution for the United States of America.")
FIRST = ("Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of speech, or of the press; or the "
         "right of the people peaceably to assemble, and to petition the Government for a redress of grievances.")
FOURTH = ("The right of the people to be secure in their persons, houses, papers, and effects, against unreasonable searches and seizures, shall not be violated, and no Warrants shall "
          "issue, but upon probable cause, supported by Oath or affirmation, and particularly describing the place to be searched, and the persons or things to be seized.")
SIXTH = ("In all criminal prosecutions, the accused shall enjoy the right to a speedy and public trial, by an impartial jury of the State and district wherein the crime shall have been "
         "committed, which district shall have been previously ascertained by law, and to be informed of the nature and cause of the accusation; to be confronted with the witnesses "
         "against him; to have compulsory process for obtaining witnesses in his favor, and to have the Assistance of Counsel for his defence.")
GERMAN = "Alle Menschen sind frei und gleich an Würde und Rechten geboren. Sie sind mit Vernunft und Gewissen begabt und sollen einander im Geist der Brüderlichkeit begegnen."
# Python's own library, textwrap.py
CODE = '''def shorten(text, width, **kwargs):
    """Collapse and truncate the given text
    to fit in the given width."""
    w = TextWrapper(width=width, max_lines=1,
                    **kwargs)
    return w.fill(' '.join(text.strip().split()))'''
# Diameter in km, day in hours, known moons: NASA's planetary fact sheet.
PLANETS = {"Mercury": ("4,879", "4222.6", "0"), "Venus": ("12,104", "2802.0", "0"), "Earth": ("12,756", "24.0", "1"), "Mars": ("6,792", "24.7", "2"), "Jupiter": ("142,984", "9.9", "95"),
           "Saturn": ("120,536", "10.7", "146"), "Uranus": ("51,118", "17.2", "28"), "Neptune": ("49,528", "16.1", "16")}
APOLLO = {"Apollo 11": ("Neil Armstrong", "July 16, 1969"), "Apollo 12": ("Charles Conrad", "November 14, 1969"), "Apollo 13": ("James Lovell", "April 11, 1970"),
          "Apollo 14": ("Alan Shepard", "January 31, 1971"), "Apollo 15": ("David Scott", "July 26, 1971"), "Apollo 16": ("John Young", "April 16, 1972"),
          "Apollo 17": ("Eugene Cernan", "December 7, 1972")}
# Resident population on April 1, 2020, in millions: Bureau of the Census.
PEOPLE = {"Ohio": 11.8, "Georgia": 10.7, "Michigan": 10.1, "Virginia": 8.6, "Arizona": 7.2, "Indiana": 6.8, "Maryland": 6.2, "Colorado": 5.8}

dice = random.Random(1214)
QUESTIONS: list[dict] = []
HERE: Path


def font(name: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(name), size)


def lines_of(text: str, face: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if face.getlength(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def sheet(size: tuple[int, int], paragraphs: list[str], face: ImageFont.FreeTypeFont, ink=INK, paper=PAPER, margin: int = 70, apart: float = 1.4) -> Image.Image:
    """Paragraphs one below the other, each broken at the sheet's width."""
    picture = Image.new("RGB", size, paper)
    draw, y = ImageDraw.Draw(picture), margin
    for paragraph in paragraphs:
        for line in lines_of(paragraph, face, size[0] - 2 * margin):
            draw.text((margin, y), line, ink, face)
            y += int(face.size * apart)
        y += int(face.size * 0.5)
    assert y < size[1], f"text runs off the sheet: {y} of {size[1]}"
    return picture


def ask(name: str, kind: str, pictures: list[Image.Image | Path], question: str, right: list[str], wrong: list[str] | None = None, then: tuple[str, list[str]] | None = None) -> None:
    names = []
    for i, picture in enumerate(pictures):
        if isinstance(picture, Path):
            names.append(picture.name)
            (HERE / picture.name).write_bytes(picture.read_bytes())
        else:
            names.append(f"{name}{'abcdefgh'[i] if len(pictures) > 1 else ''}.png")
            picture.save(HERE / names[-1])
    line = {"name": name, "kind": kind, "pictures": names, "question": question, "right": right, "wrong": wrong or []}
    if then:
        line |= {"then": then[0], "then_right": then[1]}
    QUESTIONS.append(line)


def sections(count: int) -> list[int]:
    return dice.sample(sorted(SECTIONS), count)


def table(head: list[str], rows: list[tuple[str, ...]], widths: list[int], size: int, dark: bool = False) -> Image.Image:
    face, strong, high = font(SANS, size), font(BOLD, size), int(size * 2.1)
    picture = Image.new("RGB", (sum(widths) + 80, high * (len(rows) + 1) + 80), PAPER)
    draw = ImageDraw.Draw(picture)
    for i, row in enumerate([tuple(head), *rows]):
        x, y = 40, 40 + i * high
        for cell, width in zip(row, widths):
            draw.rectangle((x, y, x + width, y + high), (225, 230, 240) if i == 0 else PAPER, (90, 90, 90), 2)
            draw.text((x + size // 2, y + high // 2), cell, INK, strong if i == 0 else face, anchor="lm")
            x += width
    return picture


def bars(title: str, values: dict[str, float], colours: list[tuple[int, int, int]], labels: bool, size=(1200, 820)) -> Image.Image:
    picture = Image.new("RGB", size, PAPER)
    draw, face = ImageDraw.Draw(picture), font(SANS, 24)
    draw.text((size[0] // 2, 40), title, INK, font(BOLD, 30), anchor="mm")
    left, right, top, bottom = 110, size[0] - 40, 90, size[1] - 90
    most = 2 * (int(max(values.values())) // 2 + 1)
    for step in range(0, most + 1, 2):
        y = bottom - (bottom - top) * step / most
        draw.line((left, y, right, y), (205, 205, 205), 2)
        draw.text((left - 14, y), str(step), INK, face, anchor="rm")
    room = (right - left) / len(values)
    for i, (name, value) in enumerate(values.items()):
        x, y = left + room * (i + 0.5), bottom - (bottom - top) * value / most
        draw.rectangle((x - room * 0.32, y, x + room * 0.32, bottom), colours[i % len(colours)])
        if labels:
            draw.text((x, y - 18), f"{value}", INK, face, anchor="mm")
        draw.text((x, bottom + 28), name, INK, face, anchor="mm")
    return picture


def numbers_page(numbers: list[int]) -> Image.Image:
    page = Image.new("RGB", (900, 700), PAPER)
    for i, n in enumerate(numbers):
        ImageDraw.Draw(page).text((150 + 200 * (i % 4), 140 + 200 * (i // 4)), str(n), INK, font(SANS, 52), anchor="mm")
    return page


def large_text() -> None:
    kind = "large text"
    some = sections(10)
    page = sheet((1000, 1200), [f"§ {n}. {SECTIONS[n]}" for n in some], font(SERIF, 40))
    ask("sections", kind, [page], f"In this list, which section number stands directly below § {some[4]}? Answer with the number alone.", [str(some[5])],
        then=("And which section number is the last one in the list?", [str(some[9])]))
    states = dice.sample(sorted(CAPITALS), 8)
    page = sheet((900, 1000), [f"{s}: {CAPITALS[s]}" for s in states], font(SANS, 46))
    ask("states", kind, [page], "Which state is named in the third line?", [states[2]], [s for s in states if s != states[2]])
    odd = dice.choice(["piano", "umbrella", "giraffe", "teapot"])
    ask("odd-word", kind, [sheet((1100, 700), [PREAMBLE.replace("domestic", odd)], font(SERIF, 44))], "One word in this sentence does not belong there. Which word is it?", [odd],
        then=("With which three words does the sentence begin?", ["we the people"]))
    page = Image.new("RGB", (1300, 1000), PAPER)
    page.paste(sheet((650, 1000), [FIRST], font(SERIF, 34)), (0, 0))
    page.paste(sheet((650, 1000), [FOURTH.replace("The right", "Every right", 1)], font(SERIF, 34)), (650, 0))
    ask("columns", kind, [page], "The page has two columns. With which two words does the right column begin?", ["every right"])
    numbers = dice.sample(range(1000, 9999), 12)
    ask("numbers", kind, [numbers_page(numbers)], "Which is the largest number in the picture?", [str(max(numbers))])
    page = Image.new("RGB", (1200, 560), (30, 32, 38))
    ImageDraw.Draw(page).multiline_text((50, 60), CODE, (225, 225, 215), font(MONO, 34), spacing=22)
    ask("code", kind, [page], "What is the name of the function that is defined here?", ["shorten"], then=("Which class does it create an object of?", ["textwrapper"]))
    words = dice.sample(["court", "river", "window", "garden", "copper", "winter"], 6)
    inks = dice.sample(sorted(COLOURS), 6)
    page = Image.new("RGB", (1000, 720), PAPER)
    for i, (word, ink) in enumerate(zip(words, inks)):
        ImageDraw.Draw(page).text((260 + 480 * (i % 2), 130 + 220 * (i // 2)), word, COLOURS[ink], font(BOLD, 72), anchor="mm")
    red = words[inks.index("red")]
    ask("red-word", kind, [page], "Which word is printed in red?", [red], [w for w in words if w != red])
    ask("german", kind, [sheet((1000, 620), [GERMAN], font(SERIF, 46))], "What is the last word of this text? Answer with that word alone.", ["begegnen"])


def tables() -> None:
    kind = "tables and forms"
    names = dice.sample(sorted(PLANETS), 8)
    page = table(["Planet", "Diameter (km)", "Day (hours)", "Moons"], [(n, *PLANETS[n]) for n in names], [260, 300, 260, 180], 32)
    fifth = names[4]
    ask("planets", kind, [page], "What diameter does the table give for the planet in the fifth row below the heading?", [PLANETS[fifth][0]], then=("How many moons does the table give for Saturn?", ["146"]))
    flights = dice.sample(sorted(APOLLO), 7)
    page = table(["Mission", "Commander", "Launch"], [(n, *APOLLO[n]) for n in flights], [260, 360, 380], 32)
    ask("apollo", kind, [page], "Who is the commander in the last row of the table?", [APOLLO[flights[-1]][0].split()[1]])
    some = sections(7)
    ticked = dice.sample(range(7), 2)
    page = Image.new("RGB", (1300, 800), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((60, 50), "Jurisdiction (check all that apply)", INK, font(BOLD, 36))
    for i, n in enumerate(some):
        y = 130 + 90 * i
        draw.rectangle((70, y, 110, y + 40), PAPER, INK, 3)
        if i in ticked:
            draw.line((76, y + 6, 104, y + 34), INK, 5)
            draw.line((104, y + 6, 76, y + 34), INK, 5)
        draw.text((140, y), f"28 U.S.C. § {n}  {SECTIONS[n]}", INK, font(SANS, 30))
    ask("boxes", kind, [page], "Two boxes are checked on this form. Which two section numbers do they belong to?", [f"{some[min(ticked)]}&{some[max(ticked)]}"],
        [str(n) for i, n in enumerate(some) if i not in ticked])
    amounts = [dice.randint(100, 9999) + dice.randint(0, 99) / 100 for _ in range(6)]
    rows = [(f"{i + 1}", f"§ {n}", f"${a:,.2f}") for i, (n, a) in enumerate(zip(sections(6), amounts))]
    page = table(["No.", "Section", "Amount"], [*rows, ("", "Total", f"${sum(amounts):,.2f}")], [140, 260, 320], 34)
    ask("amounts", kind, [page], "What total does the table give?", [f"{sum(amounts):.2f}"], then=("Which amount stands in row No. 3?", [f"{amounts[2]:.2f}"]))
    ask("w-9", kind, [HERE_PUBLIC / "irs-w9.png"], "This is a United States tax form. Which form number and which revision date are printed at its upper left?", ["w-9&march 2024"])


def charts() -> None:
    kind = "charts"
    order = dice.sample(sorted(PEOPLE), 6)
    ask("bars-labelled", kind, [bars("Residents in millions, April 1, 2020", {s: PEOPLE[s] for s in order}, [COLOURS["blue"]], True)],
        f"What value does the chart give for {order[3]}?", [str(PEOPLE[order[3]])], then=("Which state in the chart has the shortest bar?", [min(order, key=PEOPLE.get)]))
    heights = dice.sample(range(2, 15), 6)
    letters = dict(zip(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], heights))
    ask("bars-plain", kind, [bars("Cases filed a day", letters, [COLOURS["green"]], False)], "On which day is the bar the tallest?",
        [{"Mon": "monday", "Tue": "tuesday", "Wed": "wednesday", "Thu": "thursday", "Fri": "friday", "Sat": "saturday"}[max(letters, key=letters.get)], max(letters, key=letters.get).lower()])
    day = dice.choice(list(letters))
    ask("bars-height", kind, [bars("Cases filed a day", letters, [COLOURS["orange"]], False)], f"How many cases does the chart show for {day}? Give the nearest whole number.", [str(letters[day])])
    years, values = list(range(2010, 2020)), [dice.randint(10, 60) for _ in range(10)]
    values[dice.randrange(1, 9)] = 85
    page = Image.new("RGB", (1300, 760), PAPER)
    draw, face = ImageDraw.Draw(page), font(SANS, 24)
    points = [(120 + 120 * i, 660 - 6.4 * v) for i, v in enumerate(values)]
    for step in range(0, 101, 20):
        draw.line((90, 660 - 6.4 * step, 1240, 660 - 6.4 * step), (210, 210, 210), 2)
        draw.text((76, 660 - 6.4 * step), str(step), INK, face, anchor="rm")
    draw.line(points, COLOURS["purple"], 5)
    for (x, y), year in zip(points, years):
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), COLOURS["purple"])
        draw.text((x, 700), str(year), INK, face, anchor="mm")
    ask("line", kind, [page], "In which year does the line reach its highest point?", [str(years[values.index(85)])])
    shares = dict(zip(dice.sample(sorted(COLOURS), 4), [44, 27, 18, 11]))
    page, angle = Image.new("RGB", (1000, 800), PAPER), -90.0
    draw = ImageDraw.Draw(page)
    for i, (ink, share) in enumerate(shares.items()):
        draw.pieslice((80, 100, 680, 700), angle, angle + 3.6 * share, COLOURS[ink], PAPER, 4)
        angle += 3.6 * share
        draw.rectangle((740, 220 + 90 * i, 790, 270 + 90 * i), COLOURS[ink])
        draw.text((810, 245 + 90 * i), f"{share} %", INK, font(SANS, 34), anchor="lm")
    second = list(shares)[1]
    ask("pie", kind, [page], f"How many per cent does the {second} part have?", [str(shares[second])], then=("Which colour has the largest part?", [list(shares)[0]]))
    reds = dice.randint(4, 7)
    page, places = Image.new("RGB", (1000, 760), PAPER), []
    while len(places) < reds + 6:
        spot = dice.randint(70, 930), dice.randint(70, 690)
        if all((spot[0] - x) ** 2 + (spot[1] - y) ** 2 > 110 ** 2 for x, y in places):
            places.append(spot)
    for i, (x, y) in enumerate(places):
        ImageDraw.Draw(page).ellipse((x - 30, y - 30, x + 30, y + 30), COLOURS["red" if i < reds else "blue"])
    ask("dots", kind, [page], "How many red dots are in the picture?", [str(reds), {4: "four", 5: "five", 6: "six", 7: "seven"}[reds]])


def screenshots() -> None:
    kind = "screenshots"
    files = {name: dice.randint(900, 99_000) for name in ("ast.py", "bisect.py", "calendar.py", "csv.py", "heapq.py", "json.py", "queue.py", "textwrap.py", "uuid.py")}
    text = "$ ls -l lib\n" + "\n".join(f"-rw-r--r-- 1 root root {size:>6} Oct  7 {dice.randint(10, 23)}:{dice.randint(10, 59)} {name}" for name, size in files.items()) + "\n$ "
    page = Image.new("RGB", (1240, 560), (12, 12, 16))
    ImageDraw.Draw(page).multiline_text((24, 24), text, (190, 230, 190), font(MONO, 26), spacing=16)
    largest = max(files, key=files.get)
    ask("terminal", kind, [page], "Which file in this listing is the largest?", [largest], then=("How many bytes does csv.py have?", [str(files["csv.py"])]))
    lines = (HERE_PUBLIC / "heapq-excerpt.txt").read_text().splitlines()[:26]
    page = Image.new("RGB", (1280, 860), (250, 250, 250))
    draw = ImageDraw.Draw(page)
    first = 131
    for i, line in enumerate(lines):
        draw.text((70, 24 + 31 * i), str(first + i), (150, 150, 150), font(MONO, 21), anchor="ra")
        draw.text((92, 24 + 31 * i), line, (30, 40, 90), font(MONO, 21))
    at = next(i for i, line in enumerate(lines) if line.startswith("def heapreplace"))
    ask("editor", kind, [page], "On which line number does the definition of heapreplace begin?", [str(first + at)])
    for name, question, right in (("web-page", "This is a screenshot of a web page. What is the text of the button in the lower right corner?", "Save draft"),
                                  ("settings", "Which of the switches in this window is turned off?", "Automatic updates")):
        ask(name, kind, [HERE_PUBLIC / f"{name}.png"], question, [right.lower()])


def small_print() -> None:
    kind = "small print"
    # 1,134 pixels wide after the maker's cut: a letter of size s here is s / 2.2 pixels there
    for name, size in (("small-14", 31), ("small-12", 27), ("small-11", 24), ("small-10", 22)):
        some = sections(20)
        text = [f"§ {n}. {SECTIONS[n]}" for n in some[:10]] + [SIXTH] + [f"§ {n}. {SECTIONS[n]}" for n in some[10:]] + [FOURTH]
        page = sheet((2500, 3200), text, font(SERIF, size), margin=200)
        ask(name, kind, [page], f"In the lists on this page, which section number stands directly below § {some[13]}? Answer with the number alone.", [str(some[14])])


def several() -> None:
    kind = "several pictures"
    order = dice.sample(["carrots.jpeg", "corn.jpeg", "zebra.jpg"], 3)
    where = ["first", "second", "third"]
    ask("which-animal", kind, [HERE_PUBLIC / n for n in order], "In which of the three pictures is an animal: the first, the second or the third? Answer with that one word.", [where[order.index("zebra.jpg")]],
        [w for w in where if w != where[order.index("zebra.jpg")]], then=("And in which picture are carrots?", [where[order.index("carrots.jpeg")]]))
    digits = dice.sample(range(1, 10), 4)
    pages = []
    for d in digits:
        page = Image.new("RGB", (600, 600), PAPER)
        ImageDraw.Draw(page).text((300, 300), str(d), INK, font(BOLD, 380), anchor="mm")
        pages.append(page)
    number = "".join(map(str, digits))
    ask("digits", kind, pages, "Each of these four pictures shows one digit. Which four-digit number do they make in the order of the pictures? Answer with the number alone.", [number])
    pair = [dict(zip(["North", "South", "East", "West"], dice.sample(range(3, 14), 4))) for _ in range(2)]
    while pair[0]["East"] == pair[1]["East"]:
        pair[1]["East"] = dice.randint(3, 13)
    charts = [bars(f"Chart {name}", values, [COLOURS[ink]], True) for name, values, ink in zip("AB", pair, ("blue", "red"))]
    higher = "A" if pair[0]["East"] > pair[1]["East"] else "B"
    ask("two-charts", kind, charts, "In which chart is the value for East higher, chart A or chart B? Answer with the letter alone.", [higher.lower()])
    some = sections(6)
    page = sheet((900, 700), [f"§ {n}. {SECTIONS[n]}" for n in some], font(SERIF, 38))
    ask("page-and-photo", kind, [page, HERE_PUBLIC / "liberty.jpg"], "Which section number is the first one on the page in the first picture, and which monument does the second picture show?",
        [f"{some[0]}&statue of liberty"])


def photos() -> None:
    kind = "photos"
    for name, file, question, right in (
        ("carrots", "carrots.jpeg", "Which vegetable is in this picture? Answer with one word.", ["carrot", "carrots"]),
        ("corn", "corn.jpeg", "Which crop is in this picture? Answer with one word.", ["corn", "maize"]),
        ("liberty", "liberty.jpg", "Which monument is this?", ["statue of liberty"]),
        ("zebra", "zebra.jpg", "Which animal is in this picture?", ["zebra", "zebras"]),
        ("eiffel", "eiffel.jpg", "Which building is this, and in which city does it stand?", ["eiffel tower&paris"]),
        ("moon", "moon.jpg", "Which heavenly body is this?", ["moon"]),
        ("rushmore", "rushmore.jpg", "How many faces are carved into this mountain?", ["four", "4"]),
        ("bridge", "golden-gate.jpg", "What is the name of this bridge?", ["golden gate"]),
    ):
        ask(name, kind, [HERE_PUBLIC / file], question, right)


def scans() -> None:
    kind = "scanned pages"
    for name, file, question, right in (
        ("patent-lamp", "scan-bulb-text.jpg", "At the lower right of this sheet the inventor's attorney has signed. What is the attorney's last name?", ["serrell"]),
        ("patent-flight", "scan-wright.jpg", "On which date was the application for this patent filed?", ["march 23 1903", "mar. 23 1903", "mar 23 1903", "23 march 1903"]),
        ("front-page", "scan-titanic.jpg", "What weather does the small box in the upper right corner of this front page give for Tuesday? Answer with one word.", ["unsettled"]),
        ("telephone", "scan-telephone.png", "What does the headline of the advertisement on the left say?", ["this is great"]),
        ("declaration", "scan-declaration.jpg", "The signatures at the foot of this document stand in columns. The column at the far left has three names. Which name is the middle one?", ["lyman hall"]),
        ("news-letter", "scan-navy.jpg", "On which page does this table of contents place the article \"The Need for Skepticism\"? Answer with the number alone.", ["24"]),
    ):
        ask(name, kind, [HERE_PUBLIC / file], question, right)


if __name__ == "__main__":
    HERE_PUBLIC, HERE = map(Path, sys.argv[1:3])
    HERE.mkdir(parents=True, exist_ok=True)
    for part in (photos, large_text, scans, tables, charts, screenshots, small_print, several):
        part()
    assert len({q["name"] for q in QUESTIONS}) == len(QUESTIONS)
    (HERE / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in QUESTIONS))
    kinds = {k: sum(q["kind"] == k for q in QUESTIONS) for k in dict.fromkeys(q["kind"] for q in QUESTIONS)}
    print(len(QUESTIONS), "questions:", ", ".join(f"{n} {k}" for k, n in kinds.items()))
