# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = []
# ///
"""Dataset version 4 addition, written 13 Dec 2026 AFTER the natively written test (indicifeval-ground) was scored:
long-form English prompts (posts, poems, stories, articles, essays, speeches, emails, dialogues, scenes, quiz questions)
that carry the rule types that test uses, for Adaptive Data to translate and answer like version 3.

What differs from data/make_source.py, and why: there, "start paragraph N with the word X" always came with a paragraph
count and X was a linking word ("First", "However"); in the natively written test X is a topic word, mostly for the
first paragraph, with no count, and the adapter answered with "X:" as a heading. Here X is a topic noun and no count is
given (X is the topic's last word, e.g. "monsoon"; checked with the natively written test's own checker, which does not count paragraphs, in longform/verify.py).
The other rule sentences and their arguments are data/make_source.py's own, imported unchanged.
No prompt or topic is taken from the test; genres follow the test's published tag names only.
    python3 longform/make_source.py 700 > /tmp/longform/source-v4-longform-700.jsonl
"""
import importlib.util, json, os, random, sys

spec = importlib.util.spec_from_file_location("ms", os.path.join(os.path.dirname(__file__), "..", "data", "make_source.py"))
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)  # read only: its rule sentences and argument ranges

GENRES = [("Write a social media post about {t}.", "post"), ("Write a poem about {t}.", "poem"),
          ("Write a short story about {t}.", "story"), ("Write a news article about {t}.", "article"),
          ("Write an essay on {t}.", "essay"), ("Write a short speech about {t}.", "speech"),
          ("Write a blog post about {t}.", "blog post"), ("Write a dialogue between two friends about {t}.", "dialogue"),
          ("Write an email to a colleague about {t}.", "email"), ("Write a short film scene about {t}.", "scene"),
          ("Write five quiz questions about {t}.", "answer")]
TOPICS = """the first rain of the monsoon|a street food stall near a railway station|a cricket match in the neighbourhood|
learning to ride a bicycle|a visit to a grandparent's village|saving water at home|a local harvest festival|online classes|
a long train journey|a weekly vegetable market|plastic waste in the city|a new public library|a power cut the night before an exam|
preparing for a family wedding|a small business in a small town|children and mobile phones|a temple fair|traffic jams|
a school sports day|a home-cooked meal|air pollution in winter|a first job interview|a kite festival|a doctor at a rural clinic|
the first day at college|paying with a phone at a tea shop|a lost pet|an old family photo album|a bus conductor's day|
planting trees in a colony|a summer holiday|a fisherman at dawn|a handloom weaver|the price of onions|a village well|
a cyclone warning|a neighbourhood library run by volunteers|a farmer choosing seeds|a girls' football team|an auto-rickshaw driver|
a grandmother's recipe|learning a new language|a power plant near a village|a flood relief camp|a hill station in summer|
a classical music concert|a science fair|a city that never sleeps|a postman in the hills|a mango orchard|a broken umbrella|
a night bus|a children's park|a festival of lights|a rainy day at school|a small-town cinema|a tea garden|a desert village|
a river cleanup drive|a coaching centre|a farmer's protest|a lunch box|a wedding band|a home garden|a power loom|
a village panchayat meeting|a new road|a bookshop closing down|a stray dog|a winter morning|a phone repair shop""".replace("\n", "").split("|")
STARTS = ['Begin your {g} with the word "{first_word}".', 'The first word of your {g} must be "{first_word}".',
          'Your {g} has to start with the word "{first_word}".']
STARTS_N = ['Separate paragraphs with a blank line, and begin paragraph {nth_paragraph} with the word "{first_word}".',
            'Leave a blank line between paragraphs; paragraph {nth_paragraph} must start with the word "{first_word}".']
FIRST = "length_constraints:nth_paragraph_first_word"
OTHERS = {"length_constraints:number_sentences": 30, "keywords:frequency": 25, "keywords:forbidden_words": 15,
          "length_constraints:number_paragraphs": 10, "keywords:existence": 10, "punctuation:no_comma": 10}
assert set(OTHERS) <= set(ms.RULES) and not set(OTHERS) & set(ms.HELD_OUT)


def row(i, r):
    (template, g), t = r.choice(GENRES), r.choice(TOPICS)
    task = template.format(t=t)
    rules = []
    if r.random() < 0.5:  # half the rows carry the first-word rule in the test's form
        nth = 1 if r.random() < 0.75 else r.choice([2, 3])
        rules.append({"id": FIRST, "kwargs": {"nth_paragraph": nth, "first_word": t.split()[-1]}, "quoted": ("first_word", 1),
                      "_s": r.choice(STARTS if nth == 1 else STARTS_N)})
    n = r.choice([1, 2])
    while len(rules) < n:
        k = r.choices(list(OTHERS), weights=list(OTHERS.values()))[0]
        have = {x["id"] for x in rules}
        if k in have or (k == "length_constraints:number_paragraphs" and FIRST in have):  # two ways to count paragraphs
            continue
        x = {"id": k, "kwargs": ms.RULES[k][0](r), "_s": r.choice(ms.RULES[k][1])}
        words = x["kwargs"].get(ms.QUOTED.get(k))
        if words:
            x["quoted"] = (ms.QUOTED[k], len(words) if isinstance(words, list) else 1)
        rules.append(x)
    prompt = task
    for n, x in enumerate(rules):
        words = x["kwargs"].get(ms.QUOTED.get(x["id"]))
        sentence = x.pop("_s").format(**x["kwargs"], g=g, listed=", ".join(f'"{w}"' for w in words) if isinstance(words, list) else None)
        prompt += ("\n\n" if n == 0 else " ") + sentence
    assert prompt.count('"') == 2 * sum(x.get("quoted", (0, 0))[1] for x in rules), prompt
    return {"id": f"L{i:05d}", "prompt": prompt, "task": task, "rules": json.dumps(rules)}


if __name__ == "__main__":
    r = random.Random(4)
    rows, seen = [], set()
    while len(rows) < int(sys.argv[1]):  # 11 genres x 71 topics repeat: a prompt seen before is drawn again
        x = row(len(rows), r)
        if x["prompt"] not in seen:
            seen.add(x["prompt"]); rows.append(x)
    sys.stdout.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
