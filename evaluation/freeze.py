"""Original synthetic fixtures. No model outputs enter the generator."""

import json
import random
import hashlib
from pathlib import Path

rng = random.Random(915304)
rows = []


def emit(group, prompt, target, history=None):
    rows.append(
        {
            "id": len(rows) + 1,
            "group": group,
            "history": history or [],
            "prompt": prompt,
            "target": target,
        }
    )


for i in range(60):
    a, b, c = rng.sample(range(4, 53), 3)
    a += 50 * (i // 4)
    c += 50 * (i // 4)
    q, y = [
        (
            f"A ferry took {a} groups of {b} passengers. Then {c} passengers boarded. How many now?",
            a * b + c,
        ),
        (
            f"Split {a * b} bolts equally into {b} bins. Add {c} to each bin. How many in one bin?",
            a + c,
        ),
        (
            f"A train leaves at 08:00. It travels {a} minutes, stops {b} minutes and travels {c} more. Minutes since departure?",
            a + b + c,
        ),
        (f"Buy {a} pens at {b} cents each with {a * b + c} cents. Change in cents?", c),
    ][i % 4]
    emit("math", q + " Reply with just the integer.", str(y))
    f = [f"{a}*x+{b}", f"(x+{a})%{b}", f"x*x-{a}", f"(x-{a})//{b}"][i % 4]
    spec = [
        f"multiply x by {a} then add {b}",
        f"take the remainder when x plus {a} is divided by {b}",
        f"square x then subtract {a}",
        f"floor divide the difference x minus {a} by {b}",
    ][i % 4]
    emit(
        "python",
        f"Given integer x, {spec}. Only output one Python expression using x, integers and arithmetic operators. No markdown.",
        f,
    )
    wrong = [f"x+{c}*{b}", f"x//{c}", f"x-{c}*x", f"x*{c}+{a}"][i % 4]
    fix = [f"(x+{c})*{b}", f"x%{c}", f"(x-{c})*x", f"x*{c}-{a}"][i % 4]
    need = [
        f"add {c} before multiplying by {b}",
        f"return the remainder after dividing x by {c}",
        f"multiply the difference x minus {c} by x",
        f"subtract {a} after multiplying x by {c}",
    ][i % 4]
    emit(
        "repair",
        f"Buggy Python expression for integer x is {wrong}. It should {need}. Return only the corrected arithmetic expression. No markdown.",
        fix,
    )
    code = f"{rng.choice(['RV', 'ST', 'LA', 'OD'])}-{i + 140}"
    emit(
        "json",
        f"Output only a JSON object for parcel {code}. Use keys id (string), count (integer {b}) and insured (boolean {'yes' if a % 2 else 'no'}).",
        {"id": code, "count": b, "insured": bool(a % 2)},
    )
    names = rng.sample(
        "Nora Bram Eno Finn Rae Theo Lila Pia Iris Juno Kato Wren".split(), 4
    )
    values = rng.sample(range(10, 99), 4)
    who = rng.randrange(4)
    lines = " ".join(f"{n} filed {v} reports." for n, v in zip(names, values))
    q, y = [
        (f"Who filed {values[who]} reports?", names[who]),
        (f"How many reports did {names[who]} file?", values[who]),
        ("Who filed the fewest reports?", names[values.index(min(values))]),
    ][i % 3]
    emit(
        "document",
        f"Office log {code}. {lines} {q} Reply only with the name or number.",
        str(y),
    )
    emit(
        "instructions",
        f"Take these words in reverse order, uppercase them and join with a single dash. Output nothing else. Words are {' '.join(names)}",
        "-".join(names[::-1]).upper(),
    )
    if i < 40:
        emit(
            "dialogue",
            f"Move {c} from shelf B to shelf A. What is the new count on shelf A? Only the number.",
            str(a + c),
            [
                f"Shelf A holds {a} books and shelf B holds {b + c}. Remember those counts.",
                "OK",
            ],
        )
assert len(rows) == len({r["prompt"] + str(r["history"]) for r in rows}) == 400
path = Path(__file__).with_name("heldout.jsonl")
path.write_text("".join(json.dumps(row) + "\n" for row in rows))
print(hashlib.sha256(path.read_bytes()).hexdigest())
