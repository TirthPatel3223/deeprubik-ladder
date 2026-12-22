"""Which rungs of the shared ladders are the same task on different puzzles.

Two learned rungs are of the same type when the same family of pieces is placed, the pieces are of the same kinds (how many,
with how many stickers, on how many faces, how many turns, how many look alike) and there are equally many ways they can stand.
The macros differ from puzzle to puzzle, and so do the places; what is to be put where is the same. ``python -m deeprubik shared
--report FILE`` writes the tables of docs/shared_ladders_catalogue.md from the reports of the designs."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable


def rung_type(row: dict, rung: dict) -> tuple:
    kinds = tuple(sorted(row["kinds"][k].rsplit(" ", 1)[0] for k in rung["kinds"]))     # without the letter of its group
    return rung["family"], kinds, round(rung["bits"])


def _table(head: Iterable[str], rows: Iterable[Iterable]) -> list[str]:
    head = list(head)
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(x) for x in row) + " |" for row in rows), ""]


def catalogue(rows: list[dict]) -> str:
    """Markdown tables over the reports ``rows`` (``SharedLadder.report`` with the puzzle's name)."""
    rows = sorted(rows, key=lambda r: r["puzzle"])
    puzzles: dict[tuple, set[str]] = defaultdict(set)
    learned = [(r, g) for r in rows for g in r["rungs"] if g["mode"] == "learned"]
    for r, g in learned:
        puzzles[rung_type(r, g)].add(r["puzzle"])
    by_family: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for r in rows:
        for g in r["rungs"]:
            for f in g["family"].split("/"):
                by_family[f].append((r, g))
    counts = Counter(len(r["rungs"]) for r in rows)
    need = [r for r in rows if any(g["mode"] == "learned" for g in r["rungs"])]
    shared = [(r, g) for r, g in learned if len(puzzles[rung_type(r, g)]) > 1]
    whole = [r for r in need if all(len(puzzles[rung_type(r, g)]) > 1 for g in r["rungs"] if g["mode"] == "learned")]
    out = ["# Catalogue of the shared ladders", "",
           "Written by `python -m deeprubik shared --report`; do not edit. What the columns mean is in shared_ladders.md.", "",
           f"- {len(rows)} puzzles, {sum(r['complete'] for r in rows)} with a ladder that is proven complete; "
           f"{sum(len(r['rungs']) for r in rows)} rungs, {len(learned)} of them learned, the others exact tables.",
           f"- Rungs per puzzle: {', '.join(f'{n} on {c}' for n, c in sorted(counts.items()))}.",
           f"- The learned rungs are of {len(puzzles)} types. {len(shared)} of the {len(learned)} are of a type that "
           f"another puzzle has too; {len(whole)} of the {len(need)} puzzles that need a network have only such rungs.", "",
           "## Families", ""]
    out += _table(("Family", "Puzzles", "Rungs", "Learned", "Types", "Bits of the learned", "Mixed in"),
                  ((f, len({r["puzzle"] for r, _ in v}), len(v), len(use := [(r, g) for r, g in v if g["mode"] == "learned"]),
                    len({rung_type(r, g) for r, g in use}), _range(g["bits"] for _, g in use),
                    _range(g.get("mixing") for _, g in use))
                   for f, v in sorted(by_family.items(), key=lambda x: -len(x[1]))))
    out += ["## Learned rungs that puzzles share", ""]
    out += _table(("Family", "Pieces", "Bits", "Puzzles", "Which"),
                  ((f, " + ".join(k), b, len(p), ", ".join(sorted(p)[:6]) + (f" and {len(p) - 6} more" if len(p) > 6 else ""))
                   for (f, k, b), p in sorted(puzzles.items(), key=lambda x: (-len(x[1]), x[0])) if len(p) > 1))
    out += ["## Puzzles", ""]
    out += _table(("Puzzle", "Moves", "Rungs", "Learned", "Order", "Proven", "Families in order (t: table)"),
                  ((r["puzzle"], round(r["moves"]), len(r["rungs"]), sum(g["mode"] == "learned" for g in r["rungs"]), r["order"],
                    "yes" if r["complete"] else "NO",
                    " > ".join(g["family"] + (" (t)" if g["mode"] == "table" else "") for g in r["rungs"])) for r in rows))
    return "\n".join(out)


def _range(values: Iterable) -> str:
    values = [v for v in values if v is not None]
    return f"{min(values):.0f}-{max(values):.0f}" if values else ""
