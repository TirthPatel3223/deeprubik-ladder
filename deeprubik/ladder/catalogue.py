"""Which rungs of the shared ladders are the same task on different puzzles.

Two learned rungs are of the same type when the same family of pieces is placed, the pieces are of the same kinds (how many,
with how many stickers, on how many faces, how many turns, how many look alike) and there are equally many ways they can stand.
The macros differ from puzzle to puzzle, and so do the places; what is to be put where is the same. ``python -m deeprubik shared
--report FILE`` writes the tables of docs/shared_ladders_catalogue.md from the reports of the designs."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable


def rung_type(row: dict, rung: dict) -> tuple:
    kinds = tuple(sorted(row["kinds"][k].rsplit(" ", 1)[0] for k in rung["kinds"]))     # without the letter of its group
    return rung["family"], kinds, round(rung["bits"])


def _shared(rows: list[dict], key: Callable[[dict, int], Hashable], owner: str) -> tuple[int, int]:
    """How many learned rungs have the same ``key`` as one of another ``owner`` (``puzzle`` or ``app``), and how many puzzles that
    need a network have only such rungs."""
    owners: dict[Hashable, set[str]] = defaultdict(set)
    learned = {r["puzzle"]: [i for i, g in enumerate(r["rungs"]) if g["mode"] == "learned"] for r in rows}
    for r in rows:
        for i in learned[r["puzzle"]]:
            owners[key(r, i)].add(r.get(owner) or r["puzzle"])
    hits = [[len(owners[key(r, i)]) > 1 for i in learned[r["puzzle"]]] for r in rows]
    return sum(map(sum, hits)), sum(bool(h) and all(h) for h in hits)


def _in_context(row: dict, i: int) -> tuple:
    """The type of a rung with the families that are solved before it, which its macros must leave alone."""
    return rung_type(row, row["rungs"][i]), frozenset(f for g in row["rungs"][:i] for f in g["family"].split("/"))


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
    alike = [(what, *_shared(rows, key, owner)) for what, key, owner in (
        ("another puzzle", lambda r, i: rung_type(r, r["rungs"][i]), "puzzle"),
        ("another puzzle, with the same families solved before", _in_context, "puzzle"),
        ("a puzzle of another app of Cube_Modeling", lambda r, i: rung_type(r, r["rungs"][i]), "app"),
        ("a puzzle of another app, with the same families solved before", _in_context, "app"))]
    out = ["# Catalogue of the shared ladders", "",
           "Written by `python -m deeprubik shared --report`; do not edit. What the columns mean is in shared_ladders.md.", "",
           f"- {len(rows)} puzzles, {sum(r['complete'] for r in rows)} with a ladder that is proven complete; "
           f"{sum(len(r['rungs']) for r in rows)} rungs, {len(learned)} of them learned, the others exact tables.",
           f"- Rungs per puzzle: {', '.join(f'{n} on {c}' for n, c in sorted(counts.items()))}.",
           f"- The learned rungs are of {len(puzzles)} types. How many share theirs depends on how strictly one counts. "
           "An app is a series of near relatives: all cuboids are one, and all mixup cubes.",
           f"- {sum(r.get('certificate') == 'COMPLETE' for r in rows)} ladders have a certificate for the design as it is now.",
           f"- {sum(bool(r.get('changes_shape')) for r in rows)} puzzles change shape: their ladder starts from the solved "
           "shape, which something else has to restore first.", "",
           "## How much is shared", ""]
    out += _table(("Of the same type as a rung of", f"Learned rungs (of {len(learned)})",
                   f"Puzzles with only such rungs (of {len(need)})"), alike)
    out += ["## Families", ""]
    out += _table(("Family", "Puzzles", "Rungs", "Learned", "Types", "Bits of the learned", "Mixed in"),
                  ((f, len({r["puzzle"] for r, _ in v}), len(v), len(use := [(r, g) for r, g in v if g["mode"] == "learned"]),
                    len({rung_type(r, g) for r, g in use}), _range(g["bits"] for _, g in use),
                    _range(g.get("mixing") for _, g in use))
                   for f, v in sorted(by_family.items(), key=lambda x: -len(x[1]))))
    out += ["## Learned rungs that puzzles share", ""]
    out += _table(("Family", "Pieces", "Bits", "Puzzles", "Which"),
                  ((f, " + ".join(k), b, len(p), ", ".join(sorted(p)[:6]) + (f" and {len(p) - 6} more" if len(p) > 6 else ""))
                   for (f, k, b), p in sorted(puzzles.items(), key=lambda x: (-len(x[1]), x[0])) if len(p) > 1))
    out += ["## Puzzles", "",
            "Complete: proven by the designer. Certificate: proven again by counting states. Group: how sure it is that the "
            "moves of the ladder generate everything the puzzle can do (section 4 of shared_ladders.md): *proven*; *cores*, that "
            "can lack a parity or a turn sum but no more, unless kinds that were found apart belong together; *found*, as far as "
            "the search went. Shape: the puzzle changes shape, and the ladder solves the states of the solved shape.", ""]
    out += _table(("Puzzle", "Moves", "Rungs", "Learned", "Order", "Complete", "Certificate", "Group", "Shape",
                   "Families in order (t: table)"),
                  ((r["puzzle"], round(r["moves"]), len(r["rungs"]), sum(g["mode"] == "learned" for g in r["rungs"]), r["order"],
                    "yes" if r["complete"] else "NO", {"COMPLETE": "yes", None: ""}.get(r.get("certificate"), "NO"),
                    r.get("group", ""), "changes" if r.get("changes_shape") else "",
                    " > ".join(g["family"] + (" (t)" if g["mode"] == "table" else "") for g in r["rungs"])) for r in rows))
    return "\n".join(out)


def _range(values: Iterable) -> str:
    values = [v for v in values if v is not None]
    return f"{min(values):.0f}-{max(values):.0f}" if values else ""
