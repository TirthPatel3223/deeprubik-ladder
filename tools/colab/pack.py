"""Bundle the data the multi-puzzle run needs, for Colab (tools/colab/multi_full_run.ipynb).

    python tools/colab/pack.py                         # data/colab/multi_data.zip for every puzzle
    python tools/colab/pack.py --puzzles pilot --check # only list what is there and what is missing

The code comes from git (branch universal-network); the data is not versioned, so it travels as one zip, unpacked into
the repository on Colab. It holds every training puzzle's 3D export and its teacher: ladders (tables and rung networks),
David's Gear's tables run, the 15-puzzle's teacher network, and the Maltese teacher's config. Of the 650 MB
data/whole/maltese/distil_2000x4.best.pt only its config is needed (the walks and the potential the Maltese specialist
used), so a slim copy holding just that goes in under the same name. Stale cache files,
backups, logs and test states are left out. Each teacher's test report (deeprubik/whole/teacher_check.py) goes too, since the
run starts only if every teacher passed (--require-teachers). Missing teachers are listed, and the bundle is not written
unless --allow-missing.
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deeprubik.tokens.distil.catalog import lesson_names  # noqa: E402
from deeprubik.utils.paths import ROOT  # noqa: E402
from deeprubik.whole.teacher_check import report_path  # noqa: E402

SKIP = (".bak", ".log", ".states.npz", ".tmp")


def needs(name: str) -> list[Path]:
    """Files or folders that puzzle ``name`` reads (relative to the repository)."""
    if name == "maltese":
        return [Path("data/ladders/learned_r7"), Path("data/whole/maltese/distil_2000x4.best.pt"),
                Path("data/whole/maltese/distil_2000x4.train.json")]
    if name == "davids_gear":
        return [Path("data/auto/davids_gear_cube/auto_r7/ladder.json"), Path("data/auto/davids_gear_cube/auto_r7/rungs")]
    if name == "tangram_extreme":
        return [Path("data/ladders/tangram_extreme/learned_r7")]
    if name == "tangram_original":
        return [Path("data/ladders/tangram_original/table_r7")]
    if name == "tiles_8":
        return []
    if name == "tiles_15":
        return [Path("data/universal/teachers/tiles_15/teacher.best.pt")]
    return [Path(f"data/corpus/pg/{name}.json"), Path(f"data/corpus/ladders/{name}/ladder.json"),
            Path(f"data/corpus/ladders/{name}/rungs")]


def files_of(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.is_file() and not any(f.name.endswith(s) for s in SKIP)
                  and ".stale-" not in f.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", default="full,holdout", help="puzzles and sets of the catalogue")
    ap.add_argument("--out", default=str(ROOT / "data/colab/multi_data.zip"))
    ap.add_argument("--check", action="store_true", help="list only")
    ap.add_argument("--allow-missing", action="store_true", help="write the bundle without them")
    args = ap.parse_args()
    files, missing = [], []
    for name in lesson_names(args.puzzles):
        for p in [*map(ROOT.joinpath, needs(name)), report_path(name)]:      # the teacher's passed test travels with it
            if not p.exists():
                missing.append(f"{name}: {p.relative_to(ROOT)}")
            else:
                files.extend(files_of(p))
    for extra in (ROOT / "data/cache/state_space.json",):
        if extra.exists():
            files.append(extra)
    files = sorted(set(files))
    size = sum(f.stat().st_size for f in files if f.name != "distil_2000x4.best.pt")
    print(f"{len(files)} files, {size / 2**30:.2f} GB (+ the slim Maltese config)")
    for m in missing:
        print(f"  MISSING {m}")
    if args.check or (missing and not args.allow_missing):
        if missing and not args.check:
            print("not written: run the teacher queue first, or pass --allow-missing")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in files:
            arc = f.relative_to(ROOT).as_posix()
            if f.name == "distil_2000x4.best.pt":
                cfg = torch.load(f, map_location="cpu", weights_only=False)["cfg"]
                buf = io.BytesIO()
                torch.save({"cfg": cfg}, buf)
                z.writestr(arc, buf.getvalue())
            else:
                z.write(f, arc)
    print(f"written {out} ({out.stat().st_size / 2**30:.2f} GB); upload it to Drive as cube_multi/multi_data.zip")


if __name__ == "__main__":
    main()
