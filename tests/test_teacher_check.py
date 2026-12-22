"""The teacher gate (deeprubik/whole/teacher_check.py): a teacher passes only with 50 states of 2,000-5,000 moves, all solved,
in a report about the teacher as it is now."""
from deeprubik.utils.paths import DATA
from deeprubik.whole.teacher_check import check_report, report_path


def report(n=50, lo=2000, hi=5000, verdict="PASS", solved=None, fp="abc"):
    solved = n if solved is None else solved
    return {"config": {"n_states": n, "min_depth": lo, "max_depth": hi, "seed": 2026}, "verdict": verdict,
            "ladder_fingerprint": fp, "summary": {"verdict": verdict, "states_run": n, "solved": solved}}


def test_a_full_pass_counts():
    assert check_report(report(), "abc") == (True, "PASS")
    assert check_report(report(verdict="PASS_SLOW"), "abc")[0]
    assert check_report(report(), None)[0]                       # no fingerprint given: not checked


def test_too_few_states_shallow_scrambles_or_failures_do_not():
    assert not check_report(report(n=16), "abc")[0]
    assert not check_report(report(lo=20, hi=40), "abc")[0]
    assert not check_report(report(verdict="FAIL", solved=44), "abc")[0]
    assert not check_report(report(solved=49), "abc")[0]
    assert not check_report(None)[0]


def test_a_report_about_another_version_of_the_teacher_does_not():
    ok, why = check_report(report(fp="old"), "new")
    assert not ok and "again" in why
    tiles = report()
    del tiles["ladder_fingerprint"]
    tiles["teacher_fingerprint"] = "tiles-table/181440"
    assert check_report(tiles, "tiles-table/181440")[0]


def test_report_paths():
    assert report_path("pg_3x3x3") == DATA / "corpus" / "ladders" / "pg_3x3x3" / "acceptance.json"
    assert report_path("maltese") == DATA / "universal" / "teacher_tests" / "maltese.json"
