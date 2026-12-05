"""Guards for the evaluation rules in AGENTS.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"src/creditrisk/split.py", "scripts/final_test.py", "tests/test_data_split.py", "tests/test_guards.py"}


def test_only_the_final_script_reads_test_labels():
    offenders = []
    for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("app/*.py")]:
        rel = str(path.relative_to(ROOT))
        if rel not in ALLOWED and "include_test_labels=True" in path.read_text():
            offenders.append(rel)
    assert not offenders, f"these files read test labels: {offenders}"


def test_raw_data_is_not_tracked():
    ignore = (ROOT / ".gitignore").read_text()
    assert "data/raw/" in ignore and ".env" in ignore
