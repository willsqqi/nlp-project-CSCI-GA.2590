"""Rebuild the two-task report from saved scores and compare every output."""
import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))

from inputs import validate_inputs
import handoff
import mnli_report
import summarize
import scoring_sensitivity
from verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save the rebuilt files in a new directory.")
    output = parser.parse_args().output
    if output is not None and output.exists():
        parser.error(f"Choose a new output directory: {output}")

    validate_inputs()
    with TemporaryDirectory(prefix="aligned-results-") as temp:
        rebuilt = Path(temp)
        summarize.main(rebuilt)
        mnli_report.main(rebuilt)
        handoff.main(rebuilt)
        scoring_sensitivity.main(rebuilt)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(rebuilt, output)

        verify(rebuilt)


if __name__ == "__main__":
    main()
