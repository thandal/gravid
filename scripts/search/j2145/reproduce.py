"""Rebuild the article's numerical results and optionally its figures."""
import argparse
import json
from pathlib import Path

from .first_stage import first_stage
from .followup import recurrence, survey
from .orbits import geometry
from .phase import five_days, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write results here instead of stdout")
    parser.add_argument("--figures", type=Path, help="also render figures in this directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so the consistency checks are active")
    result = dict(orbit=geometry(), first=first_stage(), o4c=recurrence(),
                  survey=survey(), phase=phase(), five_days=five_days())
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    if args.figures:
        from .plot import figures
        figures(result, args.figures)


if __name__ == "__main__":
    main()
