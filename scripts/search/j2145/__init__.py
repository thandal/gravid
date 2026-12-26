"""Reproduce the J2145+2837 article from the published measurements."""
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/j2145_search"
AB = RESULTS / "o4ab"
C = RESULTS / "o4c"
O4 = RESULTS / "all_o4"
ORBIT = RESULTS / "orbit"
SEGMENT = 216000
BIN = 1 / (2 * SEGMENT)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
