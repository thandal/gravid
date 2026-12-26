"""Parse the official O4 instrumental-line catalogs without losing timing.

The DCC tables mix single lines, fixed-width combs, width-scaling combs, and
time-limited contaminated bands.  This module expands them into explicit
detector-frame intervals but deliberately does *not* turn those into a blanket
barycentric veto: a terrestrial line moves under the SSB warp, and entries with
time segments should first be followed up with those times removed.
"""
from __future__ import annotations

import ast
import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LineInterval:
    detector: str
    low_hz: float
    high_hz: float
    line_type: int
    harmonic: int
    nominal_hz: float
    comment: str
    segments: tuple[tuple[int, int], ...] | None

    @property
    def always_present(self) -> bool:
        return self.segments is None


def _segments(raw: str) -> tuple[tuple[int, int], ...] | None:
    raw = (raw or "").strip()
    if not raw or raw in ("*", "[*]"):
        return None
    value = ast.literal_eval(raw)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"bad line-catalog segments {raw!r}")
    out = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"bad line-catalog segment {pair!r}")
        start, stop = int(pair[0]), int(pair[1])
        if stop <= start:
            raise ValueError(f"non-positive line-catalog segment {pair!r}")
        out.append((start, stop))
    # An explicitly empty list carries the README's always/unknown meaning.
    return tuple(out) or None


def read_o4_catalog(path: str | Path, detector: str) -> list[LineInterval]:
    """Expand one official O4 CSV into explicit detector-frame intervals."""
    out: list[LineInterval] = []
    with open(path, newline="") as stream:
        for row_number, row in enumerate(csv.reader(stream), start=1):
            if row_number == 1:
                continue
            if not row or not any(x.strip() for x in row):
                continue
            # The official files omit the trailing comma when the final
            # segments field is empty on some rows (CSV therefore yields 8
            # columns rather than an explicit ninth empty value).
            if len(row) == 8:
                row.append("")
            elif len(row) > 9:
                # A handful of official L1 v2 rows accidentally embed the
                # quoted segment literal in the unquoted comment, so its GPS
                # comma becomes a CSV delimiter. Recover the documented pair
                # syntax fail-closed instead of silently shifting columns.
                tail = ",".join(row[7:])
                pairs = re.findall(r"\((\d+)\s*,\s*(\d+)\)", tail)
                if pairs and "[" in tail:
                    comment = tail.split("[", 1)[0].rstrip(' "')
                    row = row[:7] + [comment, repr(
                        [(int(a), int(b)) for a, b in pairs])]
            if len(row) != 9:
                raise ValueError(f"{path}:{row_number}: expected 9 columns, "
                                 f"found {len(row)}")
            base, kind, offset = float(row[0]), int(row[1]), float(row[2])
            first, last = int(row[3]), int(row[4])
            left, right = float(row[5]), float(row[6])
            comment, segments = row[7].strip(), _segments(row[8])
            if kind not in (0, 1, 2, 3):
                raise ValueError(f"{path}:{row_number}: unknown type {kind}")
            # Offset combs in T2500212 legitimately use harmonic zero for the
            # tooth at the offset itself.
            if first < 0 or last < first or left < 0 or right < 0:
                raise ValueError(f"{path}:{row_number}: invalid harmonic/width")
            harmonics = range(first, last + 1) if kind in (1, 2) else (1,)
            first_frequency = first * base + offset
            if kind == 2 and first_frequency <= 0:
                raise ValueError(f"{path}:{row_number}: invalid scaling anchor")
            for harmonic in harmonics:
                nominal = (harmonic * base + offset
                           if kind in (1, 2) else base)
                if kind == 2:
                    low = nominal * (1.0 - left / first_frequency)
                    high = nominal * (1.0 + right / first_frequency)
                else:
                    low, high = nominal - left, nominal + right
                out.append(LineInterval(
                    detector=str(detector), low_hz=float(low),
                    high_hz=float(high), line_type=kind,
                    harmonic=int(harmonic), nominal_hz=float(nominal),
                    comment=comment, segments=segments))
    return out


def orbit_factor_bounds(nodes):
    """Conservative frequency factors from target binary resampling.

    For R=x[A cos(E)+B sin(E)], dE/dt=n/(1-e cos(E)).  Bounding the numerator
    by its sinusoid amplitude and the denominator by 1-e gives a rigorous
    full-orbit speed bound for every supplied search node.  Since the search
    coordinate is t+bsb=t-R, a detector/SSB-frame tone is mapped by
    1/(1+d(bsb)/dt).
    """
    import numpy as np

    nodes = np.atleast_2d(np.asarray(nodes, dtype=np.float64))
    if nodes.shape[1] != 5 or not np.all(np.isfinite(nodes)):
        raise ValueError("nodes must be a finite [n,5] orbital array")
    pb, x, e, om = (nodes[:, i] for i in range(4))
    if np.any(pb <= 0) or np.any(x < 0) or np.any(e < 0) or np.any(e >= 1):
        raise ValueError("unphysical orbital node")
    numerator = np.sqrt(np.sin(om) ** 2
                        + (1.0 - e * e) * np.cos(om) ** 2)
    vmax = np.max((2.0 * np.pi * x / pb) * numerator / (1.0 - e))
    if not np.isfinite(vmax) or vmax >= 1:
        raise ValueError("invalid orbital speed bound")
    return float(1.0 / (1.0 + vmax)), float(1.0 / (1.0 - vmax)), float(vmax)
