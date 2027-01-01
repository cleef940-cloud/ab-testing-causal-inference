#!/usr/bin/env python3
"""Download the public datasets used in the readout into data/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    COUNTRIES_URLS,
    COOKIE_CATS_URLS,
    LALONDE_BASE,
    LANDING_URLS,
    resolve_file,
)


def main() -> None:
    data = ROOT / "data"
    lalonde = data / "lalonde"
    data.mkdir(parents=True, exist_ok=True)
    lalonde.mkdir(parents=True, exist_ok=True)

    targets = [
        ("cookie_cats.csv", data / "cookie_cats.csv", COOKIE_CATS_URLS),
        ("ab_data.csv", data / "ab_data.csv", LANDING_URLS),
        ("countries.csv", data / "countries.csv", COUNTRIES_URLS),
        ("nswre74_treated.txt", lalonde / "nswre74_treated.txt", [f"{LALONDE_BASE}/nswre74_treated.txt"]),
        ("nswre74_control.txt", lalonde / "nswre74_control.txt", [f"{LALONDE_BASE}/nswre74_control.txt"]),
        ("cps_controls.txt", lalonde / "cps_controls.txt", [f"{LALONDE_BASE}/cps_controls.txt"]),
        ("psid_controls.txt", lalonde / "psid_controls.txt", [f"{LALONDE_BASE}/psid_controls.txt"]),
    ]
    for filename, dest, urls in targets:
        if dest.exists() and dest.stat().st_size > 0:
            print(f"present  {dest.relative_to(ROOT)}")
            continue
        path = resolve_file(filename, [dest], urls, cache_dir=dest.parent)
        if path != dest:
            dest.write_bytes(path.read_bytes())
        print(f"saved    {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
