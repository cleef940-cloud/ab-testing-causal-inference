"""Load the public datasets used in the readout.

Each loader prefers a local file when present, then a Kaggle input path, then a
stable public URL. That keeps the same notebook runnable locally and on Kaggle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import pandas as pd

COOKIE_CATS_URLS = [
    "https://raw.githubusercontent.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv",
]
LANDING_URLS = [
    "https://raw.githubusercontent.com/ksatola/Analyze-A-B-Test-Results/master/ab_data.csv",
    "https://raw.githubusercontent.com/kexinlin/Udacity-Data-Analysis-2018-Term-1/master/Project4/ab_data.csv",
]
COUNTRIES_URLS = [
    "https://raw.githubusercontent.com/igorstojanovic91/udacity-a-b-test/master/countries.csv",
]
LALONDE_BASE = "https://users.nber.org/~rdehejia/data"
NSW_COLS = [
    "treat",
    "age",
    "educ",
    "black",
    "hisp",
    "married",
    "nodegree",
    "re74",
    "re75",
    "re78",
]


def project_root() -> Path:
    here = Path(__file__).resolve()
    return here.parents[1]


def _first_existing(candidates: Iterable[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def _kaggle_hits(filename: str) -> list[Path]:
    root = Path("/kaggle/input")
    if not root.exists():
        return []
    return sorted(root.rglob(filename))


def resolve_file(
    filename: str,
    local_candidates: Iterable[Path],
    urls: Iterable[str],
    cache_dir: Path | None = None,
) -> Path:
    """Return a readable path, downloading to cache_dir if needed."""
    found = _first_existing(list(local_candidates) + _kaggle_hits(filename))
    if found is not None:
        return found

    cache_dir = cache_dir or (project_root() / "data" / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if dest.exists():
        return dest

    last_error: Exception | None = None
    for url in urls:
        try:
            urlretrieve(url, dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last_error = exc
    raise FileNotFoundError(f"Could not load {filename}: {last_error}")


def load_cookie_cats(path: str | Path | None = None) -> pd.DataFrame:
    if path is None:
        path = resolve_file(
            "cookie_cats.csv",
            [
                project_root() / "data" / "cookie_cats.csv",
                Path("data/cookie_cats.csv"),
                Path("cookie_cats.csv"),
            ],
            COOKIE_CATS_URLS,
        )
    df = pd.read_csv(path)
    expected = {"userid", "version", "sum_gamerounds", "retention_1", "retention_7"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Cookie Cats file missing columns: {sorted(missing)}")
    df = df.copy()
    df["retention_1"] = df["retention_1"].astype(int)
    df["retention_7"] = df["retention_7"].astype(int)
    return df


def load_landing_page(
    ab_path: str | Path | None = None,
    countries_path: str | Path | None = None,
) -> pd.DataFrame:
    if ab_path is None:
        ab_path = resolve_file(
            "ab_data.csv",
            [
                project_root() / "data" / "ab_data.csv",
                Path("data/ab_data.csv"),
                Path("ab_data.csv"),
            ],
            LANDING_URLS,
        )
    if countries_path is None:
        countries_path = resolve_file(
            "countries.csv",
            [
                project_root() / "data" / "countries.csv",
                Path("data/countries.csv"),
                Path("countries.csv"),
            ],
            COUNTRIES_URLS,
        )
    ab = pd.read_csv(ab_path, parse_dates=["timestamp"])
    countries = pd.read_csv(countries_path)
    return ab.merge(countries, on="user_id", how="left")


def _read_lalonde_txt(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=NSW_COLS)


def _load_lalonde_pair(treated_name: str, control_name: str) -> pd.DataFrame:
    treated_path = resolve_file(
        treated_name,
        [
            project_root() / "data" / "lalonde" / treated_name,
            Path("data/lalonde") / treated_name,
            Path(treated_name),
        ],
        [f"{LALONDE_BASE}/{treated_name}"],
    )
    control_path = resolve_file(
        control_name,
        [
            project_root() / "data" / "lalonde" / control_name,
            Path("data/lalonde") / control_name,
            Path(control_name),
        ],
        [f"{LALONDE_BASE}/{control_name}"],
    )
    treated = _read_lalonde_txt(treated_path)
    control = _read_lalonde_txt(control_path)
    out = pd.concat([treated, control], ignore_index=True)
    out["treat"] = out["treat"].astype(int)
    return out


def load_lalonde_nsw() -> pd.DataFrame:
    """Dehejia-Wahba NSW experimental sample (185 treated, 260 control)."""
    return _load_lalonde_pair("nswre74_treated.txt", "nswre74_control.txt")


def load_lalonde_cps() -> pd.DataFrame:
    """NSW treated units plus the CPS non-experimental comparison group."""
    return _load_lalonde_pair("nswre74_treated.txt", "cps_controls.txt")


def load_lalonde_psid() -> pd.DataFrame:
    """NSW treated units plus the PSID non-experimental comparison group."""
    return _load_lalonde_pair("nswre74_treated.txt", "psid_controls.txt")


def clean_cookie_cats(df: pd.DataFrame, rounds_cap: int = 40000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop the single extreme game-round outlier and return (clean, dropped)."""
    dropped = df.loc[df["sum_gamerounds"] >= rounds_cap].copy()
    clean = df.loc[df["sum_gamerounds"] < rounds_cap].copy()
    return clean, dropped


def clean_landing_page(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Align page with assignment, keep first exposure, require a country."""
    n_raw = len(df)
    mismatch = ~(
        ((df["group"] == "control") & (df["landing_page"] == "old_page"))
        | ((df["group"] == "treatment") & (df["landing_page"] == "new_page"))
    )
    aligned = df.loc[~mismatch].copy()
    aligned = aligned.sort_values("timestamp")
    n_dup = int(aligned["user_id"].duplicated().sum())
    aligned = aligned.drop_duplicates("user_id", keep="first")
    missing_country = int(aligned["country"].isna().sum())
    aligned = aligned.dropna(subset=["country"]).copy()
    aligned["treat"] = (aligned["group"] == "treatment").astype(int)
    report = {
        "n_raw": n_raw,
        "n_mismatch": int(mismatch.sum()),
        "n_duplicate_after_align": n_dup,
        "n_missing_country": missing_country,
        "n_analysis": len(aligned),
    }
    return aligned, report
