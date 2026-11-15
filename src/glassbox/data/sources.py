"""Uniform access to relational tables stored as ``*.csv`` / ``*.csv.gz`` in a zip file or a folder.

The same loaders therefore work on the open-access demo zips *and* on the full credentialed
MIMIC-IV / eICU-CRD downloads.  Large tables are read in chunks and filtered while streaming, so a
multi-gigabyte ``chartevents`` never has to sit in memory.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Optional

import pandas as pd


class TableSource:
    """``source.read("icu/chartevents", usecols=[...], keep=lambda chunk: chunk[...])``"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"dataset not found: {self.path}")
        self._zip: Optional[zipfile.ZipFile] = None
        self._members: dict[str, str] = {}
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self._zip = zipfile.ZipFile(self.path)
            for name in self._zip.namelist():
                if name.endswith("/"):
                    continue
                self._members[self._key(name)] = name
        else:
            for p in self.path.rglob("*"):
                if p.is_file():
                    self._members[self._key(str(p.relative_to(self.path)))] = str(p)

    @staticmethod
    def _key(name: str) -> str:
        """Lower-case ``<subdir>/<table>`` without the extension (drops any top-level wrapper folder)."""
        n = name.replace("\\", "/").lower()
        for ext in (".csv.gz", ".csv"):
            if n.endswith(ext):
                n = n[: -len(ext)]
                break
        parts = n.split("/")
        return "/".join(parts[-2:]) if len(parts) >= 2 and parts[-2] in {"hosp", "icu", "ed"} else parts[-1]

    def has(self, table: str) -> bool:
        return self._key(table) in self._members

    def tables(self) -> list[str]:
        return sorted(self._members)

    def _open(self, table: str):
        key = self._key(table)
        if key not in self._members:
            raise KeyError(f"table {table!r} not found in {self.path} (have: {self.tables()[:8]} ...)")
        member = self._members[key]
        if self._zip is not None:
            return io.BytesIO(self._zip.read(member)), member
        return open(member, "rb"), member

    def read(
        self,
        table: str,
        usecols: Optional[Iterable[str]] = None,
        keep: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        parse_dates: Optional[list[str]] = None,
        chunksize: int = 2_000_000,
        dtype: Optional[dict] = None,
    ) -> pd.DataFrame:
        f, member = self._open(table)
        comp = "gzip" if member.lower().endswith(".gz") else None
        cols = list(usecols) if usecols is not None else None
        # Column names differ in case between releases (e.g. eICU "infusionDrug" vs "infusiondrug"): match loosely.
        head = pd.read_csv(f, compression=comp, nrows=0)
        f.seek(0)
        lower = {c.lower(): c for c in head.columns}
        if cols is not None:
            cols = [lower[c.lower()] for c in cols if c.lower() in lower]
        chunks = []
        for chunk in pd.read_csv(
            f, compression=comp, usecols=cols, chunksize=chunksize, low_memory=False, parse_dates=parse_dates, dtype=dtype
        ):
            chunk.columns = [c.lower() for c in chunk.columns]
            chunks.append(keep(chunk) if keep is not None else chunk)
        f.close()
        if not chunks:
            return pd.DataFrame(columns=[c.lower() for c in (cols or [])])
        return pd.concat(chunks, ignore_index=True)
