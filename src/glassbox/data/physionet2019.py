"""PhysioNet / Computing in Cardiology Challenge 2019 ("Early Prediction of Sepsis", Reyna et al. 2020).

Two open-access training sets are public:  set A = Beth Israel Deaconess Medical Center,
set B = Emory University Hospital.  (The Challenge's third, hidden hospital system is not public, so
"held-out hospital" testing here means training on A and testing on B.)

Each ``pXXXXXX.psv`` is one patient: pipe-separated, one row per ICU hour.  Reading 40k tiny files
with one ``read_csv`` call each is slow on Windows, so raw bytes are read in a thread pool and parsed once.
"""
from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import CANON_VARS, clip_to_plausible

SETS = {"A": ("physionet_a", "BIDMC"), "B": ("physionet_b", "Emory")}


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def load_set(folder: Path, set_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset, hospital = SETS[set_id]
    files = sorted(Path(folder).glob("*.psv"))
    if not files:
        raise FileNotFoundError(f"no .psv files in {folder}")
    with ThreadPoolExecutor(min(16, (os.cpu_count() or 4))) as ex:
        blobs = list(ex.map(_read, map(str, files)))
    header = blobs[0].split(b"\n", 1)[0].decode().strip()
    lines = [f"enc_id|{header}"]
    for p, b in zip(files, blobs):
        eid = f"{dataset}:{p.stem}"
        body = b.decode().strip().split("\n")[1:]
        lines.extend(f"{eid}|{ln}" for ln in body)
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", na_values=["NaN"], dtype={"enc_id": "string"})
    df["enc_id"] = df["enc_id"].astype(str)
    df = df.sort_values(["enc_id", "ICULOS"], kind="stable").reset_index(drop=True)
    df["t"] = df.groupby("enc_id").cumcount().astype(np.int32)
    df["dataset"] = dataset
    df["hospital_id"] = hospital
    df["patient_id"] = df["enc_id"]
    df = df.rename(columns={"SepsisLabel": "sepsis_label"})
    df["sepsis_label"] = df["sepsis_label"].astype(np.int8)
    keep = (["enc_id", "patient_id", "dataset", "hospital_id", "t"] + CANON_VARS
            + ["Age", "Gender", "HospAdmTime", "ICULOS", "sepsis_label"])
    df = clip_to_plausible(df[keep])
    for c in CANON_VARS + ["Age", "Gender", "HospAdmTime", "ICULOS"]:
        df[c] = df[c].astype(np.float32)
    return df, encounter_table(df)


def encounter_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per encounter: length, ever-septic flag and first labelled hour (= t_sepsis - 6 for septic stays)."""
    g = hourly.groupby("enc_id", sort=False)
    enc = g.agg(patient_id=("patient_id", "first"), dataset=("dataset", "first"), hospital_id=("hospital_id", "first"),
                n_hours=("t", "size"), sepsis=("sepsis_label", "max"))
    first_pos = hourly[hourly["sepsis_label"] == 1].groupby("enc_id")["t"].min()
    enc["first_label_hour"] = first_pos.reindex(enc.index)
    return enc.reset_index()


def load_physionet(folder: Path, sets=("A", "B")) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    out = {}
    for s in sets:
        d = Path(folder) / f"training_set{s}"
        out[SETS[s][0]] = load_set(d, s)
    return out
