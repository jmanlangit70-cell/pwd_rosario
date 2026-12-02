"""generate_data.py - creates the SYNTHETIC PWD register (pwd_rosario.csv).

Run:  python generate_data.py            (900 records, seed 2026)
      python generate_data.py 1200 7     (records, seed)
Every record is made up by this script. It is NOT real LGU data.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from rules import *   # noqa: F401,F403  (schema constants and add_derived)


def make_synthetic(n: int = 900, seed: int = SEED) -> pd.DataFrame:
    """Create a SYNTHETIC register that follows the proposal schema."""
    rng = np.random.default_rng(seed)
    years = np.arange(2019, 2026)
    yp = np.array([.10, .11, .12, .14, .16, .18, .19])
    yp = yp / yp.sum()
    rows = []
    for i in range(int(n)):
        b = int(rng.integers(0, len(BARANGAYS)))
        travel = str(rng.choice(TRAVEL_CATS, p=BRGY_TRAVEL_P[b]))
        far = travel == "Far"
        gi = int(rng.choice(4, p=[.15, .30, .25, .30]))
        lo, hi = [(3, 17), (18, 44), (45, 59), (60, 90)][gi]
        age = int(rng.integers(lo, hi + 1))
        z = int(rng.choice(3, p=[.30, .40, .30] if age >= 60 else [.40, .36, .24]))
        dtype = str(rng.choice(DISABILITY_TYPES, p=TYPE_P))
        levels = dict.fromkeys(WGSS, 0)
        for dom, w in TYPE_DOMAINS[dtype].items():
            if w >= 1.0 or rng.random() < w:
                lv = 1 + int(rng.choice(3, p=LEVEL_P[z]))
                if w < 1.0:
                    lv = max(1, lv - int(rng.integers(0, 2)))
                levels["wgss_" + dom] = lv
        p_cg = (.85 if age < 18 else .62 if age < 60 else .50) - (.08 if far else 0)
        caregiver = int(rng.random() < p_cg)
        income = str(rng.choice(list(INCOME_ORD), p=[.6, .28, .12] if far else [.5, .32, .18]))
        if age < 18:
            emp = "Not applicable" if rng.random() < .95 else "Not employed"
        else:
            if age >= 60:
                pe = [.08, .17, .75]
            else:
                pe = {0: [.30, .20, .50], 1: [.18, .17, .65], 2: [.06, .09, .85]}[z]
            emp = str(rng.choice(EMP_CATS[:3], p=pe))
        if age < 18:
            pedu = [.25, .65, .10, .0]
        elif age >= 60:
            pedu = [.20, .50, .25, .05]
        elif z == 2:
            pedu = [.22, .42, .28, .08]
        else:
            pedu = [.10, .38, .38, .14]
        edu = str(rng.choice(list(EDU_ORD), p=pedu))
        needs_dev = max(levels["wgss_seeing"], levels["wgss_hearing"], levels["wgss_walking"]) >= 2
        walks = levels["wgss_walking"] >= 1
        p_gap = .65 if needs_dev else (.12 if walks else .05)
        gap = int(rng.random() < p_gap)
        has_id = rng.random() < ((.88 if age >= 18 else .70) - (.10 if far else 0))
        months = int(np.clip(rng.exponential(10) + (4 if far else 0) + (0 if has_id else 3), 0, 36))
        p_as = (.52 + .08 * has_id + .24 * caregiver - .30 * far - .10 * (travel == "Mid")
                - .18 * (income == "Low") + .04 * (z == 2) + .08 * (gap == 0))
        got = int(rng.random() < float(np.clip(p_as, .1, .9)))
        atype = str(rng.choice(ASSIST_TYPES, p=[.25, .10, .12, .15, .38])) if got else "None"
        row = {"pseudo_id": f"P-{i + 1:04d}",
               "reg_year": int(rng.choice(years, p=yp)),
               "barangay": BARANGAYS[b], "purok": f"Purok {int(rng.integers(1, 9))}",
               "age": age, "sex": "Female" if rng.random() < .47 else "Male",
               "disability_type": dtype}
        row.update(levels)
        row.update({"caregiver_available": caregiver, "hh_income_band": income,
                    "employment_status": emp, "education_level": edu,
                    "travel_time_cat": travel, "assistive_device_gap": gap,
                    "pwd_id_status": "Has ID" if has_id else "No ID",
                    "philhealth_member": int(rng.random() < .65),
                    "months_since_last_service": months,
                    "assistance_received_12m": got, "assistance_type": atype,
                    "referral_flag": int(rng.random() < .15 + .20 * z)})
        rows.append(row)
    df = pd.DataFrame(rows)
    miss = rng.choice(len(df), size=int(.02 * len(df)), replace=False)
    df.loc[miss, "hh_income_band"] = np.nan
    df["philhealth_member"] = df["philhealth_member"].astype(float)
    miss = rng.choice(len(df), size=int(.04 * len(df)), replace=False)
    df.loc[miss, "philhealth_member"] = np.nan
    return add_derived(df)


def write_csv(path="pwd_rosario.csv", n=900, seed=SEED):
    df = make_synthetic(n, seed)
    df[REQUIRED_UPLOAD].to_csv(path, index=False)
    return df


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else SEED
    out = write_csv("pwd_rosario.csv", n, seed)
    print(f"Wrote pwd_rosario.csv: {len(out)} synthetic records, {len(REQUIRED_UPLOAD)} columns")
