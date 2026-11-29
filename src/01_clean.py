"""
01_clean.py  -  Task 1 (single cleaning pipeline for the whole team)

Run from the project root:
    python src/01_clean.py

Input : data/raw/FARS2024_accident.csv          (never modified)
Output: data/processed/fars_clean.csv           (raw columns + derived columns)
        outputs/logs/cleaning_summary.txt       (counts for every derived variable)

Every analysis script must read data/processed/fars_clean.csv.
Nobody creates a second cleaned file. If a definition must change, change it HERE,
rerun, and update README section "Frozen definitions".
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "FARS2024_accident.csv"
OUT = ROOT / "data" / "processed" / "fars_clean.csv"
LOG = ROOT / "outputs" / "logs" / "cleaning_summary.txt"

EMS_MAX_MIN = 180   # notification-to-arrival above 3 hours treated as a recording error

lines = []
def log(msg=""):
    print(msg)
    lines.append(str(msg))

def counts(s, name):
    log(f"\n--- {name} ---")
    vc = s.value_counts(dropna=False).sort_index()
    for k, v in vc.items():
        log(f"{str(k):<28}{v:>8}")
    log(f"valid n = {s.notna().sum()}, missing n = {s.isna().sum()}")

df = pd.read_csv(RAW, encoding="latin1", low_memory=False)
log(f"Raw file: {RAW.name}")
log(f"Rows = {len(df)}, columns = {df.shape[1]}, total deaths = {df.FATALS.sum()}")
assert len(df) == 36297, "Row count changed - wrong raw file?"
assert df.FATALS.sum() == 39254, "Death total changed - wrong raw file?"
assert df.ST_CASE.is_unique, "ST_CASE should identify one crash"

# ---------- Outcome ----------
df["MULTI_FATAL"] = (df.FATALS >= 2).astype(int)
assert df.MULTI_FATAL.sum() == (df.FATALS >= 2).sum()
counts(df.MULTI_FATAL, "MULTI_FATAL (1 = 2+ deaths)  formula: FATALS >= 2")

# ---------- Rural / urban ----------
# 1 Rural, 2 Urban; 6 Not in State Inventory, 8 Not Reported, 9 Unknown -> missing
df["RURAL"] = df.RUR_URB.map({1: 1, 2: 0})
df["AREA"] = df.RUR_URB.map({1: "Rural", 2: "Urban"})
counts(df.AREA, "AREA  (RUR_URB 6/8/9 -> missing)")

# ---------- Time ----------
df["HOUR_C"] = df.HOUR.where(df.HOUR.between(0, 23))           # 99 -> missing
# Night = NHTSA definition 6:00 pm - 5:59 am
df["NIGHT"] = np.where(df.HOUR_C.isna(), np.nan,
                       ((df.HOUR_C >= 18) | (df.HOUR_C <= 5)).astype(float))
# Primary weekend = calendar Saturday/Sunday (DAY_WEEK 1 = Sunday, 7 = Saturday)
df["WEEKEND"] = df.DAY_WEEK.isin([1, 7]).astype(int)
# Sensitivity weekend = NHTSA definition Fri 6:00 pm - Mon 5:59 am
df["WEEKEND_NHTSA"] = np.where(
    df.HOUR_C.isna(), np.nan,
    (((df.DAY_WEEK == 6) & (df.HOUR_C >= 18)) | df.DAY_WEEK.isin([7, 1]) |
     ((df.DAY_WEEK == 2) & (df.HOUR_C <= 5))).astype(float))
df["TIME_BLOCK"] = pd.cut(df.HOUR_C, [-1, 5, 11, 17, 23],
                          labels=["00-05", "06-11", "12-17", "18-23"]).astype(object)
counts(df.NIGHT, "NIGHT (HOUR 18-23 or 0-5; HOUR 99 -> missing)")
counts(df.WEEKEND, "WEEKEND (Sat/Sun)")
counts(df.WEEKEND_NHTSA, "WEEKEND_NHTSA (Fri 18:00 - Mon 05:59) - sensitivity only")

# ---------- Lighting ----------
# 1 Daylight, 2 Dark-Not Lighted, 3 Dark-Lighted, 4 Dawn, 5 Dusk;
# 6 Dark-Unknown Lighting, 7 Other, 8 Not Reported, 9 Unknown -> missing
df["LIGHT"] = df.LGT_COND.map({1: "Daylight", 2: "Dark-Unlit", 3: "Dark-Lit",
                               4: "Dawn/Dusk", 5: "Dawn/Dusk"})
counts(df.LIGHT, "LIGHT (LGT_COND 6-9 -> missing)")

# ---------- Vehicles / people ----------
df["VEH_GRP"] = pd.cut(df.VE_TOTAL, [0, 1, 2, np.inf], labels=["1", "2", "3+"]).astype(object)
# Occupants in motor vehicles. 0 merged with 1 (33 crashes, none 2+ deaths -> separation)
df["OCC_GRP"] = pd.cut(df.PERMVIT, [-1, 1, 2, 3, 5, np.inf],
                       labels=["0-1", "2", "3", "4-5", "6+"]).astype(object)
df["NONOCC_INV"] = (df.PERNOTMVIT > 0).astype(int)   # pedestrian/cyclist etc. involved
counts(df.VEH_GRP, "VEH_GRP (VE_TOTAL)")
counts(df.OCC_GRP, "OCC_GRP (PERMVIT, persons in motor vehicles)")
counts(df.NONOCC_INV, "NONOCC_INV (PERNOTMVIT > 0)")

# ---------- Collision type ----------
coll = {0: "No MV collision", 1: "Rear-end", 2: "Head-on", 6: "Angle",
        7: "Sideswipe/Other", 8: "Sideswipe/Other", 9: "Sideswipe/Other",
        10: "Sideswipe/Other", 11: "Sideswipe/Other"}          # 98/99 -> missing
df["COLL"] = df.MAN_COLL.map(coll)
counts(df.COLL, "COLL (MAN_COLL 98/99 -> missing)")

# ---------- Road and weather (descriptive / optional covariates) ----------
df["ROAD"] = df.FUNC_SYS.map({1: "Interstate/Freeway", 2: "Interstate/Freeway",
                              3: "Arterial", 4: "Arterial", 5: "Collector",
                              6: "Collector", 7: "Local"})           # 96/98/99 -> missing
df["WEATHER_GRP"] = df.WEATHER.map({1: "Clear", 10: "Cloudy", 2: "Rain", 12: "Rain",
                                    3: "Snow/Sleet", 4: "Snow/Sleet", 11: "Snow/Sleet",
                                    5: "Fog/Other", 6: "Fog/Other", 7: "Fog/Other",
                                    8: "Fog/Other"})                 # 98/99 -> missing
counts(df.ROAD, "ROAD (FUNC_SYS 96/98/99 -> missing)")
counts(df.WEATHER_GRP, "WEATHER_GRP (98/99 -> missing)")

# ---------- EMS response time ----------
# EMS_RESP_MIN = arrival time - notification time (minutes), +1440 if it crosses midnight.
# Codes 88 (not applicable), 97/98/99 (unknown/not reported) -> missing.
def clock(h, m):
    ok = h.between(0, 23) & m.between(0, 59)
    return (h * 60 + m).where(ok)

notif = clock(df.NOT_HOUR, df.NOT_MIN)
arr = clock(df.ARR_HOUR, df.ARR_MIN)
crash = clock(df.HOUR, df.MINUTE)
resp = arr - notif
resp = resp.where(resp >= 0, resp + 1440)
df["EMS_RESP_MIN_RAW"] = resp
df["EMS_RESP_MIN"] = resp.where(resp <= EMS_MAX_MIN)
c2a = arr - crash
df["CRASH_TO_ARR_MIN"] = c2a.where(c2a >= 0, c2a + 1440).where(lambda s: s <= EMS_MAX_MIN)
df["EMS_MISSING"] = df.EMS_RESP_MIN.isna().astype(int)
log("\n--- EMS_RESP_MIN (ARR - NOT, midnight wrap, > 180 min -> missing) ---")
log(f"computable n = {resp.notna().sum()}, dropped as > {EMS_MAX_MIN} min = "
    f"{(resp > EMS_MAX_MIN).sum()}, valid n = {df.EMS_RESP_MIN.notna().sum()}, "
    f"missing n = {df.EMS_RESP_MIN.isna().sum()}")
log(df.groupby("AREA").EMS_RESP_MIN.describe().round(2).to_string())

# ---------- Sanity checks ----------
assert len(df) == 36297
log("\n--- MULTI_FATAL rate by AREA ---")
log(df.groupby("AREA").MULTI_FATAL.agg(["size", "sum", "mean"]).round(4).to_string())

OUT.parent.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
LOG.write_text("\n".join(lines))
log(f"\nSaved {OUT.relative_to(ROOT)} ({len(df)} rows, {df.shape[1]} columns)")
log(f"Saved {LOG.relative_to(ROOT)}")
