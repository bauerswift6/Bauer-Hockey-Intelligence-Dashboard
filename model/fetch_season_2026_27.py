"""
fetch_season_2026_27.py
-----------------------
Incremental, resumable pull of 2026-27 REGULAR SEASON shots + shifts.

  * Game list: NHL schedule API (club-schedule-season for all 32 teams), game
    type 2 only, gameState OFF/FINAL, gameDate <= --through. Deliberately NOT
    regular_season_game_ids()/season_game_ids(): both stop at 1312 and 2026-27
    has 1,344 games.
  * Reuses train_xg.fetch_pbp + extract_shots_from_game and
    train_rapm.fetch_shifts + shift_record_to_dict unchanged (imported).
  * Writes (atomically, tmp file + os.replace):
        model/season_cache/shots_20262027.parquet   (train_xg.SHOT_CACHE_COLS)
        model/season_cache/shifts_20262027.parquet  (shift_record_to_dict schema)
        model/game_dates_2026_27.csv                (game_id, game_date)
        model/season_cache/fetch_log_20262027.csv   (per-game source + exclusions)
  * Reruns fetch only games not already in BOTH caches.
  * A game with shots but no shifts (or the reverse) is excluded from both
    caches, logged, and retried on the next run.

Usage: python3 model/fetch_season_2026_27.py --through 2026-12-14 [--workers 8]
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_xg as TX      # noqa: E402  (fetch_pbp, extract_shots_from_game, SHOT_CACHE_COLS)
import train_rapm as TR    # noqa: E402  (fetch_shifts, shift_record_to_dict, NHL_SHIFTS)

SEASON = "20262027"
GID_LO, GID_HI = 2026020001, 2026021344
CACHE = os.path.join(HERE, "season_cache")
SHOTS_OUT = os.path.join(CACHE, f"shots_{SEASON}.parquet")
SHIFTS_OUT = os.path.join(CACHE, f"shifts_{SEASON}.parquet")
LOG_OUT = os.path.join(CACHE, f"fetch_log_{SEASON}.csv")
DATES_OUT = os.path.join(HERE, "game_dates_2026_27.csv")
API = "https://api-web.nhle.com/v1"
SHIFT_COLS = ["game_id", "player_id", "team_id", "team_abbrev", "first_name",
              "last_name", "period", "abs_start", "abs_end"]


def _get_json(url, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, headers=TX.HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.0 * (i + 1))


def completed_games(through: str) -> pd.DataFrame:
    """All completed type-02 games with gameDate <= through, from the schedule API."""
    teams = [t["teamAbbrev"]["default"] for t in _get_json(f"{API}/standings/now")["standings"]]
    if len(teams) != 32:
        raise SystemExit(f"STOP: standings returned {len(teams)} teams, expected 32")
    games = {}
    for a in teams:
        for g in _get_json(f"{API}/club-schedule-season/{a}/{SEASON}")["games"]:
            games[g["id"]] = g
    rows = [(int(k), g["gameDate"]) for k, g in games.items()
            if g["gameType"] == 2 and g["gameState"] in ("OFF", "FINAL")
            and g["gameDate"] <= through and GID_LO <= int(k) <= GID_HI]
    return pd.DataFrame(rows, columns=["game_id", "game_date"]).sort_values("game_id").reset_index(drop=True)


def _fetch_one(gid: int):
    pbp = TX.fetch_pbp(gid)
    shots = TX.extract_shots_from_game(pbp) if pbp else []
    for s in shots:
        s["game_id"] = gid
    # source detection: does the JSON shiftcharts endpoint return records?
    try:
        r = requests.get(TR.NHL_SHIFTS, params={"cayenneExp": f"gameId={gid}"},
                         headers=TR.HEADERS, timeout=15)
        json_n = len(r.json().get("data", [])) if r.ok else 0
    except Exception:
        json_n = 0
    recs = TR.fetch_shifts(gid) or []
    shifts = [d for d in (TR.shift_record_to_dict(x) for x in recs) if d]
    src = "json" if json_n else ("html" if shifts else "none")
    return gid, shots, shifts, src


def _atomic_parquet(df: pd.DataFrame, path: str):
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_csv(df: pd.DataFrame, path: str):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run(through: str, workers: int = 8) -> dict:
    os.makedirs(CACHE, exist_ok=True)
    sched = completed_games(through)
    old_shots = pd.read_parquet(SHOTS_OUT) if os.path.exists(SHOTS_OUT) else pd.DataFrame(columns=TX.SHOT_CACHE_COLS)
    old_shifts = pd.read_parquet(SHIFTS_OUT) if os.path.exists(SHIFTS_OUT) else pd.DataFrame(columns=SHIFT_COLS)
    old_log = pd.read_csv(LOG_OUT) if os.path.exists(LOG_OUT) else pd.DataFrame(
        columns=["game_id", "game_date", "status", "shift_source", "n_shots", "n_shifts", "checked_at"])
    have = set(old_shots.game_id.astype(int)) & set(old_shifts.game_id.astype(int))
    # Any game present in only one cache (should not happen) is dropped from both and refetched.
    stray = (set(old_shots.game_id.astype(int)) | set(old_shifts.game_id.astype(int))) - have
    if stray:
        old_shots = old_shots[~old_shots.game_id.isin(stray)]
        old_shifts = old_shifts[~old_shifts.game_id.isin(stray)]
    todo = [int(g) for g in sched.game_id if int(g) not in have]
    print(f"schedule: {len(sched)} completed games through {through}; cached {len(have)}; to fetch {len(todo)}", flush=True)

    new_shots, new_shifts, log_rows = [], [], []
    dates = dict(zip(sched.game_id.astype(int), sched.game_date))
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, g): g for g in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            g = futs[fut]
            try:
                gid, shots, shifts, src = fut.result()
            except Exception as e:  # network failure -> treat as exclusion, retry next run
                gid, shots, shifts, src = g, [], [], f"error:{type(e).__name__}"
            ok = bool(shots) and bool(shifts)
            status = "ok" if ok else ("no_shifts" if shots else ("no_shots" if shifts else "no_data"))
            log_rows.append(dict(game_id=gid, game_date=dates[gid], status=status, shift_source=src,
                                 n_shots=len(shots), n_shifts=len(shifts), checked_at=now))
            if ok:
                new_shots.extend(shots)
                new_shifts.extend(shifts)
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} games  {time.time()-t0:.0f}s", flush=True)

    ns = pd.DataFrame(new_shots, columns=TX.SHOT_CACHE_COLS) if new_shots else pd.DataFrame(columns=TX.SHOT_CACHE_COLS)
    nh = pd.DataFrame(new_shifts, columns=SHIFT_COLS) if new_shifts else pd.DataFrame(columns=SHIFT_COLS)
    shots_all = pd.concat([old_shots, ns], ignore_index=True) if len(old_shots) else ns
    shifts_all = pd.concat([old_shifts, nh], ignore_index=True) if len(old_shifts) else nh
    # stable order: by game, then the within-game order produced by the extractors
    shots_all = shots_all.sort_values("game_id", kind="stable").reset_index(drop=True)
    shifts_all = shifts_all.sort_values("game_id", kind="stable").reset_index(drop=True)
    for c, t in [("game_id", "int64"), ("shooter_id", "int64"), ("abs_secs", "int64")]:
        shots_all[c] = shots_all[c].astype(t)
    for c in ["game_id", "player_id", "team_id", "period", "abs_start", "abs_end"]:
        shifts_all[c] = shifts_all[c].astype("int64")
    assert set(shots_all.game_id) == set(shifts_all.game_id), "shots/shifts game sets differ"

    _atomic_parquet(shots_all, SHOTS_OUT)
    _atomic_parquet(shifts_all, SHIFTS_OUT)
    included = sorted(set(shots_all.game_id.astype(int)))
    all_dates = dict(zip(old_log.game_id.astype(int), old_log.game_date)) if len(old_log) else {}
    all_dates.update(dates)
    _atomic_csv(pd.DataFrame({"game_id": included, "game_date": [all_dates[g] for g in included]}), DATES_OUT)
    # log: keep latest row per game
    log = pd.concat([old_log, pd.DataFrame(log_rows)], ignore_index=True) if log_rows else old_log
    log = log.drop_duplicates("game_id", keep="last").sort_values("game_id")
    _atomic_csv(log, LOG_OUT)

    excl = [r for r in log_rows if r["status"] != "ok"]
    src_counts = pd.Series([r["shift_source"] for r in log_rows if r["status"] == "ok"]).value_counts().to_dict()
    summary = dict(through=through, completed=len(sched), fetched_now=len(todo), included=len(included),
                   excluded_now=[(r["game_id"], r["status"]) for r in excl],
                   shift_source_counts_this_run=src_counts,
                   shots=len(shots_all), shifts=len(shifts_all))
    print("SUMMARY", summary, flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", required=True, help="last game date to include, YYYY-MM-DD")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run(a.through, a.workers)
