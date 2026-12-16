"""
update_player_meta_2026_27.py
-----------------------------
Phase 2 step 2. Append-only update of the shared player lookups from the NHL API
player-landing endpoint, for players who appear in the 2026-27 caches:

  * model/player_handedness.csv  (player_id, shoots)  - every missing 2026-27 SHOOTER
    (same population the file already covers: shooters, incl. the odd goalie shot).
  * model/player_positions.csv   (player_id, position, full_name) - every missing
    2026-27 SKATER. The file holds skaters only (no G rows), so goalies are not added.

Existing rows are never modified; new rows are appended, and the files are written
atomically. Goalie ids found via the API are cached in
model/season_cache/goalie_ids_20262027.json (used to re-validate the 180 s goalie
shift rule; gitignored).

Usage: python3 model/update_player_meta_2026_27.py
"""
from __future__ import annotations
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://api-web.nhle.com/v1"
UA = {"User-Agent": "Mozilla/5.0 (analytics-rebuild)"}
HAND = os.path.join(HERE, "player_handedness.csv")
POS = os.path.join(HERE, "player_positions.csv")
SHOTS = os.path.join(HERE, "season_cache", "shots_20262027.parquet")
SHIFTS = os.path.join(HERE, "season_cache", "shifts_20262027.parquet")
GOALIES = os.path.join(HERE, "season_cache", "goalie_ids_20262027.json")


def landing(pid: int):
    for i in range(4):
        try:
            r = requests.get(f"{API}/player/{pid}/landing", headers=UA, timeout=15)
            if r.status_code == 404:
                return pid, None
            r.raise_for_status()
            d = r.json()
            return pid, dict(position=d.get("position"), shoots=d.get("shootsCatches"),
                             full_name=f"{d['firstName']['default']} {d['lastName']['default']}")
        except Exception:
            time.sleep(1.0 * (i + 1))
    return pid, None


def _append_atomic(path: str, existing: pd.DataFrame, new: pd.DataFrame):
    out = pd.concat([existing, new[existing.columns]], ignore_index=True)
    # guard: existing rows byte-identical in the same positions
    assert out.iloc[:len(existing)].equals(existing), f"{path}: existing rows changed"
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run() -> dict:
    shots = pd.read_parquet(SHOTS, columns=["shooter_id"])
    shifts = pd.read_parquet(SHIFTS, columns=["player_id"])
    shooters = set(shots.shooter_id.astype(int)) - {0}
    players = set(shifts.player_id.astype(int))
    hand = pd.read_csv(HAND)
    pos = pd.read_csv(POS)
    goalie_cache = set(json.load(open(GOALIES))) if os.path.exists(GOALIES) else set()

    need_hand = sorted(shooters - set(hand.player_id.astype(int)))
    need_pos = sorted((players | shooters) - set(pos.player_id.astype(int)) - goalie_cache)
    lookup = sorted(set(need_hand) | set(need_pos))
    with ThreadPoolExecutor(max_workers=8) as ex:
        info = dict(ex.map(landing, lookup))
    failed = [p for p in lookup if info.get(p) is None]

    goalies = goalie_cache | {p for p, d in info.items() if d and d["position"] == "G"}
    new_hand = pd.DataFrame([{"player_id": p, "shoots": info[p]["shoots"]} for p in need_hand
                             if info.get(p) and info[p]["shoots"] in ("L", "R")])
    new_pos = pd.DataFrame([{"player_id": p, "position": info[p]["position"], "full_name": info[p]["full_name"]}
                            for p in need_pos if info.get(p) and info[p]["position"] in ("C", "L", "R", "D")])
    if len(new_hand):
        _append_atomic(HAND, hand, new_hand)
    if len(new_pos):
        _append_atomic(POS, pos, new_pos)
    tmp = GOALIES + ".tmp"
    json.dump(sorted(goalies), open(tmp, "w"))
    os.replace(tmp, GOALIES)
    summary = dict(handedness_added=len(new_hand), positions_added=len(new_pos),
                   goalies_known=len(goalies), lookups=len(lookup), failed=failed)
    print("SUMMARY", summary, flush=True)
    return summary


if __name__ == "__main__":
    run()
