"""Games-played check for 2026-27: model vs NHL API vs MoneyPuck.

Model GP is counted from the included games (model/game_dates_2026_27.csv):
skaters from the shift cache, goalies from gsax_2026_27_display.csv. The NHL
API GP comes from the stats REST summaries filtered to games on or before
--through. MoneyPuck GP comes from its season summary CSVs (counts only).

Exits non-zero on any model-vs-NHL-API mismatch. A MoneyPuck mismatch also
fails unless --mp-optional is given (MoneyPuck can lag or lead by a day).

    python3 model/verify_gp_2026_27.py --through 2026-12-15
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEASON = "20262027"
MP = "https://moneypuck.com/moneypuck/playerData/seasonSummary/2026/regular/{}.csv"
STATS = "https://api.nhle.com/stats/rest/en/{}/summary"
UA = {"User-Agent": "Mozilla/5.0 (hockey-hub season refresh)"}


def _get(url: str, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def nhl_gp(kind: str, through: str) -> dict[int, int]:
    """player_id -> GP from the NHL stats API (regular season, games <= through)."""
    exp = (f'seasonId={SEASON} and gameTypeId=2 and gameDate<="{through} 23:59:59"')
    out, start = {}, 0
    while True:
        # A stable sort key is required: without it, pages overlap and players go missing.
        q = urllib.parse.urlencode({"isAggregate": "false", "isGame": "false",
                                    "sort": json.dumps([{"property": "playerId", "direction": "ASC"}]),
                                    "start": start, "limit": 100, "cayenneExp": exp})
        d = json.loads(_get(f"{STATS.format(kind)}?{q}"))
        rows = d.get("data", [])
        for r in rows:
            out[int(r["playerId"])] = int(r["gamesPlayed"])
        start += len(rows)
        if not rows or start >= int(d.get("total", 0)):
            break
    return out


def mp_gp(kind: str) -> dict[int, int]:
    df = pd.read_csv(io.BytesIO(_get(MP.format(kind))))
    df = df[df["situation"] == "all"]
    return dict(zip(df["playerId"].astype(int), df["games_played"].astype(int)))


def model_gp() -> tuple[dict[int, int], dict[int, int]]:
    games = set(pd.read_csv(os.path.join(HERE, "game_dates_2026_27.csv"))["game_id"].astype(int))
    sh = pd.read_parquet(os.path.join(HERE, "season_cache", "shifts_20262027.parquet"),
                         columns=["game_id", "player_id"])
    sh = sh[sh["game_id"].isin(games)]
    gs = pd.read_csv(os.path.join(HERE, "gsax_2026_27_display.csv"))
    goalies = dict(zip(gs["player_id"].astype(int), gs["games_played"].astype(int)))
    sk = sh[~sh["player_id"].isin(goalies)].groupby("player_id")["game_id"].nunique()
    return {int(k): int(v) for k, v in sk.items()}, goalies


def compare(name, model, ref):
    keys = set(model) | set(ref)
    bad = sorted((k, model.get(k), ref.get(k)) for k in keys if model.get(k) != ref.get(k))
    return {"players": len(keys), "mismatches": len(bad), "examples": bad[:15]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", required=True)
    ap.add_argument("--mp-optional", action="store_true")
    a = ap.parse_args()
    m_sk, m_g = model_gp()
    res = {
        "skaters_vs_nhl": compare("skaters", m_sk, nhl_gp("skater", a.through)),
        "goalies_vs_nhl": compare("goalies", m_g, nhl_gp("goalie", a.through)),
        "skaters_vs_mp": compare("skaters", m_sk, mp_gp("skaters")),
        "goalies_vs_mp": compare("goalies", m_g, mp_gp("goalies")),
    }
    print(json.dumps(res, indent=1))
    fail = res["skaters_vs_nhl"]["mismatches"] or res["goalies_vs_nhl"]["mismatches"]
    if not a.mp_optional:
        fail = fail or res["skaters_vs_mp"]["mismatches"] or res["goalies_vs_mp"]["mismatches"]
    print("GP CHECK:", "FAIL" if fail else "PASS")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
