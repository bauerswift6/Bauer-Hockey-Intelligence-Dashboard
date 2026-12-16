"""Team special-teams xG for the display season, built from our own stints.

Power play  = stints where the team has 5 skaters and the opponent 4 (5v4).
Penalty kill = stints where the team has 4 skaters and the opponent 5 (4v5).
Stints with an empty net or two goalies flagged are left out, so a delayed
penalty or a pulled goalie never counts as PP or PK time. Stint xG is the
frozen xG v2 model (the same per-stint xG the 5v5 tables use); time is stint
duration. Goals are the goals recorded in those stints.

Official PP% and PK% come from the NHL stats API, filtered to games on or
before the data-through date, and are stored alongside (counting stats only).

    build(stints_path, game_teams, teamabbr) -> DataFrame
    nhl_official(through) -> DataFrame (team, nhl_gp, pp_pct, pk_pct, ...)
    compare_moneypuck(df) -> DataFrame (validation only; never an input)
"""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
from collections import defaultdict

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (hockey-hub season refresh)"}
STATS = "https://api.nhle.com/stats/rest/en"
SEASON = "20262027"
MP_TEAMS = "https://moneypuck.com/moneypuck/playerData/seasonSummary/2026/regular/teams.csv"


def _get(url: str, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def build(stints_path: str, game_teams: dict, teamabbr: dict) -> pd.DataFrame:
    st = pd.read_parquet(stints_path, columns=[
        "game_id", "duration_secs", "home_skaters", "away_skaters", "home_empty_net",
        "away_empty_net", "flag_two_goalies", "flag_empty_side",
        "home_goals", "away_goals", "home_xg", "away_xg"])
    ok = ~(st.home_empty_net | st.away_empty_net | st.flag_two_goalies | st.flag_empty_side)
    st = st[ok]
    acc = defaultdict(lambda: defaultdict(float))
    games = defaultdict(set)
    for r in st.itertuples(index=False):
        ht, at = game_teams.get(int(r.game_id), (-1, -1))
        games[ht].add(r.game_id); games[at].add(r.game_id)
        d = r.duration_secs
        if r.home_skaters == 5 and r.away_skaters == 4:      # home PP, away PK
            pp, pk, xf, gf = ht, at, r.home_xg, r.home_goals
        elif r.home_skaters == 4 and r.away_skaters == 5:    # away PP, home PK
            pp, pk, xf, gf = at, ht, r.away_xg, r.away_goals
        else:
            continue
        acc[pp]["pp_secs"] += d; acc[pp]["pp_xgf"] += xf; acc[pp]["pp_gf"] += gf
        acc[pk]["pk_secs"] += d; acc[pk]["pk_xga"] += xf; acc[pk]["pk_ga"] += gf

    def per60(x, s):
        return round(x / (s / 3600.0), 3) if s > 0 else None

    rows = []
    for tid, gs in games.items():
        if tid < 0:
            continue
        a = acc.get(tid, {})
        pps, pks = a.get("pp_secs", 0.0), a.get("pk_secs", 0.0)
        rows.append({
            "team": teamabbr.get(int(tid), str(tid)), "model_gp": len(gs),
            "pp_toi_min": round(pps / 60, 1), "pp_xgf": round(a.get("pp_xgf", 0.0), 4),
            "pp_gf": int(a.get("pp_gf", 0)), "pp_xgf_60": per60(a.get("pp_xgf", 0.0), pps),
            "pp_gf_60": per60(a.get("pp_gf", 0), pps),
            "pk_toi_min": round(pks / 60, 1), "pk_xga": round(a.get("pk_xga", 0.0), 4),
            "pk_ga": int(a.get("pk_ga", 0)), "pk_xga_60": per60(a.get("pk_xga", 0.0), pks),
            "pk_ga_60": per60(a.get("pk_ga", 0), pks),
        })
    return pd.DataFrame(rows).sort_values("team").reset_index(drop=True)


def nhl_official(through: str) -> pd.DataFrame:
    """Official PP% / PK% (and GP) per team, regular season, games <= through."""
    tri = {int(t["id"]): t["triCode"] for t in json.loads(_get(f"{STATS}/team"))["data"]}
    exp = f'seasonId={SEASON} and gameTypeId=2 and gameDate<="{through} 23:59:59"'
    q = urllib.parse.urlencode({"isAggregate": "false", "isGame": "false", "limit": 50,
                                "sort": json.dumps([{"property": "teamId", "direction": "ASC"}]),
                                "cayenneExp": exp})
    rows = json.loads(_get(f"{STATS}/team/summary?{q}"))["data"]
    return pd.DataFrame([{
        "team": tri[int(r["teamId"])], "nhl_gp": int(r["gamesPlayed"]),
        "pp_pct": round(100 * float(r["powerPlayPct"]), 1) if r.get("powerPlayPct") is not None else None,
        "pk_pct": round(100 * float(r["penaltyKillPct"]), 1) if r.get("penaltyKillPct") is not None else None,
    } for r in rows])


def compare_moneypuck(df: pd.DataFrame, threshold: float = 0.20) -> pd.DataFrame:
    """Validation only: our PP xGF/60 and PK xGA/60 vs MoneyPuck 5on4 / 4on5."""
    mp = pd.read_csv(io.BytesIO(_get(MP_TEAMS)))
    pp = mp[mp.situation == "5on4"].set_index("team")
    pk = mp[mp.situation == "4on5"].set_index("team")
    out = []
    for r in df.itertuples(index=False):
        if r.team not in pp.index:
            continue
        mpp = pp.loc[r.team, "xGoalsFor"] / (pp.loc[r.team, "iceTime"] / 3600)
        mpk = pk.loc[r.team, "xGoalsAgainst"] / (pk.loc[r.team, "iceTime"] / 3600)
        out.append({"team": r.team,
                    "pp_xgf_60": r.pp_xgf_60, "mp_pp_xgf_60": round(mpp, 3),
                    "pp_diff_pct": round(100 * (r.pp_xgf_60 / mpp - 1), 1),
                    "pp_toi_min": r.pp_toi_min, "mp_pp_toi_min": round(pp.loc[r.team, "iceTime"] / 60, 1),
                    "pk_xga_60": r.pk_xga_60, "mp_pk_xga_60": round(mpk, 3),
                    "pk_diff_pct": round(100 * (r.pk_xga_60 / mpk - 1), 1),
                    "pk_toi_min": r.pk_toi_min, "mp_pk_toi_min": round(pk.loc[r.team, "iceTime"] / 60, 1)})
    c = pd.DataFrame(out)
    c["flag"] = (c.pp_diff_pct.abs() > 100 * threshold) | (c.pk_diff_pct.abs() > 100 * threshold)
    return c
