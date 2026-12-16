"""
verify_phase2_2026_27.py
------------------------
Read-only checks on the promoted 2026-27 outputs:
  * games in output = completed - logged exclusions; zero non-2026-27-regular ids
  * five-player table: GP, goals, ixG, on-ice xGF%, RAPM, xGAR
      GP and goals vs the NHL API game logs (<= data-through date); goal gaps
      explained by empty-net goals; ixG vs MoneyPuck I_F_xGoals (flag > 20%)
  * data-quality flags by shift source (JSON vs HTML fallback)

Usage: python3 model/verify_phase2_2026_27.py --mp-skaters <MoneyPuck 2026 skaters.csv>
"""
from __future__ import annotations
import argparse
import json
import os

import pandas as pd
import requests
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_xg as TX  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://api-web.nhle.com/v1"
UA = {"User-Agent": "Mozilla/5.0 (analytics-rebuild)"}
FIVE = {"McDavid": 8478402, "Kucherov": 8476453, "MacKinnon": 8477492,
        "Brady Tkachuk": 8480801, "Mark Stone": 8475913}
m = lambda n: os.path.join(HERE, n)


def api_log(pid, through):
    d = requests.get(f"{API}/player/{pid}/game-log/20262027/2", headers=UA, timeout=20).json()
    g = [x for x in d.get("gameLog", []) if x["gameDate"] <= through]
    return len(g), sum(x.get("goals", 0) for x in g), {int(x["gameId"]) for x in g}, \
        [int(x["gameId"]) for x in g if x.get("goals", 0) > 0]


def api_en_goals(pid, goal_games):
    """Empty-net goals by the player, from play-by-play situationCode with the same
    rule train_xg.extract_shots_from_game uses to drop empty-net shots."""
    n = 0
    for gid in goal_games:
        pbp = TX.fetch_pbp(gid)
        home = (pbp.get("homeTeam") or {}).get("id")
        for p in pbp.get("plays", []):
            d = p.get("details") or {}
            if p.get("typeDescKey") == "goal" and d.get("scoringPlayerId") == pid \
                    and (p.get("periodDescriptor") or {}).get("periodType") != "SO":
                if TX.situation_code_indicates_empty_net(p.get("situationCode"), d.get("eventOwnerTeamId") == home):
                    n += 1
    return n


def main(mp_path, out=None):
    meta = json.load(open(m("season_meta_2026_27.json")))
    through = meta["data_through"]
    st = pd.read_parquet(m("rapm_stints_2026_27.parquet"))
    en = pd.read_parquet(m("shots_enriched_2026_27.parquet"))
    sk = pd.read_csv(m("skater_xg_2026_27.csv")).set_index("player_id")
    rd = pd.read_csv(m("rapm_display_2026_27.csv")).set_index("player_id")
    xr = pd.read_csv(m("xgar_v2_2026_27.csv")).set_index("player_id")
    mp = pd.read_csv(mp_path); mp = mp[mp.situation == "all"].set_index("playerId")
    flog = pd.read_csv(m("season_cache/fetch_log_20262027.csv"))
    dates = pd.read_csv(m("game_dates_2026_27.csv"))

    print("## Games")
    ids = {f: set(pd.read_parquet(m(f), columns=["game_id"]).game_id.astype(int))
           for f in ["shots_enriched_2026_27.parquet", "xg_features_2026_27.parquet",
                     "rapm_stints_2026_27.parquet", "shots_xg_2026_27_v2.parquet", "shots_xg_sog_2026_27.parquet"]}
    excl = flog[(flog.status != "ok") & (flog.game_date <= through)]
    print(f"completed {meta['games_completed']}, logged exclusions {len(excl)}, included {meta['games_included']}")
    for f, s in ids.items():
        bad = [g for g in s if not (2026020001 <= g <= 2026021344)]
        print(f"  {f}: {len(s)} games, id range {min(s)}-{max(s)}, out-of-range/2025/playoff ids: {len(bad)}")

    print("\n## Five players")
    onice = {}
    for col in ("home_skater_ids", "away_skater_ids"):
        for gid, lst in zip(st.game_id, st[col]):
            for p in lst:
                onice.setdefault(int(p), set()).add(int(gid))
    rows = []
    for nm, pid in FIVE.items():
        gp_api, g_api, games_api, goal_games = api_log(pid, through)
        en_goals = api_en_goals(pid, goal_games)   # absent from our shots by design
        s = sk.loc[pid] if pid in sk.index else None
        r = rd.loc[pid] if pid in rd.index else None
        mp_ixg = float(mp.loc[pid, "I_F_xGoals"]) if pid in mp.index else None
        ixg = float(s.ixg) if s is not None else None
        gap = (ixg - mp_ixg) / mp_ixg * 100 if (ixg is not None and mp_ixg) else None
        gp_mine = len(onice.get(pid, set()))
        rows.append(dict(
            player=nm, gp=gp_mine, gp_api=gp_api, gp_ok=gp_mine == gp_api,
            gp_missing=sorted(games_api - onice.get(pid, set())), gp_extra=sorted(onice.get(pid, set()) - games_api),
            goals=int(s.goals) if s is not None else None, goals_api=g_api, en_goals_api=en_goals,
            goals_ok=(int(s.goals) == g_api - en_goals) if s is not None else None,
            ixg=round(ixg, 2) if ixg is not None else None, ixg_mp=round(mp_ixg, 2) if mp_ixg else None,
            ixg_gap_pct=round(gap, 1) if gap is not None else None, ixg_flag=(abs(gap) > 20) if gap is not None else None,
            xgf_pct_5v5=s.xgf_pct_5v5 if s is not None else None, xgf_pct_all=s.xgf_pct if s is not None else None,
            toi_5v5=r.toi_min_5v5 if r is not None else None,
            rapm_off=round(r.offense, 3) if r is not None else None, rapm_def=round(r.defense, 3) if r is not None else None,
            rapm_total=round(r.total, 3) if r is not None else None,
            rank=(int(r.rank_total) if r is not None and pd.notna(r.rank_total) else None),
            pp_off=round(r.pp_offense, 3) if r is not None and pd.notna(r.pp_offense) else None,
            pk_def=round(r.pk_defense, 3) if r is not None and pd.notna(r.pk_defense) else None,
            xgar=float(xr.loc[pid, "xgar"]) if pid in xr.index else None))
    for r in rows:
        print(json.dumps(r, default=str))

    print("\n## Data quality by shift source")
    src = dict(zip(flog.game_id.astype(int), flog.shift_source))
    en["src"] = en.game_id.map(src)
    q = en.groupby("src").agg(shots=("game_id", "size"), games=("game_id", "nunique"),
                              shooter_not_onice=("flag_shooter_not_onice", "mean"),
                              skaters_gt6=("flag_skaters_gt6", "mean"),
                              no_shifts_for=("flag_no_shifts_for", "mean"),
                              goalie_null=("goalie_id", lambda s: s.isna().mean()))
    print(q.round(5).to_string())
    stt = st.assign(src=st.game_id.map(src))
    print(stt.groupby("src").agg(stints=("game_id", "size"), two_goalies=("flag_two_goalies", "mean"),
                                 empty_side=("flag_empty_side", "mean"),
                                 secs_per_game=("duration_secs", lambda s: s.sum() / stt.loc[s.index, "game_id"].nunique())).round(4).to_string())
    if out:
        json.dump(dict(five=rows), open(out, "w"), indent=2, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mp-skaters", required=True)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()
    main(a.mp_skaters, a.out)
