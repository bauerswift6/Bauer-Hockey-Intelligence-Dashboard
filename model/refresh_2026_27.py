"""
refresh_2026_27.py
------------------
One command for the in-season 2026-27 refresh:

  1. fetch_season_2026_27.run(--through)       shots + shifts caches, game dates
  2. update_player_meta_2026_27.run()          append-only handedness / positions
  3. season_chain.run_chain(...)               enriched -> features -> xG v2 / SOG xG
                                               -> stints -> 5v5 RAPM -> ST RAPM -> QoC/QoT
                                               -> GSAX -> skater/team xG -> xGAR v2
  4. RAPM: plain ridge (kappa=0, no prior), lambda by game-grouped CV on 2026-27
  5. display tables + model/season_meta_2026_27.json, including the split-half
     reliability of the RAPM (rapm_reliability_2026_27.run on the staged stints).
     rapm_early_sample is carried over from the previous meta (default True):
     only a person turns the Early sample tag off.
     RAPM rank floor = max(200, 500 * mean team GP / 84) 5v5 minutes;
     QoC/QoT small-sample flag at 200 5v5 minutes.

Steps 3-5 write into a staging folder (model/.staging_2026_27_*). The run stops on
the first failure, and the model/ files are replaced ONLY if every step and gate
passes. Gates: included games == completed games minus logged exclusions; no
non-2026-27-regular-season game ids; 180 s goalie rule agrees with NHL API
positions; goalie attribution vs NHL API >= 99%; total xG within 3% of goals for
both xG models (no rescaling). A lambda on a grid edge is flagged, not fatal.

Usage: python3 model/refresh_2026_27.py --through 2026-12-14
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_season_2026_27 as F          # noqa: E402
import update_player_meta_2026_27 as M    # noqa: E402
import season_chain as C                  # noqa: E402
import rapm_reliability_2026_27 as REL    # noqa: E402
import team_st_2026_27 as TS              # noqa: E402

KEY = "2026_27"
GID = (2026020001, 2026021344)
XG_GATE_PCT = 3.0
PROMOTE = [
    "shots_enriched_2026_27.parquet", "xg_features_2026_27.parquet",
    "shots_xg_2026_27_v2.parquet", "shots_xg_sog_2026_27.parquet", "rapm_stints_2026_27.parquet",
    "rapm_5v5_2026_27.csv", "rapm_st_2026_27.csv", "qoc_qot_5v5_2026_27.csv", "gsax_2026_27.csv",
    "skater_xg_2026_27.csv", "team_xg_2026_27.csv", "xgar_v2_2026_27.csv",
    "gsax_2026_27_display.csv", "qoc_qot_5v5_2026_27_display.csv", "rapm_display_2026_27.csv",
    "team_st_xg_2026_27.csv",
    "season_meta_2026_27.json",       # last: the app reads the data-through date from it
]


def rank_floor(n_games: int) -> tuple[float, float]:
    mean_gp = 2 * n_games / 32
    return max(200.0, 500.0 * mean_gp / 84.0), mean_gp


def xg_calibration(out_dir: str) -> dict:
    """Total xG vs goals on the SAME shots, both models, overall + by shot type."""
    xf = pd.read_parquet(os.path.join(out_dir, f"xg_features_{KEY}.parquet"))
    kept = xf[xf.train_drop_reason.isna()].reset_index(drop=True)
    v2 = pd.read_parquet(os.path.join(out_dir, f"shots_xg_{KEY}_v2.parquet"))
    key = ["game_id", "abs_secs", "shooter_id"]
    assert len(kept) == len(v2) and (kept[key].values == v2[key].values).all()
    kept["xg"] = v2.xg_v2.to_numpy()
    cfg_like = type("X", (), {"p": lambda self, n: os.path.join(out_dir, n), "key": KEY})()
    sog = C._sog_frame(cfg_like)
    s = pd.read_parquet(os.path.join(out_dir, f"shots_xg_sog_{KEY}.parquet"))
    assert len(sog) == len(s) and (sog[key].values == s[key].values).all()
    sog["xg"] = s.xg_sog.to_numpy()
    res = {}
    for name, d in [("xg_v2", kept), ("xg_sog", sog)]:
        g = int(d.is_goal.sum()); x = float(d.xg.sum())
        by = {}
        for st, sub in d.groupby("shot_type_id"):
            gg = int(sub.is_goal.sum()); xx = float(sub.xg.sum())
            by[C.V2.LAB.get(int(st), str(st))] = dict(n=len(sub), goals=gg, xg=round(xx, 1),
                                                       pct=round((xx - gg) / gg * 100, 1) if gg else None)
        res[name] = dict(n=len(d), goals=g, xg=round(x, 1), pct=round((x - g) / g * 100, 2), by_shot_type=by)
    return res


def run(through: str, workers: int = 8, skip_fetch: bool = False) -> dict:
    t0 = time.time()
    log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
    fetch = None if skip_fetch else F.run(through, workers)
    log("step 1 fetch", fetch)
    meta_upd = M.run()
    log("step 2 player meta", meta_upd)

    dates = pd.read_csv(F.DATES_OUT)
    flog = pd.read_csv(F.LOG_OUT)
    sched = F.completed_games(through)
    games = sorted(int(g) for g in dates[dates.game_date <= through].game_id)
    excluded = sorted(int(g) for g in flog[(flog.status != "ok") & (flog.game_date <= through)].game_id)
    expected = sorted(set(sched.game_id.astype(int)) - set(excluded))
    if games != expected:
        raise SystemExit(f"STOP: included games {len(games)} != completed {len(sched)} - excluded {len(excluded)}")
    floor, mean_gp = rank_floor(len(sched))
    goalie_ids = set(json.load(open(M.GOALIES)))

    staging = tempfile.mkdtemp(prefix=".staging_2026_27_", dir=HERE)
    try:
        cfg = C.Cfg(key=KEY, gid=GID, shots_src=F.SHOTS_OUT, shifts_src=[F.SHIFTS_OUT],
                    dates_path=F.DATES_OUT, out_dir=staging, games=games,
                    kappa_5v5=0.0, kappa_st=0.0, prior_key=None, include_prior_cols=False,
                    rank_floor_min=floor, small_sample_min=200.0, verify_goalies_api=True)
        R = C.run_chain(cfg, goalie_ids=goalie_ids, log=log)

        # ---- gates ----
        gr = R["goalie_rule"]
        if gr["rule_not_api"] or gr["api_not_rule"]:
            raise SystemExit(f"STOP: 180 s goalie rule disagrees with API positions: {gr}")
        for f in [f"shots_enriched_{KEY}.parquet", f"rapm_stints_{KEY}.parquet", f"xg_features_{KEY}.parquet"]:
            gids = set(pd.read_parquet(os.path.join(staging, f), columns=["game_id"]).game_id.astype(int))
            bad = [g for g in gids if not (GID[0] <= g <= GID[1])]
            if bad or gids != set(games):
                raise SystemExit(f"STOP: {f}: {len(bad)} out-of-range ids, {len(gids)} games vs {len(games)} expected")
        cal = xg_calibration(staging)
        log("xG calibration", {k: (v["xg"], v["goals"], v["pct"]) for k, v in cal.items()})
        for k, v in cal.items():
            if abs(v["pct"]) > XG_GATE_PCT:
                raise SystemExit(f"STOP: {k} total xG {v['xg']} vs goals {v['goals']} ({v['pct']:+.2f}%) > {XG_GATE_PCT}%")

        # ---- team special teams (5v4 / 4v5 stints) + official NHL PP% / PK% ----
        data_through = max(dates[dates.game_id.isin(games)].game_date)
        tst = TS.build(os.path.join(staging, f"rapm_stints_{KEY}.parquet"),
                       C.T.game_teams(cfg.reg), C.team_abbrevs(cfg))
        off = TS.nhl_official(data_through)
        tst = tst.merge(off, on="team", how="outer")
        bad_gp = tst[tst.model_gp != tst.nhl_gp]
        if len(tst) != 32 or len(bad_gp) or tst[["pp_xgf_60", "pk_xga_60", "pp_pct", "pk_pct"]].isna().any().any():
            raise SystemExit(f"STOP: team special teams check failed: {len(tst)} teams, "
                             f"GP mismatches {bad_gp[['team', 'model_gp', 'nhl_gp']].to_dict('records')}")
        tst.to_csv(os.path.join(staging, f"team_st_xg_{KEY}.csv"), index=False)
        log("team special teams", {"teams": len(tst), "pp_xgf_60_mean": round(tst.pp_xgf_60.mean(), 3),
                                    "pk_xga_60_mean": round(tst.pk_xga_60.mean(), 3)})

        # ---- split-half reliability of the RAPM just built (recomputed every refresh) ----
        rel = REL.run(os.path.join(staging, f"rapm_stints_{KEY}.parquet"),
                      os.path.join(staging, "rapm_reliability.json"))
        log("split-half reliability", rel["summary"])
        # The "Early sample" tag is a manual decision: carry the previous value over,
        # default True. A refresh never clears it.
        prev_path = os.path.join(HERE, f"season_meta_{KEY}.json")
        prev = json.load(open(prev_path)) if os.path.exists(prev_path) else {}
        early = prev.get("rapm_early_sample", True)

        meta = dict(season="20262027", season_label="2026-27", game_type="regular",
                    data_through=max(dates[dates.game_id.isin(games)].game_date),
                    through_arg=through, games_included=len(games), games_completed=len(sched),
                    games_excluded=excluded, mean_team_gp=round(mean_gp, 2),
                    rapm_rank_floor_5v5_min=round(floor, 1), qoc_qot_small_sample_min=200,
                    rapm=dict(kappa_5v5=0.0, kappa_st=0.0, prior=None,
                              lambda_5v5=R["rapm_5v5"]["lam"], lambda_5v5_edge=R["rapm_5v5"]["lam_edge"],
                              lambda_st=R["rapm_st"]["lam"], lambda_st_edge=R["rapm_st"]["lam_edge"]),
                    xg_models="frozen xg_model_2025_26_v2.json / xg_sog_model_2025_26.json (season feature 2025)",
                    xg_calibration={k: dict(xg=v["xg"], goals=v["goals"], pct=v["pct"]) for k, v in cal.items()},
                    goalie_attribution_api_agreement=R["gsax"]["verify"]["rate"],
                    ranked_skaters=R["display"]["rapm_ranked"],
                    rapm_skaters_5v5=R["rapm_5v5"]["players"], rapm_skaters_st=R["rapm_st"]["players"],
                    rapm_early_sample=early,
                    rapm_reliability=dict(method="split-half, random game halves", n_splits=rel["n_splits"],
                                          seed=rel["seed"], games=rel["games"],
                                          min_5v5_min_each_half=rel["min_5v5_min"],
                                          min_st_min_each_half=rel["min_st_min"],
                                          data_through=max(dates[dates.game_id.isin(games)].game_date),
                                          **rel["summary"]),
                    generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        json.dump(meta, open(os.path.join(staging, f"season_meta_{KEY}.json"), "w"), indent=2)

        # ---- promote (only reached if every step passed) ----
        for f in PROMOTE:
            os.replace(os.path.join(staging, f), os.path.join(HERE, f))
        log("promoted", len(PROMOTE), "files to model/")
        R["meta"] = meta
        R["calibration"] = cal
        return R
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", required=True, help="last game date to include, YYYY-MM-DD")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-fetch", action="store_true", help="use the existing caches as-is")
    a = ap.parse_args()
    run(a.through, a.workers, a.skip_fetch)
