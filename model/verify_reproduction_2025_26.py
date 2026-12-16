"""
verify_reproduction_2025_26.py
------------------------------
Regression test for season_chain.py: run the new modules on 2025-26 into a temp
folder and compare with the existing 2025-26 outputs (read-only).

Reproduction settings (as originally built): kappa 5v5 = 0.75, kappa ST = 0.75,
plain-ridge 2024-25 prior rebuilt from rapm_stints_2024_25.parquet, RAPM rank floor
500, saved OUT-OF-FOLD xG scores (shots_xg_2025_26_v2 / shots_xg_sog_2025_26), and
the player lookups as committed on origin/main (passed with --lookups).

The enrichment step deliberately takes the NEW input path (season cache instead of
shots_augmented, old "xg" column set to NaN), so the comparison skips only the
old-model columns xg / xg_old.

Usage: python3 model/verify_reproduction_2025_26.py --out <tmpdir> --lookups <dir>
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import season_chain as C   # noqa: E402

FILES = [  # (existing file in model/, new file name, sort key, skip columns)
    ("shots_enriched_2025_26.parquet", "shots_enriched_2025_26.parquet", None, {"xg"}),
    ("xg_features_2025_26.parquet", "xg_features_2025_26.parquet", None, {"xg_old"}),
    ("rapm_stints_2025_26.parquet", "rapm_stints_2025_26.parquet", None, set()),
    ("rapm_prior_2024_25.csv", None, "player_id", set()),
    ("rapm_st_prior_2024_25.csv", None, "player_id", set()),
    ("rapm_5v5_2025_26.csv", "rapm_5v5_2025_26.csv", "player_id", set()),
    ("rapm_st_2025_26.csv", "rapm_st_2025_26.csv", "player_id", set()),
    ("qoc_qot_5v5_2025_26.csv", "qoc_qot_5v5_2025_26.csv", "player_id", set()),
    ("gsax_2025_26.csv", "gsax_2025_26.csv", "player_id", set()),
    ("skater_xg_2025_26.csv", "skater_xg_2025_26.csv", "player_id", set()),
    ("team_xg_2025_26.csv", "team_xg_2025_26.csv", "team", set()),
    ("xgar_v2_2025_26.csv", "xgar_v2_2025_26.csv", "player_id", set()),
    ("rapm_display_2025_26.csv", "rapm_display_2025_26.csv", "player_id", set()),
    ("qoc_qot_5v5_2025_26_display.csv", "qoc_qot_5v5_2025_26_display.csv", "player_id", set()),
    ("gsax_2025_26_display.csv", "gsax_2025_26_display.csv", "player_id", set()),
]


def _read(p):
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


def compare(old: pd.DataFrame, new: pd.DataFrame, key, skip) -> dict:
    res = dict(rows_old=len(old), rows_new=len(new))
    cols_old = [c for c in old.columns if c not in skip]
    res["missing_cols"] = [c for c in cols_old if c not in new.columns]
    res["extra_cols"] = [c for c in new.columns if c not in old.columns and c not in skip]
    if key:
        res["keys_only_old"] = len(set(old[key]) - set(new[key]))
        res["keys_only_new"] = len(set(new[key]) - set(old[key]))
        old = old.sort_values(key).reset_index(drop=True)
        new = new[new[key].isin(old[key])].sort_values(key).reset_index(drop=True)
        old = old[old[key].isin(new[key])].reset_index(drop=True)
    if len(old) != len(new):
        res["status"] = "ROW COUNT DIFFERS"
        return res
    diffs = {}
    for c in cols_old:
        if c not in new.columns:
            continue
        a, b = old[c], new[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and a.dtype != bool:
            av = a.astype(float).to_numpy(); bv = b.astype(float).to_numpy()
            both_nan = np.isnan(av) & np.isnan(bv)
            d = np.where(both_nan, 0.0, np.abs(av - bv))
            d = np.where(np.isnan(d), np.inf, d)
            if d.max() > 1e-9:
                diffs[c] = dict(max_abs=float(d.max()), n=int((d > 1e-9).sum()))
        else:
            sa = a.map(lambda x: tuple(x) if isinstance(x, (list, np.ndarray)) else x).astype(str)
            sb = b.map(lambda x: tuple(x) if isinstance(x, (list, np.ndarray)) else x).astype(str)
            ne = (sa != sb) & ~(a.isna().to_numpy() & b.isna().to_numpy())   # null == null
            n = int(ne.sum())
            if n:
                diffs[c] = dict(n=n, example=(sa[ne].iloc[0], sb[ne].iloc[0]))
    res["diffs"] = diffs
    res["status"] = "IDENTICAL" if not diffs and not res["missing_cols"] else "DIFFERS"
    return res


def main(out_dir: str, lookups: str):
    m = lambda n: os.path.join(HERE, n)
    cfg = C.Cfg(key="2025_26", gid=(2025020001, 2025021312),
                shots_src=m("season_cache/shots_20252026.parquet"),
                shifts_src=[m("season_cache/shifts_20252026.parquet")],
                dates_path=m("game_dates_2025_26.csv"), out_dir=out_dir,
                hand_path=os.path.join(lookups, "player_handedness.csv"),
                pos_path=os.path.join(lookups, "player_positions.csv"),
                kappa_5v5=0.75, kappa_st=0.75, prior_key="2024_25", include_prior_cols=True,
                names_seasons=("2024_25",), rank_floor_min=500, small_sample_min=200,
                xg_v2_override=m("shots_xg_2025_26_v2.parquet"),
                xg_sog_override=m("shots_xg_sog_2025_26.parquet"), verify_goalies_api=False)
    R = C.run_chain(cfg)
    # priors as frames, in the saved prior-file layout
    names = C.player_names(cfg); pos_map = C.positions(cfg)
    p5 = R["rapm_5v5"]["prior_frame"].copy()
    p5["name"] = p5.player_id.map(names); p5["position"] = p5.player_id.map(lambda p: C.posf(pos_map, p))
    p5["toi_min_5v5"] = (p5.player_id.map(R["rapm_5v5"]["prior_toi"]).fillna(0) / 60).round(1)
    p5 = p5[["player_id", "name", "position", "toi_min_5v5", "offense", "defense", "total"]]
    pst = R["rapm_st"]["prior_frame"][["player_id", "pp_offense", "pk_defense"]]
    results = {}
    for old_name, new_name, key, skip in FILES:
        old = _read(m(old_name))
        if old_name == "rapm_prior_2024_25.csv":
            new = p5
        elif old_name == "rapm_st_prior_2024_25.csv":
            new = pst; skip = {"name", "position", "pp_toi_min", "pk_toi_min"}
        else:
            new = _read(os.path.join(out_dir, new_name))
        results[old_name] = compare(old, new, key, skip)
        r = results[old_name]
        print(f"{r['status']:18s} {old_name}  rows {r['rows_old']}/{r['rows_new']}  "
              f"diffs={json.dumps(r.get('diffs', {}), default=str)[:400]}")
    summary = dict(lambda_5v5=R["rapm_5v5"]["lam"], lambda_st=R["rapm_st"]["lam"],
                   prior_lam_5v5=R["rapm_5v5"].get("prior_lam"), prior_lam_st=R["rapm_st"].get("prior_lam"),
                   stints=R["stints"], display=R["display"])
    print("SUMMARY", json.dumps(summary, default=str))
    json.dump(dict(results=results, summary=summary), open(os.path.join(out_dir, "reproduction_results.json"), "w"),
              indent=2, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lookups", required=True)
    a = ap.parse_args()
    main(a.out, a.lookups)
