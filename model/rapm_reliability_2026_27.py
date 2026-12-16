"""
rapm_reliability_2026_27.py
---------------------------
Split-half reliability of the 2026-27 plain-ridge RAPM (kappa=0, no prior).

20 random splits of the included 2026-27 games into two halves (fixed seed). For
each split, both halves are fit with exactly the production procedure (5v5 and
special-teams RAPM, lambda re-chosen by game-grouped CV within the half), and the
half-1 vs half-2 correlation is computed for:
  * 5v5 offense / defense / total: skaters with >= 100 5v5 min in BOTH halves
  * PP offense: >= 30 PP min in both halves;  PK defense: >= 30 PK min in both halves
Reports mean and range over the 20 splits. Read-only; writes a JSON summary.

Usage: python3 model/rapm_reliability_2026_27.py [--stints model/rapm_stints_2026_27.parquet]
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rapm_stints as B             # noqa: E402
import train_rapm_5v5 as T                # noqa: E402
import train_rapm_special_teams as ST     # noqa: E402
import season_chain as C                  # noqa: E402

SEED = 20262027
N_SPLITS = 20


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def run(stints_path: str, out_json: str):
    B.SEASONS["rel_2026_27"] = dict(out=stints_path)
    d5 = T.load_5v5("rel_2026_27")
    dst = ST.load_st("rel_2026_27")
    games = np.array(sorted(set(d5.game_id) | set(dst.game_id)))
    rng = np.random.RandomState(SEED)
    rows = []
    for s in range(N_SPLITS):
        perm = rng.permutation(games)
        A = set(perm[: len(perm) // 2].tolist())
        r = dict(split=s)
        halves5, halvesst, lams = [], [], []
        for half in (True, False):
            sub5 = d5[d5.game_id.isin(A) == half]
            subst = dst[dst.game_id.isin(A) == half]
            fr5, lam5, _, _ = C.fit_5v5(sub5)
            frst, lamst, _, _ = C.fit_st(subst)
            toi5 = T.player_toi_5v5(sub5)
            pp, pk = ST.pp_pk_toi(subst)
            halves5.append((fr5.set_index("player_id"), toi5))
            halvesst.append((frst.set_index("player_id"), pp, pk))
            lams.append((lam5, lamst))
        (f1, t1), (f2, t2) = halves5
        elig = [p for p in f1.index if t1.get(p, 0) >= 6000 and t2.get(p, 0) >= 6000 and p in f2.index]
        for col in ("offense", "defense", "total"):
            r[col] = corr(f1.loc[elig, col], f2.loc[elig, col])
        r["n_5v5"] = len(elig)
        (s1, pp1, pk1), (s2, pp2, pk2) = halvesst
        epp = [p for p in s1.index if pp1.get(p, 0) >= 1800 and pp2.get(p, 0) >= 1800 and p in s2.index]
        epk = [p for p in s1.index if pk1.get(p, 0) >= 1800 and pk2.get(p, 0) >= 1800 and p in s2.index]
        r["pp_offense"] = corr(s1.loc[epp, "pp_offense"], s2.loc[epp, "pp_offense"]); r["n_pp"] = len(epp)
        r["pk_defense"] = corr(s1.loc[epk, "pk_defense"], s2.loc[epk, "pk_defense"]); r["n_pk"] = len(epk)
        r["lambdas"] = lams
        rows.append(r)
        print(f"split {s:2d}: off {r['offense']:.3f} def {r['defense']:.3f} tot {r['total']:.3f} (n={r['n_5v5']}) "
              f"pp {r['pp_offense']:.3f} (n={r['n_pp']}) pk {r['pk_defense']:.3f} (n={r['n_pk']}) lam {lams}", flush=True)
    summ = {}
    for k in ("offense", "defense", "total", "pp_offense", "pk_defense"):
        v = np.array([r[k] for r in rows])
        summ[k] = dict(mean=round(float(v.mean()), 3), min=round(float(v.min()), 3), max=round(float(v.max()), 3))
    for k in ("n_5v5", "n_pp", "n_pk"):
        v = np.array([r[k] for r in rows])
        summ[k] = dict(mean=round(float(v.mean()), 1), min=int(v.min()), max=int(v.max()))
    out = dict(seed=SEED, n_splits=N_SPLITS, games=len(games), min_5v5_min=100, min_st_min=30,
               summary=summ, splits=rows)
    json.dump(out, open(out_json, "w"), indent=2, default=str)
    print("SUMMARY", json.dumps(summ))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stints", default=os.path.join(HERE, "rapm_stints_2026_27.parquet"))
    ap.add_argument("--out", default=os.path.join(HERE, "rapm_reliability_2026_27.json"))
    a = ap.parse_args()
    run(a.stints, a.out)
