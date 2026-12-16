"""
season_chain.py
---------------
Season-parameterized analytics chain, used for 2026-27 (and to reproduce 2025-26
as a regression test). Every modelling rule is IMPORTED from the existing modules,
which stay untouched:

  enriched shots   build_shots_enriched.build            (input source swapped in)
  xG features      build_xg_features.build
  xG v2 / SOG xG   train_xg_v2.score_shots / train_xg_sog.score_sog  (frozen models)
  stints           build_rapm_stints.build               (season registered at runtime)
  5v5 RAPM         train_rapm_5v5.{build_design, cv_lambda, fit_full, build_prior_offset, coefs_to_frame, ...}
  ST RAPM          train_rapm_special_teams.{load_st, build_design, st_coefs, pp_pk_toi, ...}
  QoC/QoT          build_qoc_qot_2025_26.weighted_qc_qt
  GSAX             build_gsax_2025_26.{attribute_goalies, verify_nhl_api, goalie_toi_gp}
  skater/team xG   build_xg_aggregates_2025_26.strength_bucket
  xGAR v2          build_xgar_v2_2025_26.compute_xgar

The glue that the originals hardcode to 2025-26 (file paths, team_abbrevs(),
game_dates(), player_names() defaults, main() functions that rewrite report .md
files, get_positions()' supplement writes) is re-implemented here with explicit
season config, so nothing in the original modules is called with a hidden season.

Nothing in this module writes outside cfg.out_dir.
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_shots_enriched as BSE          # noqa: E402
import build_xg_features as BXF             # noqa: E402
import build_rapm_stints as B               # noqa: E402
import train_rapm_5v5 as T                  # noqa: E402
import train_rapm_special_teams as ST       # noqa: E402
import build_qoc_qot_2025_26 as Q           # noqa: E402
import build_gsax_2025_26 as G              # noqa: E402
import build_xg_aggregates_2025_26 as XA    # noqa: E402
import build_xgar_v2_2025_26 as XR          # noqa: E402
import train_xg_v2 as V2                    # noqa: E402
import train_xg_sog as SOG                  # noqa: E402

FIVE = {"McDavid": 8478402, "Kucherov": 8476453, "MacKinnon": 8477492,
        "Brady Tkachuk": 8480801, "Mark Stone": 8475913}


@dataclass
class Cfg:
    key: str                          # output suffix, e.g. "2026_27"
    gid: tuple                        # regular-season game_id range
    shots_src: str                    # raw shot cache (train_xg.SHOT_CACHE_COLS)
    shifts_src: list                  # raw shift cache(s)
    dates_path: str                   # game_id, game_date
    out_dir: str
    hand_path: str = os.path.join(HERE, "player_handedness.csv")
    pos_path: str = os.path.join(HERE, "player_positions.csv")
    games: list | None = None         # included game ids (None = whole gid range)
    xg_season_feature: int = 2025     # frozen models' latest trained season
    kappa_5v5: float = 0.0
    kappa_st: float = 0.0
    prior_key: str | None = None      # e.g. "2024_25" (B.SEASONS key) when kappa > 0
    include_prior_cols: bool = False
    names_seasons: tuple = ()         # extra B.SEASONS keys for player_names()
    rank_floor_min: float = 500.0
    small_sample_min: float = 200.0
    xg_v2_override: str | None = None   # saved OOF scores (reproduction)
    xg_sog_override: str | None = None
    verify_goalies_api: bool = True
    meta: dict = field(default_factory=dict)

    @property
    def reg(self) -> str:             # private B.SEASONS key; never clobbers originals
        return f"chain_{self.key}"

    def p(self, name: str) -> str:
        return os.path.join(self.out_dir, name)


# ---------------------------------------------------------------------------
# shared lookups (explicit season, no hidden 2025-26 defaults)
# ---------------------------------------------------------------------------
def team_abbrevs(cfg: Cfg) -> dict:
    sh = pd.concat([pd.read_parquet(p, columns=["team_id", "team_abbrev"]) for p in cfg.shifts_src]).drop_duplicates()
    return dict(zip(sh.team_id.astype(int), sh.team_abbrev.astype(str)))


def player_names(cfg: Cfg) -> dict:
    return T.player_names(seasons=(cfg.reg,) + tuple(cfg.names_seasons))


def positions(cfg: Cfg) -> dict:
    pos = pd.read_csv(cfg.pos_path)
    return dict(zip(pos.player_id.astype(int), pos.position))


def posf(pos_map, pid):
    p = pos_map.get(int(pid))
    return p if isinstance(p, str) and p else None


def register(cfg: Cfg):
    """Register the season with build_rapm_stints so imported helpers that take a
    season key (load_5v5, load_st, game_teams, player_names) resolve to cfg paths."""
    B.SEASONS[cfg.reg] = dict(gid=cfg.gid, shifts=[cfg.p(f"shifts_in_{cfg.key}.parquet")],
                              enriched=cfg.p(f"shots_enriched_{cfg.key}.parquet"),
                              xgv2=cfg.p(f"shots_xg_{cfg.key}_v2.parquet"),
                              out=cfg.p(f"rapm_stints_{cfg.key}.parquet"))


# ---------------------------------------------------------------------------
# 0. inputs restricted to the included games
# ---------------------------------------------------------------------------
def stage_inputs(cfg: Cfg):
    lo, hi = cfg.gid
    shots = pd.read_parquet(cfg.shots_src)
    shifts = pd.concat([pd.read_parquet(p) for p in cfg.shifts_src], ignore_index=True)
    shots = shots[(shots.game_id >= lo) & (shots.game_id <= hi)]
    shifts = shifts[(shifts.game_id >= lo) & (shifts.game_id <= hi)]
    if cfg.games is not None:
        gs = set(int(g) for g in cfg.games)
        shots = shots[shots.game_id.isin(gs)]
        shifts = shifts[shifts.game_id.isin(gs)]
    if "xg" not in shots.columns:
        shots = shots.assign(xg=np.nan)        # old-model xG does not exist for this season
    shots = shots.reset_index(drop=True)
    shifts = shifts.reset_index(drop=True)
    shots.to_parquet(cfg.p(f"shots_in_{cfg.key}.parquet"), index=False)
    shifts.to_parquet(cfg.p(f"shifts_in_{cfg.key}.parquet"), index=False)
    register(cfg)
    return dict(games_shots=int(shots.game_id.nunique()), games_shifts=int(shifts.game_id.nunique()),
                shots=len(shots), shifts=len(shifts),
                gid_min=int(shots.game_id.min()), gid_max=int(shots.game_id.max()))


# ---------------------------------------------------------------------------
# 1. enriched shots (+ 180 s goalie rule re-validation)
# ---------------------------------------------------------------------------
def enrich(cfg: Cfg):
    shots = pd.read_parquet(cfg.p(f"shots_in_{cfg.key}.parquet"))
    shifts = pd.read_parquet(cfg.p(f"shifts_in_{cfg.key}.parquet"))
    shots["_row"] = np.arange(len(shots))
    shifts["dur"] = shifts.abs_end - shifts.abs_start
    orig = BSE.load_filtered
    BSE.load_filtered = lambda _c: (shots.copy(), shifts.copy())
    try:
        BSE.build(dict(out=cfg.p(f"shots_enriched_{cfg.key}.parquet")))
    finally:
        BSE.load_filtered = orig


def validate_goalie_rule(cfg: Cfg, goalie_ids: set) -> dict:
    """Mean shift length per (game, player) vs NHL API positions."""
    sh = pd.read_parquet(cfg.p(f"shifts_in_{cfg.key}.parquet"))
    sh["dur"] = sh.abs_end - sh.abs_start
    gp = sh.groupby(["game_id", "player_id"])["dur"].mean().reset_index()
    gp["api_goalie"] = gp.player_id.isin(goalie_ids)
    gp["rule_goalie"] = gp.dur > BSE.GOALIE_MEAN_SECS
    sk, gl = gp[~gp.api_goalie], gp[gp.api_goalie]
    rule_set = BSE.derive_goalie_set(sh)
    return dict(threshold=BSE.GOALIE_MEAN_SECS,
                skater_max_mean=float(sk.dur.max()), goalie_min_mean=float(gl.dur.min()),
                skater_game_rows_over=int(sk.rule_goalie.sum()),
                goalie_game_rows_under=int((~gl.rule_goalie).sum()),
                rule_set=len(rule_set), api_goalies_in_shifts=int(gl.player_id.nunique()),
                rule_not_api=sorted(int(p) for p in rule_set - goalie_ids),
                api_not_rule=sorted(int(p) for p in set(gl.player_id) - rule_set))


# ---------------------------------------------------------------------------
# 2. xG features
# ---------------------------------------------------------------------------
def features(cfg: Cfg):
    orig = BXF.HAND
    BXF.HAND = cfg.hand_path
    try:
        BXF.build(dict(gid=cfg.gid, enriched=cfg.p(f"shots_enriched_{cfg.key}.parquet"),
                       dates=cfg.dates_path, out=cfg.p(f"xg_features_{cfg.key}.parquet")))
    finally:
        BXF.HAND = orig


# ---------------------------------------------------------------------------
# 3. xG v2 + SOG xG scoring (frozen models) or saved OOF scores
# ---------------------------------------------------------------------------
def _sog_frame(cfg: Cfg) -> pd.DataFrame:
    """Same filter as train_xg_sog.load_sog, on cfg paths."""
    xf = pd.read_parquet(cfg.p(f"xg_features_{cfg.key}.parquet"))
    en = pd.read_parquet(cfg.p(f"shots_enriched_{cfg.key}.parquet"))
    en = en[en.period != 5].reset_index(drop=True)
    key = ["game_id", "abs_secs", "shooter_id"]
    assert (xf[key].reset_index(drop=True).values == en[key].values).all(), "features not aligned to enriched"
    xf = xf.copy()
    xf["on_goal"] = en.on_goal.to_numpy()
    xf["empty_net_against"] = en.empty_net_against.to_numpy()
    xf = xf[xf.train_drop_reason.isna()].reset_index(drop=True)
    return xf[(xf.on_goal == 1) & (~xf.empty_net_against.astype(bool))].reset_index(drop=True)


def score(cfg: Cfg):
    out_v2 = cfg.p(f"shots_xg_{cfg.key}_v2.parquet")
    out_sog = cfg.p(f"shots_xg_sog_{cfg.key}.parquet")
    if cfg.xg_v2_override:
        pd.read_parquet(cfg.xg_v2_override).to_parquet(out_v2, index=False)
        pd.read_parquet(cfg.xg_sog_override).to_parquet(out_sog, index=False)
        return dict(source="saved OOF scores")
    xf = pd.read_parquet(cfg.p(f"xg_features_{cfg.key}.parquet"))
    kept = xf[xf.train_drop_reason.isna()].reset_index(drop=True)
    p = V2.score_shots(kept, season=cfg.xg_season_feature)
    o = kept[["game_id", "abs_secs", "shooter_id"]].copy()
    o["xg_v2"] = np.round(p, 6)
    o["xg_old"] = np.nan                    # no old-model xG for this season; nothing reads it
    o.to_parquet(out_v2, index=False)
    sog = _sog_frame(cfg)
    ps = SOG.score_sog(sog, season=cfg.xg_season_feature)
    s = sog[["game_id", "abs_secs", "shooter_id"]].copy()
    s["xg_sog"] = np.round(ps, 6)
    s.to_parquet(out_sog, index=False)
    return dict(source=f"frozen models, season feature={cfg.xg_season_feature}", v2_rows=len(o), sog_rows=len(s))


# ---------------------------------------------------------------------------
# 4. stints
# ---------------------------------------------------------------------------
def stints(cfg: Cfg):
    out, meta, _, _ = B.build(cfg.reg, cfg.p(f"rapm_stints_{cfg.key}.parquet"))
    return dict(stints=len(out), self_overlap_rows=meta["self_overlap_rows"],
                unmatched_shots=meta["unmatched_shots"], impossible_strength=len(meta["imp_df"]))


# ---------------------------------------------------------------------------
# 5. 5v5 RAPM
# ---------------------------------------------------------------------------
def fit_5v5(df, kappa=0.0, prior_raw=None, lam=None, target="xg", lam_grid=None):
    """One 5v5 fit with the existing machinery. Returns (frame, lam, grid_scores, pidx)."""
    lam_grid = lam_grid or T.LAM_GRID
    pidx = T.player_universe(df)
    X, y, w, g, pen, lay = T.build_design(df, target, pidx)
    po = T.build_prior_offset(pidx, lay, prior_raw or {}, kappa)
    grid = None
    if lam is None:
        lam, grid = T.cv_lambda(X, y, w, g, pen, lam_grid, po)
    beta = T.fit_full(X, y, w, pen, lam, po)
    return T.coefs_to_frame(beta, pidx, lay), lam, grid, pidx


def prior_5v5(prior_key: str):
    """Plain-ridge (kappa=0) prior exactly as train_rapm_5v5 Step 3."""
    df = T.load_5v5(prior_key)
    fr, lam, _, _ = fit_5v5(df)
    frg, lamg, _, _ = fit_5v5(df, target="goals")
    raw = {int(r.player_id): (r.off_raw, r.def_raw) for r in fr.itertuples(index=False)}
    rawg = {int(r.player_id): (r.off_raw, r.def_raw) for r in frg.itertuples(index=False)}
    return raw, rawg, dict(lam=lam, lam_goals=lamg, frame=fr, toi=T.player_toi_5v5(df))


def grid_edge(lam, grid):
    return "low edge" if lam == grid[0] else ("high edge" if lam == grid[-1] else None)


def rapm_5v5(cfg: Cfg, names, teamabbr, pos_map):
    df = T.load_5v5(cfg.reg)
    prior_raw, prior_raw_g, pinfo = ({}, {}, None)
    if cfg.kappa_5v5 > 0:
        prior_raw, prior_raw_g, pinfo = prior_5v5(cfg.prior_key)
    frF, lamF, gridF, pidx = fit_5v5(df, cfg.kappa_5v5, prior_raw)
    frGF, _, _, _ = fit_5v5(df, cfg.kappa_5v5, prior_raw_g, lam=lamF, target="goals")
    frGF = frGF.set_index("player_id")
    toi = T.player_toi_5v5(df)
    ptt = T.player_team_toi(df, T.game_teams(cfg.reg))
    teamlist = (ptt.sort_values("toi_sec", ascending=False).groupby("player_id")["team_id"]
                .apply(lambda s: "/".join(teamabbr.get(int(t), str(t)) for t in s)))
    out = frF[["player_id", "offense", "defense", "total"]].copy()
    out["name"] = out.player_id.map(names)
    out["position"] = out.player_id.map(lambda p: posf(pos_map, p))
    out["teams"] = out.player_id.map(teamlist)
    out["toi_sec"] = out.player_id.map(toi).fillna(0.0)
    out["toi_min_5v5"] = (out.toi_sec / 60).round(1)
    out["total_impact"] = out.total * out.toi_sec / 3600.0
    out["prior_offense"] = out.player_id.map(lambda p: prior_raw.get(int(p), (0.0, 0.0))[0])
    out["prior_defense"] = out.player_id.map(lambda p: -prior_raw.get(int(p), (0.0, 0.0))[1])
    out["prior_total"] = out.prior_offense + out.prior_defense
    out["kappa"] = cfg.kappa_5v5
    out["lambda"] = lamF
    out["goals_offense"] = out.player_id.map(frGF.offense)
    out["goals_defense"] = out.player_id.map(frGF.defense)
    out["goals_total"] = out.player_id.map(frGF.total)
    cols = ["player_id", "name", "position", "teams", "toi_min_5v5", "offense", "defense", "total",
            "total_impact", "prior_offense", "prior_defense", "prior_total", "kappa", "lambda",
            "goals_offense", "goals_defense", "goals_total"]
    if not cfg.include_prior_cols:
        cols = [c for c in cols if not c.startswith("prior_")]
    out = out[cols]
    out.to_csv(cfg.p(f"rapm_5v5_{cfg.key}.csv"), index=False)
    info = dict(stints=len(df), players=len(pidx), kappa=cfg.kappa_5v5, lam=lamF,
                lam_grid=list(T.LAM_GRID), lam_cv=gridF, lam_edge=grid_edge(lamF, T.LAM_GRID))
    if pinfo:
        info.update(prior_lam=pinfo["lam"], prior_lam_goals=pinfo["lam_goals"])
        info["prior_frame"] = pinfo["frame"]
        info["prior_toi"] = pinfo["toi"]
    return out, info


# ---------------------------------------------------------------------------
# 6. special-teams RAPM
# ---------------------------------------------------------------------------
def fit_st(d, kappa=0.0, prior_raw=None, lam=None, target="xg", lam_grid=None):
    lam_grid = lam_grid or ST.LAM_GRID
    pidx = ST.player_universe(d)
    X, y, w, g, pen, lay = ST.build_design(d, target, pidx)
    po = T.build_prior_offset(pidx, lay, prior_raw or {}, kappa)
    grid = None
    if lam is None:
        lam, grid = T.cv_lambda(X, y, w, g, pen, lam_grid, po)
    beta = T.fit_full(X, y, w, pen, lam, po)
    return ST.st_coefs(beta, pidx, lay), lam, grid, pidx


def prior_st(prior_key: str):
    d = ST.load_st(prior_key)
    fr, lam, _, _ = fit_st(d)
    frg, lamg, _, _ = fit_st(d, target="goals")
    raw = {int(r.player_id): (r.off_raw, r.def_raw) for r in fr.itertuples(index=False)}
    rawg = {int(r.player_id): (r.off_raw, r.def_raw) for r in frg.itertuples(index=False)}
    return raw, rawg, dict(lam=lam, lam_goals=lamg, frame=fr)


def rapm_st(cfg: Cfg, names, teamabbr, pos_map):
    d = ST.load_st(cfg.reg)
    prior_raw, prior_raw_g, pinfo = ({}, {}, None)
    if cfg.kappa_st > 0:
        prior_raw, prior_raw_g, pinfo = prior_st(cfg.prior_key)
    frF, lamF, gridF, pidx = fit_st(d, cfg.kappa_st, prior_raw)
    frGF, _, _, _ = fit_st(d, cfg.kappa_st, prior_raw_g, lam=lamF, target="goals")
    frGF = frGF.set_index("player_id")
    pp, pk = ST.pp_pk_toi(d)
    pp_tt, pk_tt = ST.player_team_role_toi(d, T.game_teams(cfg.reg))
    comb = defaultdict(float)
    for (p, t), s in list(pp_tt.items()) + list(pk_tt.items()):
        comb[(p, t)] += s
    comb_df = pd.DataFrame([(p, t, s) for (p, t), s in comb.items()], columns=["player_id", "team_id", "toi"])
    teamlist = comb_df.sort_values("toi", ascending=False).groupby("player_id")["team_id"].apply(
        lambda s: "/".join(teamabbr.get(int(t), str(t)) for t in s))
    out = frF[["player_id", "pp_offense", "pk_defense"]].copy()
    out["name"] = out.player_id.map(names)
    out["position"] = out.player_id.map(lambda p: posf(pos_map, p))
    out["teams"] = out.player_id.map(teamlist)
    out["pp_toi_min"] = (out.player_id.map(pp).fillna(0) / 60).round(1)
    out["pk_toi_min"] = (out.player_id.map(pk).fillna(0) / 60).round(1)
    out["pp_offense_impact"] = out.pp_offense * out.player_id.map(pp).fillna(0) / 3600.0
    out["pk_defense_impact"] = out.pk_defense * out.player_id.map(pk).fillna(0) / 3600.0
    out["prior_pp_offense"] = out.player_id.map(lambda p: prior_raw.get(int(p), (0.0, 0.0))[0])
    out["prior_pk_defense"] = out.player_id.map(lambda p: -prior_raw.get(int(p), (0.0, 0.0))[1])
    out["kappa"] = cfg.kappa_st
    out["lambda"] = lamF
    out["goals_pp_offense"] = out.player_id.map(frGF.pp_offense)
    out["goals_pk_defense"] = out.player_id.map(frGF.pk_defense)
    cols = ["player_id", "name", "position", "teams", "pp_toi_min", "pp_offense",
            "pp_offense_impact", "pk_toi_min", "pk_defense", "pk_defense_impact",
            "prior_pp_offense", "prior_pk_defense", "kappa", "lambda",
            "goals_pp_offense", "goals_pk_defense"]
    if not cfg.include_prior_cols:
        cols = [c for c in cols if not c.startswith("prior_")]
    out = out[cols]
    out.to_csv(cfg.p(f"rapm_st_{cfg.key}.csv"), index=False)
    info = dict(stints=len(d), players=len(pidx), kappa=cfg.kappa_st, lam=lamF,
                lam_grid=list(ST.LAM_GRID), lam_cv=gridF, lam_edge=grid_edge(lamF, ST.LAM_GRID))
    if pinfo:
        info.update(prior_lam=pinfo["lam"], prior_lam_goals=pinfo["lam_goals"], prior_frame=pinfo["frame"])
    return out, info


# ---------------------------------------------------------------------------
# 7. QoC / QoT (from THIS season's 5v5 RAPM)
# ---------------------------------------------------------------------------
def qoc_qot(cfg: Cfg, names, rapm: pd.DataFrame):
    df = T.load_5v5(cfg.reg)
    ids = set()
    for c in ("home_skater_ids", "away_skater_ids"):
        for lst in df[c]:
            ids.update(int(x) for x in lst)
    pids = sorted(ids)
    idx = {p: i for i, p in enumerate(pids)}
    P = len(pids)
    rmap = rapm.set_index("player_id")
    missing = [p for p in pids if p not in rmap.index]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} stint skaters missing from RAPM.")
    r_tot = np.array([rmap.at[p, "total"] for p in pids])
    r_off = np.array([rmap.at[p, "offense"] for p in pids])
    r_def = np.array([rmap.at[p, "defense"] for p in pids])
    home_idx = np.array([[idx[int(x)] for x in lst] for lst in df.home_skater_ids])
    away_idx = np.array([[idx[int(x)] for x in lst] for lst in df.away_skater_ids])
    dur = df.duration_secs.to_numpy().astype(float)
    den = np.zeros(P)
    np.add.at(den, home_idx.ravel(), np.repeat(dur, 5))
    np.add.at(den, away_idx.ravel(), np.repeat(dur, 5))
    long = pd.concat([
        pd.DataFrame({"pid": home_idx.ravel(), "g": np.repeat(df.game_id.to_numpy(), 5)}),
        pd.DataFrame({"pid": away_idx.ravel(), "g": np.repeat(df.game_id.to_numpy(), 5)}),
    ], ignore_index=True).drop_duplicates()
    gp = long.groupby("pid").size().reindex(range(P)).fillna(0).to_numpy()
    toi_per_gp = np.divide(den / 60.0, gp, out=np.zeros(P), where=gp > 0)
    qot_tot, qoc_tot = Q.weighted_qc_qt(home_idx, away_idx, dur, den, r_tot)
    qot_off, qoc_off = Q.weighted_qc_qt(home_idx, away_idx, dur, den, r_off)
    qot_def, qoc_def = Q.weighted_qc_qt(home_idx, away_idx, dur, den, r_def)
    qot_toi, qoc_toi = Q.weighted_qc_qt(home_idx, away_idx, dur, den, toi_per_gp)
    teams = rmap["teams"].to_dict()
    out = pd.DataFrame({
        "player_id": pids, "name": [names.get(p) for p in pids],
        "position": [rmap.at[p, "position"] if p in rmap.index else None for p in pids],
        "teams": [teams.get(p) for p in pids], "toi_min_5v5": (den / 60).round(1),
        "qot_total": qot_tot, "qot_offense": qot_off, "qot_defense": qot_def,
        "qoc_total": qoc_tot, "qoc_offense": qoc_off, "qoc_defense": qoc_def,
        "qot_toi": qot_toi, "qoc_toi": qoc_toi,
    }).sort_values("player_id").reset_index(drop=True)
    out.to_csv(cfg.p(f"qoc_qot_5v5_{cfg.key}.csv"), index=False)
    return out


# ---------------------------------------------------------------------------
# 8. GSAX (SOG xG)
# ---------------------------------------------------------------------------
def gsax(cfg: Cfg, names, teamabbr):
    xf = pd.read_parquet(cfg.p(f"xg_features_{cfg.key}.parquet"))
    en = pd.read_parquet(cfg.p(f"shots_enriched_{cfg.key}.parquet"))
    en = en[en.period != 5].reset_index(drop=True)
    key = ["game_id", "abs_secs", "shooter_id"]
    assert (xf[key].values == en[key].values).all(), "alignment broken"
    mask = (xf.train_drop_reason.isna().to_numpy() & (en.on_goal == 1).to_numpy()
            & (~en.empty_net_against.astype(bool)).to_numpy())
    sc = en[mask].reset_index(drop=True)
    sog = pd.read_parquet(cfg.p(f"shots_xg_sog_{cfg.key}.parquet"))
    assert len(sc) == len(sog) and (sc[key].values == sog[key].values).all(), "sog order mismatch"
    sc["xg_sog"] = sog.xg_sog.to_numpy()
    st = pd.read_parquet(cfg.p(f"rapm_stints_{cfg.key}.parquet"))
    sc, attr = G.attribute_goalies(sc, st)
    ver = G.verify_nhl_api(sc) if cfg.verify_goalies_api else None
    if ver is not None and ver["rate"] < 0.99:
        raise SystemExit(f"STOP: goalie attribution agreement {ver['rate']:.4f} < 0.99")
    toi_all, toi_5, toi_pk, gp = G.goalie_toi_gp(st)
    gt = T.game_teams(cfg.reg)
    tt = defaultdict(lambda: defaultdict(float))
    for r in st.itertuples(index=False):
        ht, at = gt.get(int(r.game_id), (-1, -1)); d = r.duration_secs
        if not pd.isna(r.home_goalie_id): tt[int(r.home_goalie_id)][ht] += d
        if not pd.isna(r.away_goalie_id): tt[int(r.away_goalie_id)][at] += d
    gteams = {g: "/".join(teamabbr.get(int(t), str(t)) for t in sorted(ts, key=ts.get, reverse=True))
              for g, ts in tt.items()}
    sc = sc[sc.goalie_faced > 0].copy()
    sf = sc.skaters_for.to_numpy(); sa = sc.skaters_against.to_numpy()
    PKset = {(5, 4), (5, 3), (4, 3)}
    sc["_sit_all"] = True
    sc["_sit_5"] = (sf == 5) & (sa == 5)
    sc["_sit_pk"] = np.array([(int(a), int(b)) in PKset for a, b in zip(sf, sa)])

    def agg(col, toi_map):
        d = sc[sc[col]]
        g = d.groupby("goalie_faced").agg(shots=("is_goal", "size"), ga=("is_goal", "sum"),
                                          xga=("xg_sog", "sum")).reset_index()
        g["gsax"] = g.xga - g.ga
        g["sv"] = 1 - g.ga / g.shots
        g["xsv"] = 1 - g.xga / g.shots
        g["dsv"] = g.sv - g.xsv
        g["gsax_100"] = g.gsax / g.shots * 100
        g["toi"] = g.goalie_faced.map(lambda p: toi_map.get(int(p), 0.0))
        g["gsax_60"] = np.where(g.toi > 0, g.gsax / (g.toi / 3600), np.nan)
        return g.set_index("goalie_faced")

    A = agg("_sit_all", toi_all); V5 = agg("_sit_5", toi_5); PKg = agg("_sit_pk", toi_pk)
    rows = []
    for gpid in sorted(set(A.index)):
        row = {"player_id": gpid, "name": names.get(gpid, str(gpid)), "teams": gteams.get(gpid),
               "games_played": gp.get(gpid, 0), "toi_all_min": round(toi_all.get(gpid, 0) / 60, 1),
               "toi_5v5_min": round(toi_5.get(gpid, 0) / 60, 1), "toi_pk_min": round(toi_pk.get(gpid, 0) / 60, 1)}
        for tag, tab in [("all", A), ("5v5", V5), ("pk", PKg)]:
            if gpid in tab.index:
                r = tab.loc[gpid]
                row.update({
                    f"{tag}_shots": int(r.shots), f"{tag}_ga": int(r.ga),
                    f"{tag}_xga": round(float(r.xga), 3), f"{tag}_gsax": round(float(r.gsax), 3),
                    f"{tag}_sv": round(float(r.sv), 4), f"{tag}_xsv": round(float(r.xsv), 4),
                    f"{tag}_dsv": round(float(r.dsv), 4), f"{tag}_gsax_100": round(float(r.gsax_100), 3),
                    f"{tag}_gsax_60": (round(float(r.gsax_60), 3) if not np.isnan(r.gsax_60) else None)})
            else:
                for c in ["shots", "ga", "xga", "gsax", "sv", "xsv", "dsv", "gsax_100", "gsax_60"]:
                    row[f"{tag}_{c}"] = 0 if c in ("shots", "ga") else (0.0 if c != "gsax_60" else None)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("all_gsax", ascending=False).reset_index(drop=True)
    out.to_csv(cfg.p(f"gsax_{cfg.key}.csv"), index=False)
    return out, dict(attr=attr, verify=ver, scored_on_net=len(sc))


# ---------------------------------------------------------------------------
# 9. skater / team xG aggregates (logic of build_xg_aggregates_2025_26.build)
# ---------------------------------------------------------------------------
def load_shots_xg(cfg: Cfg) -> pd.DataFrame:
    en = pd.read_parquet(cfg.p(f"shots_enriched_{cfg.key}.parquet"))
    en = en[en.period != 5].reset_index(drop=True)
    key = ["game_id", "abs_secs", "shooter_id"]
    en["_occ"] = en.groupby(key).cumcount()
    v2 = pd.read_parquet(cfg.p(f"shots_xg_{cfg.key}_v2.parquet")).copy()
    v2["_occ"] = v2.groupby(key).cumcount()
    m = en.merge(v2[key + ["_occ", "xg_v2"]], on=key + ["_occ"], how="left")
    m["xg_v2"] = m["xg_v2"].fillna(0.0)
    return m


def aggregates(cfg: Cfg, names, teamabbr, pos_map):
    stints_df = pd.read_parquet(cfg.p(f"rapm_stints_{cfg.key}.parquet"))
    shots = load_shots_xg(cfg)
    gteams = T.game_teams(cfg.reg)
    sf = shots.skaters_for.to_numpy(); sa = shots.skaters_against.to_numpy()
    bucket = np.array([XA.strength_bucket(a, b) for a, b in zip(sf, sa)])
    shots = shots.assign(bk=bucket)
    ind = defaultdict(lambda: defaultdict(float))
    for sit, mask in [("all", np.ones(len(shots), bool)), ("5v5", bucket == "5v5"),
                      ("pp", bucket == "pp"), ("pk", bucket == "pk")]:
        gp = shots[mask].groupby("shooter_id").agg(n=("is_goal", "size"), g=("is_goal", "sum"), x=("xg_v2", "sum"))
        for pid, r in gp.iterrows():
            ind[int(pid)][f"n_{sit}"] = int(r.n)
            ind[int(pid)][f"goals_{sit}"] = int(r.g)
            ind[int(pid)][f"ixg_{sit}"] = float(r.x)
    toi = defaultdict(lambda: defaultdict(float))
    onice = defaultdict(lambda: defaultdict(float))
    team_xg = defaultdict(lambda: defaultdict(float))
    ptt = defaultdict(lambda: defaultdict(float))
    for r in stints_df.itertuples(index=False):
        d = r.duration_secs; hs, as_ = r.home_skaters, r.away_skaters
        is5 = (hs == 5 and as_ == 5)
        ht, at = gteams.get(int(r.game_id), (-1, -1))
        for pid in r.home_skater_ids:
            pid = int(pid); toi[pid]["all"] += d
            onice[pid]["xgf"] += r.home_xg; onice[pid]["xga"] += r.away_xg
            ptt[pid][ht] += d
            if is5:
                toi[pid]["5v5"] += d; onice[pid]["xgf5"] += r.home_xg; onice[pid]["xga5"] += r.away_xg
            elif hs > as_:
                toi[pid]["pp"] += d
            elif hs < as_:
                toi[pid]["pk"] += d
        for pid in r.away_skater_ids:
            pid = int(pid); toi[pid]["all"] += d
            onice[pid]["xgf"] += r.away_xg; onice[pid]["xga"] += r.home_xg
            ptt[pid][at] += d
            if is5:
                toi[pid]["5v5"] += d; onice[pid]["xgf5"] += r.away_xg; onice[pid]["xga5"] += r.home_xg
            elif as_ > hs:
                toi[pid]["pp"] += d
            elif as_ < hs:
                toi[pid]["pk"] += d
        team_xg[ht]["xgf"] += r.home_xg; team_xg[ht]["xga"] += r.away_xg; team_xg[ht]["toi"] += d
        team_xg[at]["xgf"] += r.away_xg; team_xg[at]["xga"] += r.home_xg; team_xg[at]["toi"] += d
        if is5:
            team_xg[ht]["xgf5"] += r.home_xg; team_xg[ht]["xga5"] += r.away_xg; team_xg[ht]["toi5"] += d
            team_xg[at]["xgf5"] += r.away_xg; team_xg[at]["xga5"] += r.home_xg; team_xg[at]["toi5"] += d
    prim = {pid: max(ts, key=ts.get) for pid, ts in ptt.items()}

    def rate(x, secs):
        return (x / (secs / 3600.0)) if secs and secs > 0 else 0.0
    rows = []
    for pid in sorted(set(ind) | set(toi)):
        i = ind.get(pid, {}); to = toi.get(pid, {}); on = onice.get(pid, {})
        xgf = on.get("xgf", 0.0); xga = on.get("xga", 0.0)
        xgf5 = on.get("xgf5", 0.0); xga5 = on.get("xga5", 0.0)
        rows.append({
            "player_id": pid, "name": names.get(pid, str(pid)),
            "team": teamabbr.get(int(prim.get(pid, -1)), "?"),
            "position": posf(pos_map, pid),
            "n_shots": int(i.get("n_all", 0)), "goals": int(i.get("goals_all", 0)),
            "ixg": round(i.get("ixg_all", 0.0), 6),
            "ixg_60": round(rate(i.get("ixg_all", 0.0), to.get("all", 0)), 4),
            "n_shots_5v5": int(i.get("n_5v5", 0)), "goals_5v5": int(i.get("goals_5v5", 0)),
            "ixg_5v5": round(i.get("ixg_5v5", 0.0), 4),
            "ixg_60_5v5": round(rate(i.get("ixg_5v5", 0.0), to.get("5v5", 0)), 4),
            "n_shots_pp": int(i.get("n_pp", 0)), "goals_pp": int(i.get("goals_pp", 0)),
            "ixg_pp": round(i.get("ixg_pp", 0.0), 4),
            "ixg_60_pp": round(rate(i.get("ixg_pp", 0.0), to.get("pp", 0)), 4),
            "n_shots_pk": int(i.get("n_pk", 0)), "goals_pk": int(i.get("goals_pk", 0)),
            "ixg_pk": round(i.get("ixg_pk", 0.0), 4),
            "ixg_60_pk": round(rate(i.get("ixg_pk", 0.0), to.get("pk", 0)), 4),
            "xgf": round(xgf, 6), "xga": round(xga, 6),
            "xgf_pct": round(100 * xgf / (xgf + xga), 2) if (xgf + xga) > 0 else None,
            "onice_xgf_60": round(rate(xgf, to.get("all", 0)), 4),
            "onice_xga_60": round(rate(xga, to.get("all", 0)), 4),
            "xgf_5v5": round(xgf5, 4), "xga_5v5": round(xga5, 4),
            "xgf_pct_5v5": round(100 * xgf5 / (xgf5 + xga5), 2) if (xgf5 + xga5) > 0 else None,
            "onice_xgf_60_5v5": round(rate(xgf5, to.get("5v5", 0)), 4),
            "onice_xga_60_5v5": round(rate(xga5, to.get("5v5", 0)), 4),
            "toi_all_min": round(to.get("all", 0) / 60, 1),
            "toi_5v5_min": round(to.get("5v5", 0) / 60, 1),
        })
    sk = pd.DataFrame(rows).sort_values("player_id").reset_index(drop=True)
    sk.to_csv(cfg.p(f"skater_xg_{cfg.key}.csv"), index=False)
    trows = []
    for tid, v in team_xg.items():
        if tid < 0:
            continue
        xgf, xga, to = v["xgf"], v["xga"], v["toi"]
        xgf5, xga5, to5 = v["xgf5"], v["xga5"], v["toi5"]
        trows.append({
            "team": teamabbr.get(int(tid), str(tid)), "xgf": round(xgf, 6), "xga": round(xga, 6),
            "xgf_pct": round(100 * xgf / (xgf + xga), 2) if (xgf + xga) > 0 else None,
            "xgf_60": round(xgf / (to / 3600), 3) if to > 0 else None,
            "xga_60": round(xga / (to / 3600), 3) if to > 0 else None,
            "xgf_5v5": round(xgf5, 3), "xga_5v5": round(xga5, 3),
            "xgf_pct_5v5": round(100 * xgf5 / (xgf5 + xga5), 2) if (xgf5 + xga5) > 0 else None,
            "xgf_60_5v5": round(xgf5 / (to5 / 3600), 3) if to5 > 0 else None,
            "xga_60_5v5": round(xga5 / (to5 / 3600), 3) if to5 > 0 else None,
        })
    tm = pd.DataFrame(trows).sort_values("xgf_pct", ascending=False).reset_index(drop=True)
    tm.to_csv(cfg.p(f"team_xg_{cfg.key}.csv"), index=False)
    return sk, tm


# ---------------------------------------------------------------------------
# 10. xGAR v2 (compute_xgar imported; self-generated TOI)
# ---------------------------------------------------------------------------
def xgar(cfg: Cfg):
    sx = pd.read_csv(cfg.p(f"skater_xg_{cfg.key}.csv"))[["player_id", "name", "team", "position",
                                                          "n_shots", "goals", "ixg"]]
    en = pd.read_parquet(cfg.p(f"shots_enriched_{cfg.key}.parquet"), columns=["period", "shooter_id", "on_goal"])
    en = en[en.period != 5]
    sog = (en.groupby("shooter_id").on_goal.sum().rename("sog_my").reset_index()
             .rename(columns={"shooter_id": "player_id"}))
    st = pd.read_parquet(cfg.p(f"rapm_stints_{cfg.key}.parquet"),
                         columns=["duration_secs", "home_skater_ids", "away_skater_ids"])
    toi = defaultdict(float)
    for d, hs, aw in zip(st.duration_secs.to_numpy(), st.home_skater_ids, st.away_skater_ids):
        for p in hs: toi[int(p)] += d
        for p in aw: toi[int(p)] += d
    toi = pd.Series(toi, name="toi_sec").reset_index().rename(columns={"index": "player_id"})
    a = sx.merge(sog, on="player_id", how="left").merge(toi, on="player_id", how="left")
    a["sog_my"] = a["sog_my"].fillna(0).astype(int)
    a["toi_sec"] = a["toi_sec"].fillna(0.0)
    out, base = XR.compute_xgar(a)
    out.to_csv(cfg.p(f"xgar_v2_{cfg.key}.csv"), index=False)
    return out, base


# ---------------------------------------------------------------------------
# 11. display tables (logic of build_display_tables_2025_26; floors parameterized)
# ---------------------------------------------------------------------------
def display(cfg: Cfg):
    g = pd.read_csv(cfg.p(f"gsax_{cfg.key}.csv"))
    factor = g["all_ga"].sum() / g["all_xga"].sum()
    out = g.copy()
    for sit in ["all", "5v5", "pk"]:
        xga = g[f"{sit}_xga"]; ga = g[f"{sit}_ga"]; sh = g[f"{sit}_shots"]
        toi_min = g[{"all": "toi_all_min", "5v5": "toi_5v5_min", "pk": "toi_pk_min"}[sit]]
        out[f"{sit}_xga_raw"] = xga
        out[f"{sit}_gsax_raw"] = g[f"{sit}_gsax"]
        out[f"{sit}_xsv_raw"] = g[f"{sit}_xsv"]
        out[f"{sit}_gsax_100_raw"] = g[f"{sit}_gsax_100"]
        out[f"{sit}_gsax_60_raw"] = g[f"{sit}_gsax_60"]
        sx = xga * factor
        gs = sx - ga
        out[f"{sit}_xga"] = sx.round(6)
        out[f"{sit}_gsax"] = gs.round(6)
        out[f"{sit}_xsv"] = np.where(sh > 0, 1 - sx / sh, np.nan).round(5)
        out[f"{sit}_gsax_100"] = np.where(sh > 0, gs / sh * 100, np.nan).round(4)
        out[f"{sit}_gsax_60"] = np.where(toi_min > 0, gs / (toi_min / 60), np.nan).round(4)
    out.to_csv(cfg.p(f"gsax_{cfg.key}_display.csv"), index=False)

    q = pd.read_csv(cfg.p(f"qoc_qot_5v5_{cfg.key}.csv")).drop(columns=["qot_toi"])
    q["grp"] = q.position.map(lambda p: "D" if p == "D" else ("F" if p in ("C", "L", "R") else None))
    q["small_sample"] = q.toi_min_5v5 < cfg.small_sample_min
    cols = ["qot_total", "qot_offense", "qot_defense", "qoc_total", "qoc_offense", "qoc_defense"]
    for c in cols:
        q[f"{c}_pctile"] = np.nan
    qual = q[(~q.small_sample) & q.grp.notna()]
    for grp in ["F", "D"]:
        sub = qual[qual.grp == grp]
        for c in cols:
            pct = sub[c].rank(pct=True) * 100
            q.loc[pct.index, f"{c}_pctile"] = pct.round(1)
    q.to_csv(cfg.p(f"qoc_qot_5v5_{cfg.key}_display.csv"), index=False)

    r5 = pd.read_csv(cfg.p(f"rapm_5v5_{cfg.key}.csv"))
    rst = pd.read_csv(cfg.p(f"rapm_st_{cfg.key}.csv"))
    rd = r5[["player_id", "name", "position", "teams", "toi_min_5v5",
             "offense", "defense", "total", "total_impact"]].copy()
    rd = rd.merge(rst[["player_id", "pp_toi_min", "pp_offense", "pk_toi_min", "pk_defense"]],
                  on="player_id", how="left")
    elig = rd[rd.toi_min_5v5 >= cfg.rank_floor_min].copy()
    elig["rank_total"] = elig["total"].rank(ascending=False, method="min").astype(int)
    rd = rd.merge(elig[["player_id", "rank_total"]], on="player_id", how="left")
    rd["rank_total"] = rd["rank_total"].astype("Int64")
    rd["pk_low_confidence"] = True
    rd.to_csv(cfg.p(f"rapm_display_{cfg.key}.csv"), index=False)
    return dict(gsax_factor=float(factor), qoc_pop_F=int((qual.grp == "F").sum()),
                qoc_pop_D=int((qual.grp == "D").sum()), qoc_small=int(q.small_sample.sum()),
                rapm_n=len(rd), rapm_ranked=int(rd.rank_total.notna().sum()))


# ---------------------------------------------------------------------------
# full chain
# ---------------------------------------------------------------------------
def run_chain(cfg: Cfg, goalie_ids: set | None = None, log=print) -> dict:
    os.makedirs(cfg.out_dir, exist_ok=True)
    R = {}
    R["inputs"] = stage_inputs(cfg); log("inputs", R["inputs"])
    enrich(cfg); log("enriched")
    if goalie_ids is not None:
        R["goalie_rule"] = validate_goalie_rule(cfg, goalie_ids); log("goalie rule", R["goalie_rule"])
    features(cfg); log("features")
    R["score"] = score(cfg); log("score", R["score"])
    R["stints"] = stints(cfg); log("stints", R["stints"])
    names = player_names(cfg); teamabbr = team_abbrevs(cfg); pos_map = positions(cfg)
    r5, R["rapm_5v5"] = rapm_5v5(cfg, names, teamabbr, pos_map)
    log("rapm 5v5", {k: v for k, v in R["rapm_5v5"].items() if k not in ("prior_frame", "prior_toi", "lam_cv")})
    _, R["rapm_st"] = rapm_st(cfg, names, teamabbr, pos_map)
    log("rapm st", {k: v for k, v in R["rapm_st"].items() if k not in ("prior_frame", "lam_cv")})
    qoc_qot(cfg, names, r5); log("qoc/qot")
    _, R["gsax"] = gsax(cfg, names, teamabbr); log("gsax", {k: v for k, v in R["gsax"].items() if k != "verify"} | {"verify_rate": (R["gsax"]["verify"] or {}).get("rate")})
    aggregates(cfg, names, teamabbr, pos_map); log("aggregates")
    _, R["xgar_base"] = xgar(cfg); log("xgar", R["xgar_base"])
    R["display"] = display(cfg); log("display", R["display"])
    return R
