"""train_v2 helpers: load, labels, XGBoost, confidence gates, P&L."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
from tqdm.auto import tqdm

from config import COMMISSION, DATA_DIR, FLOW_LOOKBACK_SEC, LADDER_DEPTH, PREDICT_HORIZON_SEC
from flow_features import attach_flow_features
from formula import FEATURE_COLS, Book, book_only_bsp

# --- defaults (override in notebook) ---
#old: R_CUTOFF_POS = 0.1 # lay
#old: R_CUTOFF_NEG = -0.01 # back

R_CUTOFF_POS = 0.15 # lay
R_CUTOFF_NEG = -0.15 # back

EXPOSURE = 10.0
COMM = COMMISSION
MIN_STAKE = 0.05

Y_TO_XGB = {-1: 0, 0: 1, 1: 2}
XGB_TO_Y = {v: k for k, v in Y_TO_XGB.items()}
XGB_FEATURES = FEATURE_COLS + [
    "near", "far", "book_only", "best_back", "best_lay", "log_near", "total_matched",
    "lr_imb", "book_ofi", "act_vol", "pv_imb",
]
NEAR_BANDS = ["<2", "2-3", "3-5", "5-10", "10+"]


def price_band(p: float) -> str:
    if p < 2:
        return "<2"
    if p < 3:
        return "2-3"
    if p < 5:
        return "3-5"
    if p < 10:
        return "5-10"
    return "10+"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _parquet_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.parquet") if not p.name.startswith("._"))


def _attach_total_matched(snap: pd.DataFrame, trd: pd.DataFrame | None = None,
                          trd_path: Path | None = None) -> pd.DataFrame:
    if trd is None:
        if trd_path is None:
            out = snap.copy()
            out["total_matched"] = 0.0
            return out
        trd = pd.read_parquet(trd_path)
    if trd.empty:
        out = snap.copy()
        out["total_matched"] = 0.0
        return out
    trd = trd.sort_values(["selection_id", "publish_time"])
    trd["cum_tm"] = trd.groupby("selection_id")["delta_size"].cumsum()
    trd = trd.sort_values("publish_time")
    snap = snap.sort_values("publish_time")
    m = pd.merge_asof(
        snap, trd[["selection_id", "publish_time", "cum_tm"]],
        on="publish_time", by="selection_id", direction="backward",
    )
    m["total_matched"] = m["cum_tm"].fillna(0.0)
    return m.drop(columns="cum_tm")


def load_dataset(h_sec: int, data_dir: Path | None = None, tol: int = 2) -> pd.DataFrame:
    root = data_dir or DATA_DIR
    snap_root, out_root, trd_root = root / "snap", root / "out", root / "trd"
    snap_files = _parquet_files(snap_root)
    trd_index = {p.stem: p for p in _parquet_files(trd_root)}
    if not snap_files:
        raise FileNotFoundError(f"No snap parquet under {snap_root}")

    parts = []
    for f in tqdm(snap_files, desc="snap"):
        snap = pd.read_parquet(f)
        snap["ttj_sec"] = snap["ttj_ms"] / 1000.0
        in_tol = snap[(snap["ttj_sec"] >= h_sec - tol) & (snap["ttj_sec"] <= h_sec + tol)]
        if in_tol.empty:
            continue
        in_tol = in_tol.copy()
        in_tol["_d"] = (in_tol["ttj_sec"] - h_sec).abs()
        horizon = in_tol.loc[in_tol.groupby(["market_id", "selection_id"])["_d"].idxmin()].drop(
            columns="_d",
        )
        trd_path = trd_index.get(f.stem)
        trd_cols = ["publish_time", "selection_id", "price", "delta_size"]
        trd_df = (
            pd.read_parquet(trd_path, columns=trd_cols) if trd_path is not None else None
        )
        horizon = attach_flow_features(horizon, snap, trd_df, FLOW_LOOKBACK_SEC)
        if trd_df is not None:
            horizon = _attach_total_matched(horizon, trd=trd_df)
        else:
            horizon = _attach_total_matched(horizon)
        parts.append(horizon)

    snap = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out = pd.concat([pd.read_parquet(f) for f in _parquet_files(out_root)], ignore_index=True)
    for c in ("market_id", "selection_id"):
        snap[c] = snap[c].astype(str)
        out[c] = out[c].astype(str)

    df = snap.merge(out[["market_id", "selection_id", "actual_bsp", "winner", "status"]],
                    on=["market_id", "selection_id"], how="inner")
    return df.rename(columns={"actual_bsp": "final_bsp", "winner": "win",
                              "near_price": "near", "far_price": "far"})


def _book_row(r) -> tuple[float, float, float, float]:
    book = Book.from_levels(
        atb=[(r[f"atb_p{i}"], r[f"atb_s{i}"]) for i in range(LADDER_DEPTH)],
        atl=[(r[f"atl_p{i}"], r[f"atl_s{i}"]) for i in range(LADDER_DEPTH)],
    )
    return book_only_bsp(book), book.spread_ticks, book.best_back, book.best_lay


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["near"] = df["near"].fillna(df["far"])
    ex = df.apply(lambda r: pd.Series(_book_row(r),
                                      index=["book_only", "spread_ticks", "best_back", "best_lay"]), axis=1)
    df = pd.concat([df, ex], axis=1)
    df["sp_shift"] = df["book_only"] - df["far"]
    df["book_shift"] = df["near"] - df["far"]
    df["log_inv_book_only"] = np.where(df["book_only"] > 1, np.log(1.0 / df["book_only"]), np.nan)
    df["log_near"] = np.where(df["near"] > 1, np.log(df["near"]), np.nan)
    df["near_band"] = df["near"].map(price_band)
    df["final_band"] = df["final_bsp"].map(price_band)
    return df.replace([np.inf, -np.inf], np.nan)


def apply_labels(df: pd.DataFrame, r_pos: float, r_neg: float) -> pd.DataFrame:
    """Label rows from r = log(final_bsp / near) vs noise cutoffs.

    y = +1: r < r_neg (BSP shortened vs near) → BACK value.
    y = -1: r > r_pos (BSP lengthened vs near) → LAY value.
    y = 0: inside the noise band.
    """
    df = df.copy()
    ok = (df["final_bsp"] > 1) & (df["near"] > 1) & np.isfinite(df[XGB_FEATURES].values).all(axis=1)
    df = df.loc[ok].copy()
    df["r"] = np.log(df["final_bsp"] / df["near"])
    df["y"] = np.select([df["r"] < r_neg, df["r"] > r_pos], [1, -1], default=0).astype(np.int8)
    df["y_xgb"] = df["y"].map(Y_TO_XGB)
    return df


def temporal_split(df: pd.DataFrame, train_frac: float = 0.7) -> pd.DataFrame:
    df = df.copy()
    mkts = df[["market_id", "jump_time"]].drop_duplicates().sort_values("jump_time")
    train_mids = set(mkts.iloc[: int(len(mkts) * train_frac)]["market_id"])
    df["split"] = np.where(df["market_id"].isin(train_mids), "train", "test")
    return df


# ---------------------------------------------------------------------------
# P&L — partial top-of-book fill (min stake, not all-or-nothing)
# ---------------------------------------------------------------------------

def batch_pnl(pred_y, best_back, best_lay, atb_s0, atl_s0, win,
              exposure: float = EXPOSURE, comm: float = COMM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_y = np.asarray(pred_y, dtype=np.int8)
    n = len(pred_y)
    pnl = np.full(n, np.nan)
    cap = np.full(n, np.nan)
    side = np.empty(n, dtype=object)
    side[:] = None

    bb = np.asarray(best_back, float)
    bl = np.asarray(best_lay, float)
    atb = np.asarray(atb_s0, float)
    atl = np.asarray(atl_s0, float)
    w = np.asarray(win, bool)

    back = pred_y == 1
    lay = pred_y == -1
    ok = np.isfinite(bb) & np.isfinite(bl)

    m = back & ok & np.isfinite(atb)
    stake = np.minimum(exposure, atb[m])
    fill = stake >= MIN_STAKE
    idx = np.where(m)[0][fill]
    s = stake[fill]
    pnl[idx] = np.where(w[idx], s * (bb[idx] - 1) * (1 - comm), -s)
    cap[idx] = s
    side[idx] = "BACK"

    m = lay & ok & (bl > 1) & np.isfinite(atl)
    idx = np.where(m)[0]
    if idx.size:
        max_backer = exposure / (bl[idx] - 1)
        backer = np.minimum(max_backer, atl[idx])
        fill = backer >= MIN_STAKE
        idx = idx[fill]
        backer = backer[fill]
        liab = backer * (bl[idx] - 1)
        pnl[idx] = np.where(w[idx], -liab, backer * (1 - comm))
        cap[idx] = liab
        side[idx] = "LAY"

    return pnl, cap, side


def build_sim(frame: pd.DataFrame, pred_y) -> pd.DataFrame:
    pnl, cap, side = batch_pnl(
        pred_y, frame["best_back"].values, frame["best_lay"].values,
        frame["atb_s0"].values, frame["atl_s0"].values, frame["win"].values.astype(bool),
    )
    sim = frame[["market_id", "selection_id", "y", "final_bsp", "near", "near_band", "win"]].copy()
    sim["pred_y"] = np.asarray(pred_y, dtype=np.int8)
    sim["final_band"] = frame["final_bsp"].map(price_band).values
    sim["pnl"] = pnl
    sim["cap"] = cap
    sim["side"] = side
    return sim


def pnl_tables(sim: pd.DataFrame) -> dict:
    t = sim.loc[sim["pnl"].notna()]
    if t.empty:
        z = pd.DataFrame()
        return dict(summary=dict(n=0), by_side=z, by_side_near_band=z)

    by_side = t.groupby("side", observed=True).agg(
        n=("pnl", "size"), pnl=("pnl", "sum"), cap=("cap", "sum"),
    )
    by_side["roi_pct"] = 100 * by_side["pnl"] / by_side["cap"]

    by_side_near = t.groupby(["side", "near_band"], observed=True).agg(
        n=("pnl", "size"), pnl=("pnl", "sum"), cap=("cap", "sum"),
    )
    by_side_near["roi_pct"] = 100 * by_side_near["pnl"] / by_side_near["cap"]

    cap = float(t["cap"].sum())
    summary = dict(
        n=len(t), n_back=int((t["side"] == "BACK").sum()), n_lay=int((t["side"] == "LAY").sum()),
        pnl=float(t["pnl"].sum()), cap=cap,
        roi_pct=100 * float(t["pnl"].sum() / cap) if cap else np.nan,
        hit_rate=float((t["pred_y"] == t["y"]).mean()),
        win_rate=float((t["pnl"] > 0).mean()),
    )
    return dict(summary=summary, by_side=by_side, by_side_near_band=by_side_near)


def print_pnl_report(title: str, sim: pd.DataFrame, h_sec: int) -> dict:
    art = pnl_tables(sim)
    s = art["summary"]
    print(f"\n{'=' * 56}\nTest P&L — {title}  (T-{h_sec}s)")
    print(f"Target stake ${EXPOSURE:.0f} (partial fill if book < stake), {COMM:.0%} comm\n{'=' * 56}")
    if s["n"] == 0:
        print("No trades.")
        return art
    print(f"  trades={s['n']:,}  back={s['n_back']:,}  lay={s['n_lay']:,}")
    print(f"  pnl={s['pnl']:+.2f}  capital={s['cap']:.2f}  ROI={s['roi_pct']:+.2f}%")
    print(f"  label hit={s['hit_rate']*100:.1f}%  win-rate={s['win_rate']*100:.1f}%")
    print("\nBy side:")
    print(art["by_side"].round(2).to_string())
    print("\nBy side × near_band:")
    print(art["by_side_near_band"].round(2).to_string())
    return art


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def sample_weights(y_xgb: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Inverse √near (emphasise short prices) × inverse class frequency."""
    counts = np.bincount(y_xgb, minlength=3).astype(float)
    counts = np.maximum(counts, 1.0)
    w = len(y_xgb) / (3.0 * counts[y_xgb])
    w *= 1.0 / np.sqrt(np.clip(near, 1.01, None))
    return w * (len(y_xgb) / w.sum())


def train_xgb(tr_fit: pd.DataFrame, tr_val: pd.DataFrame, params: dict | None = None,
              num_boost_round: int = 600, early_stopping: int = 50) -> tuple[xgb.Booster, dict]:
    params = params or dict(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        max_depth=3, min_child_weight=30, eta=0.04, subsample=0.85,
        colsample_bytree=0.75, gamma=0.2, reg_alpha=0.05, reg_lambda=5.0,
        tree_method="hist", verbosity=0,
    )
    Xf = tr_fit[XGB_FEATURES].values
    Xv = tr_val[XGB_FEATURES].values
    yf, yv = tr_fit["y_xgb"].values, tr_val["y_xgb"].values
    wf = sample_weights(yf, tr_fit["near"].values)

    dtrain = xgb.DMatrix(Xf, label=yf, weight=wf)
    dval = xgb.DMatrix(Xv, label=yv)
    evals_result = {}
    booster = xgb.train(
        params, dtrain, num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")], evals_result=evals_result,
        early_stopping_rounds=early_stopping, verbose_eval=50,
    )
    return booster, evals_result


def predict_proba(booster: xgb.Booster, X: np.ndarray) -> np.ndarray:
    p = booster.predict(xgb.DMatrix(X))
    return p.reshape(-1, 3) if p.ndim == 1 else p


def proba_argmax(proba: np.ndarray) -> np.ndarray:
    return np.array([XGB_TO_Y[i] for i in proba.argmax(axis=1)], dtype=np.int8)


def proba_to_pred(proba: np.ndarray, back: dict, lay: dict | None = None) -> np.ndarray:
    if lay is None:
        lay = back
    p_lay, p_noise, p_back = proba[:, 0], proba[:, 1], proba[:, 2]
    tb = (p_back >= back["tau_signal"]) & (p_back > p_lay)
    tl = (p_lay >= lay["tau_signal"]) & (p_lay >= p_back)
    if back.get("tau_noise") is not None:
        tb &= p_noise <= back["tau_noise"]
    if lay.get("tau_noise") is not None:
        tl &= p_noise <= lay["tau_noise"]
    out = np.zeros(len(proba), dtype=np.int8)
    both = tb & tl
    out[tb & ~tl] = 1
    out[tl & ~tb] = -1
    out[both] = np.where(p_back[both] > p_lay[both], 1, -1).astype(np.int8)
    return out


# ---------------------------------------------------------------------------
# Gate tuning (global + per near_band × BACK/LAY on val)
# ---------------------------------------------------------------------------

_GATE_OFF = dict(tau_signal=1.01, tau_noise=None)


def _gate_tn(tn) -> float | None:
    if tn is None or (isinstance(tn, float) and np.isnan(tn)):
        return None
    return float(tn)


def _gate_from_pick(pk: pd.Series) -> dict:
    return dict(tau_signal=float(pk["tau_signal"]), tau_noise=_gate_tn(pk["tau_noise"]))


def _gate_metrics(frame: pd.DataFrame, pred_y: np.ndarray, side: str | None = None) -> dict:
    pnl, cap, sides = batch_pnl(
        pred_y, frame["best_back"].values, frame["best_lay"].values,
        frame["atb_s0"].values, frame["atl_s0"].values, frame["win"].values.astype(bool),
    )
    m = np.isfinite(pnl)
    if side:
        m &= sides == side
    n = int(m.sum())
    if n == 0:
        return dict(n=0, roi_pct=np.nan, macro_f1_pm1=np.nan, hit_rate=np.nan, pnl=0.0, cap=0.0)

    fired = pred_y != 0
    y_t, p_t = frame["y"].values[fired], pred_y[fired]
    f1 = f1_score(y_t, p_t, labels=[-1, 1], average="macro") if len(np.unique(p_t)) > 1 else np.nan
    return dict(
        n=n, pnl=float(pnl[m].sum()), cap=float(cap[m].sum()),
        roi_pct=100 * float(pnl[m].sum() / cap[m].sum()),
        macro_f1_pm1=float(f1) if np.isfinite(f1) else np.nan,
        hit_rate=float((p_t == y_t).mean()),
    )


def sweep_gates(val: pd.DataFrame, proba: np.ndarray, side: str,
                tau_signal_grid: np.ndarray | None = None,
                tau_noise_grid: list | None = None) -> pd.DataFrame:
    tau_signal_grid = tau_signal_grid or np.round(np.arange(0.34, 0.71, 0.02), 2)
    tau_noise_grid = tau_noise_grid if tau_noise_grid is not None else [None, 0.30, 0.35, 0.40, 0.45, 0.50]
    off = _GATE_OFF
    rows = []
    for ts in tau_signal_grid:
        for tn in tau_noise_grid:
            g = dict(tau_signal=float(ts), tau_noise=_gate_tn(tn))
            pred = (proba_to_pred(proba, g, off) if side == "BACK"
                    else proba_to_pred(proba, off, g))
            row = _gate_metrics(val, pred, side)
            row.update(tau_signal=float(ts), tau_noise=tn, side=side)
            rows.append(row)
    return pd.DataFrame(rows)


def pick_gate(sweep: pd.DataFrame, min_trades: int = 15) -> pd.Series:
    el = sweep[sweep["n"] >= min_trades].copy()
    if el.empty:
        el = sweep.copy()
    score = el["roi_pct"].fillna(-np.inf)
    if not np.isfinite(score).any():
        score = el["macro_f1_pm1"].fillna(-np.inf)
    return el.loc[score.idxmax()]


def _tune_side_pair(val: pd.DataFrame, proba: np.ndarray, min_trades: int
                    ) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    sw_b, sw_l = sweep_gates(val, proba, "BACK"), sweep_gates(val, proba, "LAY")
    return (_gate_from_pick(pick_gate(sw_b, min_trades)), _gate_from_pick(pick_gate(sw_l, min_trades)),
            sw_b, sw_l)


def tune_gates(val: pd.DataFrame, proba: np.ndarray, min_trades: int = 15) -> dict:
    gb, gl, sweep_b, sweep_l = _tune_side_pair(val, proba, min_trades)

    bands = {}
    min_band = max(5, min_trades // 2)
    for band in NEAR_BANDS:
        mask = val["near_band"].values == band
        if mask.sum() < min_trades * 2:
            bands[band] = dict(back=gb, lay=gl, source="global", n_val=int(mask.sum()))
            continue
        bb, bl, _, _ = _tune_side_pair(val.loc[mask], proba[mask], min_band)
        bands[band] = dict(back=bb, lay=bl, source="band", n_val=int(mask.sum()))

    return dict(sweep_back=sweep_b, sweep_lay=sweep_l, global_gate=dict(back=gb, lay=gl),
                 by_near_band=bands)


def apply_gates(proba: np.ndarray, near_band: np.ndarray, gate: dict, *,
                mode: str = "band") -> np.ndarray:
    if mode == "global":
        g = gate["global_gate"]
        return proba_to_pred(proba, g["back"], g["lay"])
    out = np.zeros(len(proba), dtype=np.int8)
    for band, bg in gate["by_near_band"].items():
        mask = near_band == band
        if mask.any():
            out[mask] = proba_to_pred(proba[mask], bg["back"], bg["lay"])
    return out
