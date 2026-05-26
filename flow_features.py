"""Horizon-scalar flow proxies over [t_end - lookback, t_end].

Sign convention (heuristic, not exchange aggressor):
  lr_imb, pv_imb > 0  → more volume above reference mid (lengthening pressure).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-9
_SNAP_FLOW_COLS = ["publish_time", "selection_id", "atb_p0", "atb_s0", "atl_p0", "atl_s0"]
_TRD_FLOW_COLS = ["publish_time", "selection_id", "price", "delta_size"]
_FLOW_OUT = ["lr_imb", "book_ofi", "act_vol", "pv_imb"]


def _ends(horizon: pd.DataFrame) -> pd.DataFrame:
    return horizon[["selection_id", "publish_time"]].rename(columns={"publish_time": "t_end"})


def _window(df: pd.DataFrame, ends: pd.DataFrame, lookback_ms: int) -> pd.DataFrame:
    if df.empty:
        return df
    m = df.merge(ends, on="selection_id", how="inner")
    pt = m["publish_time"].astype("int64")
    t0 = m["t_end"].astype("int64") - lookback_ms
    w = m[(pt <= m["t_end"].astype("int64")) & (pt >= t0)]
    return w.sort_values(["selection_id", "publish_time"], kind="mergesort")


def _book_ofi_l0(g: pd.DataFrame) -> float:
    bb = g["atb_p0"].to_numpy(dtype=float, copy=False)
    bl = g["atl_p0"].to_numpy(dtype=float, copy=False)
    bas = g["atb_s0"].to_numpy(dtype=float, copy=False)
    als = g["atl_s0"].to_numpy(dtype=float, copy=False)
    if len(bb) < 2:
        return 0.0
    d_bb = np.diff(bb, prepend=bb[0])
    d_bl = np.diff(bl, prepend=bl[0])
    d_bas = np.diff(bas, prepend=bas[0])
    d_als = np.diff(als, prepend=als[0])
    e_bid = np.where(d_bb > 0, bas, np.where(d_bb == 0, d_bas, 0.0))
    e_ask = np.where(d_bl < 0, als, np.where(d_bl == 0, d_als, 0.0))
    return float((e_bid - e_ask).sum() / (float(np.nanmean(bas + als)) + _EPS))


def _asof_quotes(trd: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """merge_asof per runner (publish_time resets across selection_id)."""
    qcols = [c for c in quotes.columns if c != "selection_id"]
    parts: list[pd.DataFrame] = []
    for sid, tl in trd.groupby("selection_id", sort=False):
        qr = quotes.loc[quotes["selection_id"] == sid, qcols].sort_values("publish_time")
        if qr.empty:
            continue
        tl = tl.sort_values("publish_time")
        parts.append(pd.merge_asof(tl, qr, on="publish_time", direction="backward"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _trade_flow(trd_w: pd.DataFrame, snap_w: pd.DataFrame) -> pd.DataFrame:
    """Per selection_id: lr_imb, act_vol, pv_imb."""
    empty = pd.DataFrame(columns=["selection_id", "lr_imb", "act_vol", "pv_imb"])
    if trd_w.empty:
        return empty

    quotes = snap_w.dropna(subset=["atb_p0", "atl_p0"]).sort_values(
        ["selection_id", "publish_time"], kind="mergesort",
    )
    trd = trd_w.sort_values(["selection_id", "publish_time"], kind="mergesort")
    m = _asof_quotes(trd, quotes)
    m = m.dropna(subset=["price", "delta_size", "atb_p0", "atl_p0"])
    if m.empty:
        return empty

    price = m["price"].astype(float)
    dv = m["delta_size"].astype(float)
    mid = (m["atb_p0"].astype(float) + m["atl_p0"].astype(float)) * 0.5
    sign = np.where(price > mid, 1.0, np.where(price < mid, -1.0, 0.0))
    m = m.assign(_signed=sign * dv, _vol=dv)

    agg = m.groupby("selection_id", observed=True).agg(
        signed=("_signed", "sum"), vol=("_vol", "sum"),
    ).reset_index()
    agg["lr_imb"] = agg["signed"] / (agg["vol"] + _EPS)
    agg["act_vol"] = np.log1p(agg["vol"])

    first = snap_w.sort_values(["selection_id", "publish_time"]).groupby(
        "selection_id", observed=True,
    ).first().reset_index()
    first["mid0"] = (first["atb_p0"].astype(float) + first["atl_p0"].astype(float)) * 0.5
    m = m.merge(first[["selection_id", "mid0"]], on="selection_id", how="left")
    mid0 = m["mid0"].astype(float)
    m["_va"] = np.where(price > mid0, dv, 0.0)
    m["_vb"] = np.where(price < mid0, dv, 0.0)
    pv = m.groupby("selection_id", observed=True).agg(
        vol_above=("_va", "sum"), vol_below=("_vb", "sum"),
    ).reset_index()
    agg = agg.merge(pv, on="selection_id", how="left")
    agg["pv_imb"] = (agg["vol_above"] - agg["vol_below"]) / (
        agg["vol_above"] + agg["vol_below"] + _EPS
    )
    return agg[["selection_id", "lr_imb", "act_vol", "pv_imb"]]


def attach_flow_features(
    horizon: pd.DataFrame,
    snap: pd.DataFrame,
    trd: pd.DataFrame | None,
    lookback_sec: float,
) -> pd.DataFrame:
    lookback_ms = int(lookback_sec * 1000)
    ends = _ends(horizon)
    out = horizon.copy()
    for c in _FLOW_OUT:
        out[c] = 0.0

    snap_cols = [c for c in _SNAP_FLOW_COLS if c in snap.columns]
    snap_f = snap[snap_cols].copy() if snap_cols else pd.DataFrame()
    snap_w = _window(snap_f, ends, lookback_ms) if not snap_f.empty else snap_f

    if not snap_w.empty:
        bo = snap_w.groupby("selection_id", observed=True).apply(_book_ofi_l0, include_groups=False)
        out["book_ofi"] = out["selection_id"].map(bo).fillna(0.0)

    if trd is not None and not trd.empty:
        trd_cols = [c for c in _TRD_FLOW_COLS if c in trd.columns]
        trd_w = _window(trd[trd_cols], ends, lookback_ms)
        q = snap_w if not snap_w.empty else snap_f
        tf = _trade_flow(trd_w, q)
        if not tf.empty:
            out = out.drop(columns=["lr_imb", "act_vol", "pv_imb"], errors="ignore").merge(
                tf, on="selection_id", how="left",
            )
            for c in ("lr_imb", "act_vol", "pv_imb"):
                out[c] = out[c].fillna(0.0)

    return out
