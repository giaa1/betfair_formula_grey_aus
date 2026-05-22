"""BSP formula, prediction, and self-impact sizing.

Everything here is pure functions of book state + numbers. No I/O, no Betfair.
The order-book convention follows Betfair's API:
    atb_p / atb_s: AVAILABLE_TO_BACK side  (lay orders sitting in book, descending price)
    atl_p / atl_s: AVAILABLE_TO_LAY side   (back orders sitting in book, ascending price)
A backer at SP candidate p is matched by lay-side liquidity, which comes from:
    - atb_p[i] with price >= p  (lay order at q >= p is happy to lay at p, p<=q)
A layer at SP candidate p is matched by back-side liquidity, which comes from:
    - atl_p[i] with price <= p  (back order at q <= p is happy to back at p, p>=q)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def make_ladder(max_price: float = 1000.0) -> np.ndarray:
    cuts = ((2, 100), (3, 50), (4, 20), (6, 10), (10, 5),
            (20, 2), (30, 1), (50, 0.5), (100, 0.2), (max_price, 0.1))
    p, prices = 1.01, [1.01]
    for limit, inv_step in cuts:
        step = 1.0 / inv_step
        while p + step <= limit + 1e-9:
            p = round(p + step, 2)
            prices.append(p)
    return np.asarray(prices)


LADDER = make_ladder()


def tick(p) -> np.ndarray:
    return np.searchsorted(LADDER, np.asarray(p, dtype=float), side="right") - 1


@dataclass
class Book:
    atb_p: np.ndarray
    atb_s: np.ndarray
    atl_p: np.ndarray
    atl_s: np.ndarray

    @classmethod
    def from_levels(cls, atb: list[tuple[float, float]], atl: list[tuple[float, float]]) -> "Book":
        atb = [(p, s) for p, s in atb if p and s and s > 0]
        atl = [(p, s) for p, s in atl if p and s and s > 0]
        atb_p = np.array([p for p, _ in atb], dtype=float)
        atb_s = np.array([s for _, s in atb], dtype=float)
        atl_p = np.array([p for p, _ in atl], dtype=float)
        atl_s = np.array([s for _, s in atl], dtype=float)
        return cls(atb_p, atb_s, atl_p, atl_s)

    @property
    def best_back(self) -> float:
        return float(self.atb_p.max()) if self.atb_p.size else float("nan")

    @property
    def best_lay(self) -> float:
        return float(self.atl_p.min()) if self.atl_p.size else float("nan")

    @property
    def spread_ticks(self) -> float:
        if not (self.atb_p.size and self.atl_p.size):
            return float("nan")
        return float(tick(self.best_lay) - tick(self.best_back))


def book_only_bsp(book: Book, ladder: np.ndarray = LADDER,
                  my_sp_back: float = 0.0, my_sp_lay: float = 0.0) -> float:
    """Equilibrium price assuming visible book + (optional) own SP orders participate.

    Back-side demand at p: atl with price <= p, plus my unconditional SP back.
    Lay-side demand at p: atb with price >= p, plus my unconditional SP lay.
    Zero crossing of (back - lay) is BSP. Linear-interpolate across the ladder.
    """
    if not (book.atb_p.size and book.atl_p.size):
        return float("nan")
    back = np.array([book.atl_s[book.atl_p <= p].sum() + my_sp_back for p in ladder])
    lay  = np.array([book.atb_s[book.atb_p >= p].sum() + my_sp_lay  for p in ladder])
    diff = back - lay
    cross = np.where(np.diff(np.sign(diff)) != 0)[0]
    if cross.size == 0:
        return float(ladder[-1] if diff[-1] < 0 else ladder[0])
    i = cross[0]
    d1, d2 = diff[i], diff[i + 1]
    if d1 == d2:
        return float(ladder[i])
    return float(ladder[i] - d1 * (ladder[i + 1] - ladder[i]) / (d2 - d1))


FEATURE_COLS = ["sp_shift", "book_shift", "spread_ticks", "ttj_sec",
                "book_only", "log_inv_book_only"]


def features(near: float, far: float, book: Book, ttj_sec: float) -> dict:
    """Drift-model features. Robust to missing Near (falls back to Far)."""
    near = float(far if near is None or np.isnan(near) else near)
    far = float(far)
    bo = book_only_bsp(book)
    return dict(
        near=near, far=far, book_only=bo,
        sp_shift=bo - far,
        book_shift=near - far,
        spread_ticks=book.spread_ticks,
        ttj_sec=float(ttj_sec),
        log_inv_book_only=float(np.log(1.0 / bo)) if bo > 1 else float("nan"),
    )


def predict_bsp(near: float, far: float, book: Book, ttj_sec: float,
                drift_model=None) -> float:
    """Anchor on Far Price; add learned drift if model provided."""
    if far is None or np.isnan(far):
        return float("nan")
    if drift_model is None:
        return float(far)
    f = features(near, far, book, ttj_sec)
    x = np.array([[f[c] for c in FEATURE_COLS]])
    if not np.all(np.isfinite(x)):
        return float(far)
    return float(far) + float(drift_model.predict(x)[0])


def _walk(levels: list[tuple[float, float]], target: float) -> tuple[float, float]:
    """Walk price levels in order, take up to `target` total stake. Returns (matched, avg_price)."""
    matched, paid = 0.0, 0.0
    for price, size in levels:
        if matched >= target:
            break
        take = min(size, target - matched)
        matched += take
        paid += take * price
    return matched, (paid / matched if matched > 0 else float("nan"))


def size_locked(p_hat_naive: float, book: Book, target_stake: float, side: str,
                cost_buffer_pp: float = 0.5, max_iter: int = 20) -> dict:
    """Build proposed locked trade and iterate self-impact to fixed point.

    Self-impact is computed by re-running `book_only_bsp` with my own SP orders
    injected; the shift in book-only equilibrium is added to `p_hat_naive`.
    This is structurally correct (uses the actual formula) and conservative
    (visible book has less depth than visible+SP-queue, so estimated shift is
    an upper bound on actual shift -> smaller, safer stakes).

    side: "lay_book_back_sp"  -> Case 1 (P_hat > best_lay): lay book, back SP
          "back_book_lay_sp"  -> Case 2 (P_hat < best_back): back book, lay SP
    """
    if side == "lay_book_back_sp":
        levels = sorted(zip(book.atl_p, book.atl_s))               # ascending price
    else:
        levels = sorted(zip(book.atb_p, book.atb_s), reverse=True)  # descending price

    matched, avg_price = _walk(levels, target_stake)
    if matched <= 0 or np.isnan(avg_price):
        return dict(action="skip", reason="empty_book")

    bo_base = book_only_bsp(book)
    if np.isnan(bo_base):
        return dict(action="skip", reason="nan_book_only")

    p_hat, hedge = float(p_hat_naive), 0.0
    for _ in range(max_iter):
        new_hedge = matched * avg_price / p_hat
        if not np.isfinite(new_hedge) or new_hedge <= 0:
            new_hedge = matched   # degenerate guard
        if side == "lay_book_back_sp":
            bo_with = book_only_bsp(book, my_sp_back=new_hedge)
        else:
            bo_with = book_only_bsp(book, my_sp_lay=new_hedge)
        if np.isnan(bo_with):
            break
        new_p_hat = float(p_hat_naive) + (bo_with - bo_base)
        if abs(new_hedge - hedge) < 0.01 and abs(new_p_hat - p_hat) < 1e-4:
            hedge, p_hat = new_hedge, new_p_hat
            break
        hedge, p_hat = new_hedge, new_p_hat

    if side == "lay_book_back_sp":
        edge_pp = (p_hat - avg_price) / p_hat * 100.0
        liability = matched * (avg_price - 1.0)
        stake = hedge
        sp_side, book_side = "BACK", "LAY"
    else:
        edge_pp = (avg_price - p_hat) / avg_price * 100.0
        liability = hedge * (p_hat - 1.0)
        stake = matched
        sp_side, book_side = "LAY", "BACK"

    if edge_pp < cost_buffer_pp:
        return dict(action="skip", reason=f"edge {edge_pp:.2f}pp < {cost_buffer_pp}pp",
                    p_hat=p_hat, avg_price=avg_price, matched=matched, hedge=hedge,
                    edge_pp=edge_pp)

    return dict(
        action="execute", side=side,
        p_hat=p_hat, avg_price=avg_price,
        matched=matched, hedge=hedge,
        sp_side=sp_side, book_side=book_side,
        edge_pp=edge_pp,
        locked_profit=matched * edge_pp / 100.0,
        liability=liability, stake=stake,
        capital_required=liability + stake,
    )


def decide(near: float, far: float, book: Book, ttj_sec: float, drift_model,
           target_stake: float, cost_buffer_pp: float = 0.5) -> dict:
    """Top-level: predict BSP, classify case, propose sized trade."""
    p_hat = predict_bsp(near, far, book, ttj_sec, drift_model)
    if np.isnan(p_hat):
        return dict(action="skip", reason="nan_prediction")
    bb, bl = book.best_back, book.best_lay
    if np.isnan(bb) or np.isnan(bl):
        return dict(action="skip", reason="empty_book")
    if p_hat > bl:
        plan = size_locked(p_hat, book, target_stake, "lay_book_back_sp", cost_buffer_pp)
        return {**plan, "case": 1, "p_hat_naive": p_hat}
    if p_hat < bb:
        plan = size_locked(p_hat, book, target_stake, "back_book_lay_sp", cost_buffer_pp)
        return {**plan, "case": 2, "p_hat_naive": p_hat}
    return dict(action="skip", reason="inside_spread", case=3,
                p_hat=p_hat, best_back=bb, best_lay=bl)


def max_stake_under_wallet(near: float, far: float, book: Book, ttj_sec: float,
                           drift_model, wallet_avail: float,
                           cost_buffer_pp: float = 0.5,
                           candidates=(10, 25, 50, 100, 200, 500, 1000, 2000)) -> dict:
    """Largest candidate stake whose plan clears edge AND fits inside wallet_avail.

    Walks candidates upward; once edge fails, larger stakes also fail (self-impact
    monotonically reduces edge). If a candidate clears edge but exceeds wallet,
    scales matched stake by the wallet ratio (with a 3% safety buffer) and re-decides.
    """
    last_good = None
    for s in candidates:
        plan = decide(near, far, book, ttj_sec, drift_model, s, cost_buffer_pp)
        if plan["action"] != "execute":
            break
        if plan["capital_required"] <= wallet_avail:
            last_good = plan
            continue
        scale = wallet_avail / plan["capital_required"]
        scaled = decide(near, far, book, ttj_sec, drift_model,
                        plan["matched"] * scale * 0.97, cost_buffer_pp)
        if scaled["action"] == "execute" and scaled["capital_required"] <= wallet_avail:
            last_good = scaled
        break
    return last_good or dict(action="skip", reason="no_stake_fits_or_clears_edge")
