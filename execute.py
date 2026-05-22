"""Live trader: fires at PREDICT_HORIZON_SEC pre-jump per runner.

For every market in the universe:
    - Maintain in-memory book + Near/Far state from the stream.
    - At T-PREDICT_HORIZON_SEC, for each active runner, run `decide` with the
      drift model, fixed-point self-impact sizing, and wallet gating.
    - In PAPER_TRADING mode (default), log the action without placing orders.
    - In live mode, place book leg (LIMIT FILL_OR_KILL) + SP leg (LIMIT_ON_CLOSE).

Stream lifecycle is supervised: a tenacity-driven worker thread reconnects
forever on socket failure, so transient network/Betfair hiccups never silently
stop trading.

Run with:
    python -m betfair_formula.execute
"""

from __future__ import annotations

import json
import logging
import queue
import signal
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import betfairlightweight as bfw
import joblib
import numpy as np
from betfairlightweight.exceptions import BetfairError, SocketError
from betfairlightweight.filters import (
    streaming_market_data_filter, streaming_market_filter,
)
from betfairlightweight.streaming.listener import StreamListener
from tenacity import (
    before_sleep_log, retry, retry_if_exception_type, stop_never,
    wait_exponential_jitter,
)

from .config import (
    BETFAIR_APP_KEY, BETFAIR_CERT_PATH, BETFAIR_PASSWORD, BETFAIR_USERNAME,
    COST_BUFFER_PP, COUNTRY_CODES, EVENT_TYPE_GREYHOUNDS, KEEPALIVE_INTERVAL_S,
    KILL_SWITCH_DRAWDOWN, LADDER_DEPTH, LOGS_DIR, MARKET_TYPES,
    MAX_CONCURRENT_MARKETS, MAX_MARKET_SPREAD_TICKS, MAX_RISK_PER_MARKET,
    MIN_MARKET_VOL, MODELS_DIR, PAPER_TRADING, PREDICT_HORIZON_SEC,
    STREAM_TIMEOUT_S, STREAM_WATCHDOG_SILENCE_S, STRATEGY_REF, WALLET,
    bf_market_time_ms, require_credentials,
)
from .formula import Book, max_stake_under_wallet

log = logging.getLogger("execute")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS_DIR / "execute.log"),
              logging.StreamHandler(sys.stdout)],
)


# ---------------------------------------------------------------------------
# Wallet / state
# ---------------------------------------------------------------------------

@dataclass
class Wallet:
    total: float
    realised_pnl: float = 0.0
    open: dict[str, float] = field(default_factory=dict)

    @property
    def ringfenced(self) -> float:
        return sum(self.open.values())

    @property
    def available(self) -> float:
        return self.total - self.ringfenced

    def can_take(self, capital: float) -> bool:
        return (capital <= self.available
                and capital <= MAX_RISK_PER_MARKET
                and len(self.open) < MAX_CONCURRENT_MARKETS)

    def reserve(self, market_id: str, capital: float) -> None:
        self.open[market_id] = capital

    def settle(self, market_id: str, pnl: float) -> None:
        self.open.pop(market_id, None)
        self.realised_pnl += pnl
        self.total += pnl


@dataclass
class RunnerState:
    last_book: Book | None = None
    last_near: float = float("nan")
    last_far: float = float("nan")
    last_ltp: float = float("nan")
    total_matched: float = 0.0


@dataclass
class MarketState:
    jump_time_ms: int | None = None
    fired: bool = False
    runners: dict[int, RunnerState] = field(default_factory=dict)
    market_matched: float = 0.0
    closed: bool = False


# ---------------------------------------------------------------------------
# Stream handlers
# ---------------------------------------------------------------------------

def _update_state(state: MarketState, mb) -> None:
    md = mb.market_definition
    if md and md.market_time and state.jump_time_ms is None:
        state.jump_time_ms = bf_market_time_ms(md.market_time)
    if md and md.status == "CLOSED":
        state.closed = True
    state.market_matched = float(mb.total_matched or state.market_matched)
    for r in mb.runners:
        if r.status != "ACTIVE":
            continue
        rs = state.runners.setdefault(r.selection_id, RunnerState())
        ex = r.ex
        atb = [(lvl.price, lvl.size) for lvl in (ex.available_to_back or [])[:LADDER_DEPTH]]
        atl = [(lvl.price, lvl.size) for lvl in (ex.available_to_lay or [])[:LADDER_DEPTH]]
        rs.last_book = Book.from_levels(atb, atl)
        if r.sp:
            if r.sp.near_price is not None:
                rs.last_near = float(r.sp.near_price)
            if r.sp.far_price is not None:
                rs.last_far = float(r.sp.far_price)
        if r.last_price_traded is not None:
            rs.last_ltp = float(r.last_price_traded)
        if r.total_matched is not None:
            rs.total_matched = float(r.total_matched)


# ---------------------------------------------------------------------------
# Order placement / logging
# ---------------------------------------------------------------------------

def _log_action(record: dict, fh) -> None:
    fh.write(json.dumps(record, default=str) + "\n")
    fh.flush()


def _place_orders(client, market_id: str, selection_id: int, plan: dict) -> Any:
    """Book leg as LIMIT FILL_OR_KILL; SP leg as LIMIT_ON_CLOSE with a 1-tick guard."""
    book_price = plan["avg_price"]
    book_size = plan["matched"]
    sp_size = plan["hedge"]
    book_side = plan["book_side"]
    sp_side = plan["sp_side"]
    sp_guard = (plan["p_hat"] - 0.01) if sp_side == "BACK" else (plan["p_hat"] + 0.01)
    sp_liability = plan["liability"] if sp_side == "LAY" else sp_size

    instructions = [
        dict(selectionId=selection_id, side=book_side, orderType="LIMIT",
             limitOrder=dict(size=round(book_size, 2), price=book_price,
                             persistenceType="LAPSE", timeInForce="FILL_OR_KILL")),
        dict(selectionId=selection_id, side=sp_side, orderType="LIMIT_ON_CLOSE",
             limitOnCloseOrder=dict(liability=round(sp_liability, 2), price=sp_guard)),
    ]
    return client.betting.place_orders(market_id=market_id, instructions=instructions,
                                       customer_strategy_ref=STRATEGY_REF)


def _process_fire(market_id: str, sid: int, rs: RunnerState, state: MarketState,
                  ttj_sec: float, model, wallet: Wallet, client, fh) -> None:
    if rs.last_book is None or np.isnan(rs.last_far):
        return
    if state.market_matched < MIN_MARKET_VOL:
        return
    if rs.last_book.spread_ticks > MAX_MARKET_SPREAD_TICKS:
        return

    plan = max_stake_under_wallet(
        near=rs.last_near, far=rs.last_far, book=rs.last_book,
        ttj_sec=ttj_sec, drift_model=model, wallet_avail=wallet.available,
        cost_buffer_pp=COST_BUFFER_PP,
    )
    record = dict(ts=time.time(), market_id=market_id, selection_id=sid,
                  ttj_sec=ttj_sec, paper=PAPER_TRADING, plan=plan)
    if plan["action"] != "execute":
        _log_action(record, fh)
        return

    if not wallet.can_take(plan["capital_required"]):
        record["reason"] = "wallet_or_concurrent_cap"
        _log_action(record, fh)
        return

    if PAPER_TRADING:
        log.info("PAPER %s/%d case=%d edge=%.2fpp profit=%.2f cap=%.2f",
                 market_id, sid, plan["case"], plan["edge_pp"],
                 plan["locked_profit"], plan["capital_required"])
        _log_action(record, fh)
        return

    try:
        resp = _place_orders(client, market_id, sid, plan)
        record["place_response"] = getattr(resp, "_data", str(resp))
        wallet.reserve(market_id, plan["capital_required"])
        log.info("LIVE  %s/%d case=%d cap=%.2f", market_id, sid, plan["case"],
                 plan["capital_required"])
    except Exception as e:
        log.exception("order placement failed: %s", e)
        record["error"] = str(e)
    _log_action(record, fh)


def _settle_closed_markets(client, wallet: Wallet, closed_pending: set[str],
                           pnl_cache: dict[str, float], fh) -> None:
    if not closed_pending or PAPER_TRADING:
        return
    try:
        cleared = client.betting.list_cleared_orders(
            bet_status="SETTLED", market_ids=list(closed_pending),
            customer_strategy_refs=[STRATEGY_REF],
        ).cleared_orders or []
    except Exception as e:
        log.warning("cleared_orders failed: %s", e)
        return
    for o in cleared:
        pnl_cache[o.market_id] = pnl_cache.get(o.market_id, 0.0) + (o.profit or 0.0)
    for mid in list(closed_pending):
        if mid in pnl_cache:
            wallet.settle(mid, pnl_cache.pop(mid))
            closed_pending.discard(mid)
            fh.write(json.dumps(dict(ts=time.time(), event="settled", market_id=mid,
                                     wallet_total=wallet.total)) + "\n")


# ---------------------------------------------------------------------------
# Stream supervisor
# ---------------------------------------------------------------------------

# See collector.py for the rationale on the SP_ field choice.
STREAM_FIELDS = [
    "EX_BEST_OFFERS_DISP", "EX_LTP", "EX_MARKET_DEF", "EX_TRADED",
    "SP_PROJECTED", "SP_TRADED",
]


def _run_stream_supervisor(client: bfw.APIClient, out_q: queue.Queue,
                           stop_event: threading.Event) -> None:
    @retry(
        wait=wait_exponential_jitter(initial=2, max=120),
        stop=stop_never,
        retry=retry_if_exception_type((SocketError, BetfairError, ConnectionError, OSError)),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=False,
    )
    def _attempt() -> None:
        if stop_event.is_set():
            return
        try:
            client.keep_alive()
        except Exception as e:
            log.warning("keep_alive failed before connect (%s); using existing session", e)

        listener = StreamListener(output_queue=out_q, max_latency=2.0,
                                  cumulative_runner_tv=True)
        stream = client.streaming.create_stream(
            listener=listener, unique_id=1, timeout=STREAM_TIMEOUT_S,
        )
        stream.subscribe_to_markets(
            market_filter=streaming_market_filter(
                event_type_ids=[EVENT_TYPE_GREYHOUNDS],
                country_codes=COUNTRY_CODES, market_types=MARKET_TYPES),
            market_data_filter=streaming_market_data_filter(
                fields=STREAM_FIELDS, ladder_levels=LADDER_DEPTH),
            conflate_ms=0,
        )
        log.info("stream subscribed (fields=%s, depth=%d)", STREAM_FIELDS, LADDER_DEPTH)
        try:
            stream.start()
        finally:
            try:
                stream.stop()
            except Exception:
                pass
        if not stop_event.is_set():
            raise SocketError("stream.start exited cleanly; forcing reconnect")

    try:
        _attempt()
    except Exception:
        log.exception("stream supervisor terminated")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _login() -> bfw.APIClient:
    require_credentials()
    client = bfw.APIClient(BETFAIR_USERNAME, BETFAIR_PASSWORD,
                           app_key=BETFAIR_APP_KEY, certs=BETFAIR_CERT_PATH)
    if BETFAIR_CERT_PATH:
        client.login()
    else:
        client.login_interactive()
    return client


def run() -> None:
    model_path = MODELS_DIR / f"drift_h{PREDICT_HORIZON_SEC}.joblib"
    if not model_path.exists():
        log.warning("no model at %s — running as Far-only (no learned drift)", model_path)
        model = None
    else:
        model = joblib.load(model_path)
        log.info("loaded drift model %s", model_path)

    client = _login()
    wallet = Wallet(total=WALLET)
    log.info("wallet=%.2f horizon=%ds paper=%s",
             wallet.total, PREDICT_HORIZON_SEC, PAPER_TRADING)

    out_q: queue.Queue = queue.Queue()
    states: dict[str, MarketState] = defaultdict(MarketState)
    closed_pending: set[str] = set()
    pnl_cache: dict[str, float] = {}
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    fh = (LOGS_DIR / f"actions_{day}.jsonl").open("a")
    stop_event = threading.Event()

    def _stop(*_):
        log.info("stopping; final wallet=%.2f realised=%.2f",
                 wallet.total, wallet.realised_pnl)
        stop_event.set()
        fh.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    threading.Thread(target=_run_stream_supervisor,
                     args=(client, out_q, stop_event), daemon=True).start()

    last_data_ts = time.monotonic()
    last_keepalive = time.monotonic()
    silence_warned = False

    while not stop_event.is_set():
        if wallet.realised_pnl <= -KILL_SWITCH_DRAWDOWN:
            log.error("KILL SWITCH: realised P&L=%.2f <= -%.2f",
                      wallet.realised_pnl, KILL_SWITCH_DRAWDOWN)
            _stop()

        now = time.monotonic()

        if not silence_warned and (now - last_data_ts) > STREAM_WATCHDOG_SILENCE_S:
            log.warning("no stream data for >%.0fs; supervisor should be reconnecting",
                        STREAM_WATCHDOG_SILENCE_S)
            silence_warned = True

        if now - last_keepalive >= KEEPALIVE_INTERVAL_S:
            try:
                client.keep_alive()
            except Exception as e:
                log.warning("periodic keep_alive failed: %s", e)
            last_keepalive = now

        try:
            books = out_q.get(timeout=5)
        except queue.Empty:
            _settle_closed_markets(client, wallet, closed_pending, pnl_cache, fh)
            continue

        last_data_ts = now
        silence_warned = False
        now_ms = int(time.time() * 1000)
        for mb in books:
            mid = mb.market_id
            state = states[mid]
            _update_state(state, mb)
            if state.closed:
                closed_pending.add(mid)
                continue
            if state.fired or state.jump_time_ms is None:
                continue
            if state.jump_time_ms - now_ms > PREDICT_HORIZON_SEC * 1000:
                continue
            state.fired = True
            ttj_sec = max(0.0, (state.jump_time_ms - now_ms) / 1000.0)
            for sid, rs in state.runners.items():
                _process_fire(mid, sid, rs, state, ttj_sec, model, wallet, client, fh)

        _settle_closed_markets(client, wallet, closed_pending, pnl_cache, fh)


if __name__ == "__main__":
    run()
