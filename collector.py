"""Live UK greyhound collector.

Subscribes to the Betfair Exchange Stream API, captures one snapshot per
(market, runner, publish_time) with:
    - exchange ladder depth (atb/atl)
    - SP queue ladder depth (spb/spl)        ← from SP_AVAILABLE
    - Near/Far + LTP + per-runner total matched
    - per-epoch trade deltas (derived from cumulative traded volume)

On market close (or shutdown), flushes per-market parquet files:
    {DATA_DIR}/snap/YYYY-MM-DD/{market_id}.parquet
    {DATA_DIR}/trd/YYYY-MM-DD/{market_id}.parquet
    {DATA_DIR}/out/YYYY-MM-DD/{market_id}.parquet

Open-market state is also periodically mirrored to {snap,trd}_partial/ so a
crash loses at most PARTIAL_FLUSH_INTERVAL_S worth of in-flight data.

Run with:
    python -m betfair_formula.collector
"""

from __future__ import annotations

import logging
import math
import queue
import signal
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import betfairlightweight as bfw
import pandas as pd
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
    BETFAIR_APP_KEY, BETFAIR_PASSWORD, BETFAIR_USERNAME, COUNTRY_CODES, DATA_DIR,
    EVENT_TYPE_GREYHOUNDS, KEEPALIVE_INTERVAL_S, LADDER_DEPTH, LOGS_DIR,
    MARKET_TYPES, PARTIAL_FLUSH_INTERVAL_S, STREAM_TIMEOUT_S,
    STREAM_WATCHDOG_SILENCE_S, bf_market_time_ms, require_credentials,
)

log = logging.getLogger("collector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS_DIR / "collector.log"),
              logging.StreamHandler(sys.stdout)],
)


# ---------------------------------------------------------------------------
# Login / state
# ---------------------------------------------------------------------------

def _login() -> bfw.APIClient:
    require_credentials()
    c = bfw.APIClient(BETFAIR_USERNAME, BETFAIR_PASSWORD, app_key=BETFAIR_APP_KEY)
    c.login_interactive()
    return c


def _float_or_none(v: Any) -> float | None:
    """Betfair stream may emit missing numerics as 'NaN' or inf."""
    if v is None or v == "NaN":
        return None
    x = float(v)
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------------------
# Row extraction
# ---------------------------------------------------------------------------

def _snap_row(mb) -> list[dict]:
    """One row per ACTIVE runner from a market_book event.

    SP ladders are persisted using the underlying stream-message keys:
        spb_* = SP back queue   (sp.lay_liability_taken on the resource)
        spl_* = SP lay queue    (sp.back_stake_taken on the resource)
    """
    pt = mb.publish_time_epoch
    md = mb.market_definition
    if md is None or md.market_time is None:
        return []
    jt = bf_market_time_ms(md.market_time)
    ttj_ms = jt - pt
    rows: list[dict] = []
    for r in mb.runners:
        if r.status != "ACTIVE":
            continue
        ex, sp = r.ex, r.sp
        row: dict[str, Any] = dict(
            publish_time=pt, market_id=mb.market_id, selection_id=r.selection_id,
            ttj_ms=ttj_ms, jump_time=jt,
            ltp=_float_or_none(r.last_price_traded),
            total_matched=_float_or_none(r.total_matched),
            near_price=_float_or_none(getattr(sp, "near_price", None)) if sp else None,
            far_price=_float_or_none(getattr(sp, "far_price", None)) if sp else None,
        )
        atb_book = ex.available_to_back or []
        atl_book = ex.available_to_lay or []
        spb_book = (sp.lay_liability_taken if sp else None) or []
        spl_book = (sp.back_stake_taken if sp else None) or []
        for i in range(LADDER_DEPTH):
            atb = atb_book[i] if i < len(atb_book) else None
            atl = atl_book[i] if i < len(atl_book) else None
            spb = spb_book[i] if i < len(spb_book) else None
            spl = spl_book[i] if i < len(spl_book) else None
            row[f"atb_p{i}"] = _float_or_none(atb.price) if atb else None
            row[f"atb_s{i}"] = _float_or_none(atb.size) if atb else None
            row[f"atl_p{i}"] = _float_or_none(atl.price) if atl else None
            row[f"atl_s{i}"] = _float_or_none(atl.size) if atl else None
            row[f"spb_p{i}"] = _float_or_none(spb.price) if spb else None
            row[f"spb_s{i}"] = _float_or_none(spb.size) if spb else None
            row[f"spl_p{i}"] = _float_or_none(spl.price) if spl else None
            row[f"spl_s{i}"] = _float_or_none(spl.size) if spl else None
        rows.append(row)
    return rows


def _traded_cum(mb) -> list[dict]:
    """Cumulative traded volume per (runner, price); diff'd to deltas at flush."""
    pt = mb.publish_time_epoch
    md = mb.market_definition
    if md is None or md.market_time is None:
        return []
    rows: list[dict] = []
    for r in mb.runners:
        if r.status != "ACTIVE" or not r.ex.traded_volume:
            continue
        for tv in r.ex.traded_volume:
            rows.append(dict(
                publish_time=pt, market_id=mb.market_id, selection_id=r.selection_id,
                price=_float_or_none(tv.price), cum_size=_float_or_none(tv.size),
            ))
    return rows


def _outcomes_row(mb) -> list[dict]:
    """Per-runner outcomes from the CLOSED market_book."""
    rows = []
    for r in mb.runners:
        actual = getattr(r.sp, "actual_sp", None) if r.sp else None
        rows.append(dict(
            market_id=mb.market_id, selection_id=r.selection_id,
            actual_bsp=_float_or_none(actual), status=r.status,
            winner=1 if r.status == "WINNER" else 0,
        ))
    return rows


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _cum_to_deltas(trades_cum: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(trades_cum).sort_values(["selection_id", "price", "publish_time"])
    df["delta_size"] = (df.groupby(["selection_id", "price"])["cum_size"]
                          .diff().fillna(df["cum_size"]))
    return df[df["delta_size"] > 0].drop(columns="cum_size")


def _write_parquet(sub: str, day: str, market_id: str, df: pd.DataFrame) -> None:
    d = DATA_DIR / sub / day
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{market_id}.parquet", compression="zstd", index=False)


def _write_final(market_id: str, snaps: list[dict], trades_cum: list[dict],
                 outcomes: list[dict], day: str) -> None:
    if not snaps:
        return
    _write_parquet("snap", day, market_id, pd.DataFrame(snaps))
    if outcomes:
        _write_parquet("out", day, market_id, pd.DataFrame(outcomes))
    if trades_cum:
        _write_parquet("trd", day, market_id, _cum_to_deltas(trades_cum))
    log.info("wrote %s (%d snaps, %d trade-rows, %d outcomes)",
             market_id, len(snaps), len(trades_cum), len(outcomes))


def _write_partial(market_id: str, snaps: list[dict], trades_cum: list[dict],
                   day: str) -> None:
    if snaps:
        _write_parquet("snap_partial", day, market_id, pd.DataFrame(snaps))
    if trades_cum:
        _write_parquet("trd_partial", day, market_id, _cum_to_deltas(trades_cum))


# ---------------------------------------------------------------------------
# Stream supervisor (tenacity-driven reconnect with exponential backoff + jitter)
# ---------------------------------------------------------------------------

# SP_AVAILABLE is only valid for the listMarketBook REST endpoint, NOT the stream
# (Betfair rejects the whole subscription if it's present). The unmatched SP queue
# (spb/spl, exposed as `sp.lay_liability_taken` / `sp.back_stake_taken`) is sent
# in the rc payload alongside SP_PROJECTED's Near/Far. SP_TRADED adds the matched
# SP ladder for completeness.
STREAM_FIELDS = [
    "EX_BEST_OFFERS_DISP", "EX_LTP", "EX_MARKET_DEF", "EX_TRADED",
    "SP_PROJECTED", "SP_TRADED",
]


def _run_stream_supervisor(client: bfw.APIClient, out_q: queue.Queue,
                           stop_event: threading.Event) -> None:
    """Own the stream lifecycle. Reconnects forever on socket failure.

    Tenacity retries on transport errors; clean returns (i.e. stream.start
    exited without raising) are treated as anomalous and force a reconnect.
    """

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
            stream.start()  # blocks until socket dies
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

def run() -> None:
    client = _login()
    out_q: queue.Queue = queue.Queue()
    snaps: dict[str, list[dict]] = defaultdict(list)
    trades: dict[str, list[dict]] = defaultdict(list)
    closed: set[str] = set()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    stop_event = threading.Event()

    def _shutdown(*_):
        log.info("shutdown: flushing %d open markets", len(snaps) - len(closed))
        stop_event.set()
        for mid in list(snaps):
            if mid not in closed:
                _write_final(mid, snaps[mid], trades[mid], [], today)
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    threading.Thread(target=_run_stream_supervisor,
                     args=(client, out_q, stop_event), daemon=True).start()

    last_data_ts = time.monotonic()
    last_partial = time.monotonic()
    last_keepalive = time.monotonic()
    silence_warned = False

    log.info("collector running")
    while not stop_event.is_set():
        now = time.monotonic()

        if not silence_warned and (now - last_data_ts) > STREAM_WATCHDOG_SILENCE_S:
            log.warning("no stream data for >%.0fs; supervisor should be reconnecting",
                        STREAM_WATCHDOG_SILENCE_S)
            silence_warned = True

        if now - last_partial >= PARTIAL_FLUSH_INTERVAL_S:
            n_open = sum(1 for mid in snaps if mid not in closed and snaps[mid])
            for mid, runner_snaps in snaps.items():
                if mid in closed or not runner_snaps:
                    continue
                _write_partial(mid, runner_snaps, trades.get(mid, []), today)
            if n_open:
                log.info("partial flush: %d open markets", n_open)
            last_partial = now

        if now - last_keepalive >= KEEPALIVE_INTERVAL_S:
            try:
                client.keep_alive()
            except Exception as e:
                log.warning("periodic keep_alive failed: %s", e)
            last_keepalive = now

        try:
            books = out_q.get(timeout=5)
        except queue.Empty:
            continue

        last_data_ts = now
        silence_warned = False
        for mb in books:
            mid = mb.market_id
            if mid in closed:
                continue
            snaps[mid].extend(_snap_row(mb))
            trades[mid].extend(_traded_cum(mb))
            md = mb.market_definition
            if md and md.status == "CLOSED":
                _write_final(mid, snaps[mid], trades[mid], _outcomes_row(mb), today)
                closed.add(mid)
                snaps.pop(mid, None)
                trades.pop(mid, None)


if __name__ == "__main__":
    run()
