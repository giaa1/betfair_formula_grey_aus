"""All tunables and credentials.

Secrets come from environment variables; never hardcoded.
Required for collector/execute:
    BETFAIR_USERNAME, BETFAIR_PASSWORD, BETFAIR_APP_KEY
Optional:
    BETFAIR_CERT_PATH (cert/non-interactive login)
"""

from __future__ import annotations

import calendar
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(os.environ.get("BSP_ROOT", str(Path(__file__).resolve().parent)))
load_dotenv(ROOT_DIR / ".env")

# ----- Credentials -----
BETFAIR_USERNAME = os.environ.get("BETFAIR_USERNAME", "")
BETFAIR_PASSWORD = os.environ.get("BETFAIR_PASSWORD", "")
BETFAIR_APP_KEY = os.environ.get("BETFAIR_APP_KEY", "")
BETFAIR_CERT_PATH = os.environ.get("BETFAIR_CERT_PATH") or None


def bf_market_time_ms(market_time: datetime) -> int:
    """Epoch ms for Betfair marketTime / market_start_time.

    betfairlightweight parses ISO timestamps as naive UTC. ``datetime.timestamp()``
    on naive datetimes uses the host local zone, which breaks ttj on AU/EU laptops.
    """
    if market_time.tzinfo is not None:
        return int(market_time.timestamp() * 1000)
    return int(calendar.timegm(market_time.timetuple()) * 1000)


def require_credentials() -> None:
    miss = [k for k, v in {
        "BETFAIR_USERNAME": BETFAIR_USERNAME,
        "BETFAIR_PASSWORD": BETFAIR_PASSWORD,
        "BETFAIR_APP_KEY": BETFAIR_APP_KEY,
    }.items() if not v]
    if miss:
        raise RuntimeError(f"Required credentials are not set: {', '.join(miss)}")


# ----- Universe -----
EVENT_TYPE_GREYHOUNDS = "4339"
COUNTRY_CODES = ["AU"]
MARKET_TYPES = ["WIN"]
LADDER_DEPTH = 10

# ----- Paths -----
DATA_DIR = Path(os.environ.get("BSP_DATA_DIR", str(ROOT_DIR / "data")))
MODELS_DIR = Path(os.environ.get("BSP_MODELS_DIR", str(ROOT_DIR / "models")))
LOGS_DIR = Path(os.environ.get("BSP_LOGS_DIR", str(ROOT_DIR / "logs")))
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Prediction horizon -----
# Change to backtest 30s/15s/5s/1s without touching model code.
PREDICT_HORIZON_SEC = int(os.environ.get("BSP_HORIZON_SEC", "5"))

FLOW_LOOKBACK_SEC = int(os.environ.get("BSP_FLOW_LOOKBACK_SEC", "60"))

# ----- Trade gating -----
MIN_MARKET_VOL = float(os.environ.get("BSP_MIN_MARKET_VOL", 1_000))
MAX_MARKET_SPREAD_TICKS = 4
COST_BUFFER_PP = 0.5
SELF_IMPACT_BAND_FRAC = 0.005

# ----- Wallet -----
WALLET = float(os.environ.get("BSP_WALLET", os.environ.get("BSP_WALLET_AUD", 100)))
MAX_RISK_PER_MARKET = float(os.environ.get("BSP_MAX_RISK_PER_MARKET", 30))
MAX_CONCURRENT_MARKETS = int(os.environ.get("BSP_MAX_CONCURRENT", 3))
KILL_SWITCH_DRAWDOWN = float(os.environ.get("BSP_KILL_DRAWDOWN", 20))

# ----- Costs -----
COMMISSION = 0.04

# ----- Safety -----
PAPER_TRADING = os.environ.get("BSP_PAPER", "true").lower() in ("1", "true", "yes")
STRATEGY_REF = "bsp_formula_v1"

# ----- Stream resilience -----
# Socket idle timeout on the SSL recv; bflw default is 64s.
STREAM_TIMEOUT_S = float(os.environ.get("BSP_STREAM_TIMEOUT_S", 64))
# Warn (in the consumer loop) if no books arrive for this long; the supervisor
# usually reconnects within STREAM_TIMEOUT_S, this just makes silence visible.
STREAM_WATCHDOG_SILENCE_S = float(os.environ.get("BSP_STREAM_WATCHDOG_S", 90))
# Periodic flush of open-market in-memory snaps/trades so crashes lose <= this.
PARTIAL_FLUSH_INTERVAL_S = float(os.environ.get("BSP_PARTIAL_FLUSH_S", 300))
# Periodic Betfair session keep-alive.
KEEPALIVE_INTERVAL_S = float(os.environ.get("BSP_KEEPALIVE_S", 1800))
