# b_formula

BSP-formula trading stack for UK greyhounds on Betfair Exchange.

## Pieces

| file | role |
| --- | --- |
| `formula.py` | Pure math: book-only BSP, drift prediction, self-impact fixed-point sizing, locked-trade decision. No I/O. |
| `config.py`  | All tunables. Credentials from env vars only. |
| `collector.py` | Live stream → per-market parquet under `data/snap/`, `data/trd/`, `data/out/` (snapshots + per-epoch trade deltas + actual BSP / winner). |
| `train.ipynb` | Loads the collected parquet only, fits Ridge drift model over Far Price, evaluates MAE by BSP bucket + simulates post-cost EV. Saves `models/drift_h{H_SEC}.joblib`. |
| `execute.py` | Live trader: subscribes, fires at `T-PREDICT_HORIZON_SEC`, sizes with self-impact + wallet caps, places book leg (LIMIT IOC) + SP leg (LIMIT_ON_CLOSE). Paper-trading by default. |

## Setup

```bash
pip install -r b_formula/requirements.txt

export BETFAIR_USERNAME=...
export BETFAIR_PASSWORD=...
export BETFAIR_APP_KEY=...
export BETFAIR_CERT_PATH=/path/to/certs/    # dir containing client-2048.crt + .key

# optional overrides (defaults in config.py)
export BSP_HORIZON_SEC=5      # backtest 30 / 15 / 5 / 1 by changing this
export BSP_WALLET_GBP=100
export BSP_MAX_RISK_PER_MARKET=30
export BSP_PAPER=true         # leave true until you trust everything
```

## Workflow

1. **Collect** — run `python -m b_formula.collector` during race nights. On market close it writes three parquets per market:
   * `data/snap/{date}/{market}.parquet` — book + Near/Far + LTP at every epoch.
   * `data/trd/{date}/{market}.parquet`  — per-epoch trade deltas.
   * `data/out/{date}/{market}.parquet`  — actual BSP + winner/loser per runner.
2. **Train** — open `train.ipynb`, set `H_SEC` (or rely on `PREDICT_HORIZON_SEC`), run top to bottom. Loads only this repo's parquet. Outputs `models/drift_h{H_SEC}.joblib`.
3. **Backtest different horizons** — set `H_SEC=30` (or any value) and re-run the notebook. No collector re-run needed; the existing parquet contains snapshots at every cadence.
4. **Execute** — `python -m b_formula.execute` with `BSP_PAPER=true` first. Inspect `logs/actions_{date}.jsonl`. Switch to live only after the paper log looks sane.

## How the prediction → action loop works

For a market about to jump:

1. At `T - PREDICT_HORIZON_SEC`, snapshot the book + Near + Far for each active runner.
2. `formula.predict_bsp` = Far + Ridge drift on `[sp_shift, book_shift, spread_ticks, ttj_sec, book_only, log_inv_book_only]`.
3. Classify case:
   * `p_hat > best_lay`  →  Case 1: lay book, back SP.
   * `p_hat < best_back` →  Case 2: back book, lay SP.
   * inside spread       →  skip (no locked-profit trade exists).
4. Walk book to fill target stake, run fixed-point self-impact: own SP leg shifts equilibrium by `band / local_density`, iterate hedge ↔ p_hat to convergence.
5. `max_stake_under_wallet` finds the largest size that still clears the post-cost edge buffer **and** fits in `wallet_available` (and `MAX_RISK_PER_MARKET`).
6. Send book leg as `LIMIT FOK` (no partial unhedged tail) + SP leg as `LIMIT_ON_CLOSE` with a one-tick price guard on the predicted side.

## Wallet safety

* Hard caps: `MAX_RISK_PER_MARKET`, `MAX_CONCURRENT_MARKETS`, `KILL_SWITCH_DRAWDOWN`.
* `Wallet.can_take` enforces all three before any order is sent.
* Kill switch trips on realised P&L `<= -KILL_SWITCH_DRAWDOWN`.
* All decisions (skip or execute) are appended to `logs/actions_{date}.jsonl` for audit + replay.

## Tuning summary

| knob | meaning |
| --- | --- |
| `PREDICT_HORIZON_SEC`     | seconds before off to fire predictions |
| `COST_BUFFER_PP`          | min post-cost locked-profit % per matched £ to execute |
| `SELF_IMPACT_BAND_FRAC`   | half-width of local-density band as fraction of `p_hat` |
| `MIN_MARKET_VOL_GBP`      | min market matched total to consider trading |
| `MAX_MARKET_SPREAD_TICKS` | max spread to consider trading |
| `WALLET_GBP`              | total bankroll the wallet manager respects |
| `MAX_RISK_PER_MARKET`     | per-market ringfenced cap |
| `MAX_CONCURRENT_MARKETS`  | concurrency cap |
| `KILL_SWITCH_DRAWDOWN`    | session-level drawdown cutoff |

