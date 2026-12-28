"""bench_real_finance.py — Fetch 2y daily prices for 32 real Yahoo Finance tickers & run DISK_SVD benchmark."""
from __future__ import annotations

import csv
import json
import struct
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO_ROOT = HERE.parent.parent
OUT_JSON = REPO_ROOT / "results" / "real_finance_bench.json"

PRIMARY_TICKERS = [
    "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV",
    "XLI", "XLP", "XLU", "XLY", "XLB", "XLRE", "XLC", "VTV",
    "EFA", "EEM", "TLT", "IEF", "SHY", "LQD", "HYG", "GLD",
    "SLV", "USO", "UNG", "VNQ", "UUP", "AAPL", "MSFT", "NVDA",
]
BACKUP_TICKERS = ["JPM", "XOM", "AMZN", "GOOGL", "META", "UNH", "PG", "BRK-B"]


def fetch_yahoo_closes(ticker: str) -> Tuple[List[int], List[float]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=2y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    res = data["chart"]["result"][0]
    ts = res["timestamp"]
    adj = res.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose")
    closes = adj if adj is not None else res["indicators"]["quote"][0]["close"]
    out_ts, out_c = [], []
    for t, c in zip(ts, closes):
        if c is not None and c > 0:
            # Normalize timestamp to UTC calendar day integer to avoid minor intraday drift
            out_ts.append(int(t // 86400))
            out_c.append(float(c))
    return out_ts, out_c


def load_real_returns() -> Tuple[List[str], List[str], np.ndarray]:
    import datetime as dt
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    series: Dict[str, Dict[int, float]] = {}
    used: List[str] = []
    for t in PRIMARY_TICKERS + BACKUP_TICKERS:
        if len(used) == 32:
            break
        try:
            ts, cs = fetch_yahoo_closes(t)
            if len(ts) < 400:
                print(f"[SKIP] {t}: only {len(ts)} points")
                continue
            series[t] = dict(zip(ts, cs))
            used.append(t)
        except Exception as exc:
            print(f"[WARN] {t}: {exc}")
    if len(used) < 32:
        raise RuntimeError(f"Only fetched {len(used)}/32 real tickers.")

    common_days = sorted(set.intersection(*(set(series[t].keys()) for t in used)))
    if len(common_days) < 400:
        raise RuntimeError(f"Only {len(common_days)} common trading days.")
    prices = np.array([[series[t][d] for t in used] for d in common_days], dtype=np.float64)
    rets = np.diff(np.log(prices), axis=0)
    dates = [dt.datetime.fromtimestamp(d * 86400, tz=dt.timezone.utc).strftime("%Y-%m-%d") for d in common_days[1:]]

    csv_path = DATA_DIR / "yahoo_32_returns.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date"] + used)
        for d, row in zip(dates, rets):
            w.writerow([d] + [f"{v:.8f}" for v in row])
    print(f"[Yahoo] fetched {len(used)} real tickers x {rets.shape[0]} trading days ({dates[0]} .. {dates[-1]}) -> {csv_path.name}")
    return used, dates, rets


def build_clustered_portfolios(n_blocks: int, block_sz: int, dim: int, seed: int = 2026) -> np.ndarray:
    """256 realistic institutional sleeve clusters x 128 portfolios = 32,768 long-only simplex weights."""
    rng = np.random.default_rng(seed)
    N = n_blocks * block_sz
    W = np.empty((N, dim), dtype=np.float32)
    for b in range(n_blocks):
        k = int(rng.integers(3, 8))  # sparse 3-7 asset sleeve center
        support = rng.choice(dim, size=k, replace=False)
        center = np.zeros(dim, dtype=np.float64)
        center[support] = rng.dirichlet(np.ones(k) * 1.5)
        for s in range(block_sz):
            w = center.copy()
            # Small intra-sleeve tilt (+/- ~2%) keeping tight realistic blocks
            jitter = rng.normal(0.0, 0.004, size=dim)
            w = np.clip(w + jitter * (w > 0), 1e-6, None)
            w /= w.sum()
            W[b * block_sz + s] = w.astype(np.float32)
    return W


def realized_sharpe(port_rets: np.ndarray) -> float:
    sd = float(np.std(port_rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float((np.mean(port_rets) * 252.0) / (sd * np.sqrt(252.0)))


def main() -> int:
    tickers, dates, rets = load_real_returns()
    T, D = rets.shape
    N_BLK, BS, RANK = 256, 128, 8
    N = N_BLK * BS
    W = build_clustered_portfolios(N_BLK, BS, D)

    # 4 strictly non-overlapping rolling train(90d) -> OOS test(30d) windows ending at latest date
    train_len, test_len = 90, 30
    end_idx = T
    starts = [end_idx - test_len - train_len - (3 - r) * 90 for r in range(4)]
    if starts[0] < 0:
        step = (end_idx - test_len - train_len) // 3
        starts = [r * step for r in range(4)]

    mus_list, ms_list, cdens_list, meta_windows = [], [], [], []
    for r, st in enumerate(starts):
        tr = rets[st : st + train_len]
        te = rets[st + train_len : st + train_len + test_len]
        mu = np.mean(tr, axis=0) * 252.0
        cov = np.cov(tr, rowvar=False) * 252.0
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.clip(evals[order], 0.0, None)
        evecs = evecs[:, order]
        expl_var = float(np.sum(evals[:RANK]) / max(np.sum(evals), 1e-12))
        M = (np.sqrt(evals[:RANK])[:, None] * evecs[:, :RANK].T).astype(np.float32)
        c_den = 1e-4  # tiny floor preventing zero-variance blow-up in Sharpe denominator
        mus_list.append(mu.astype(np.float32))
        ms_list.append(M)
        cdens_list.append(c_den)
        meta_windows.append({
            "regime": r,
            "train_range": [dates[st], dates[st + train_len - 1]],
            "oos_range": [dates[st + train_len], dates[st + train_len + test_len - 1]],
            "rank8_explained_var": round(expl_var, 4),
            "train_rets": tr,
            "oos_rets": te,
            "full_cov": cov,
            "mu": mu,
        })

    # Write binary input & compile/run bench_real_finance.c
    bin_path = DATA_DIR / "finance_inputs.bin"
    c_out = DATA_DIR / "finance_c_out.json"
    with bin_path.open("wb") as f:
        f.write(struct.pack("<5i", N, D, BS, 4, RANK))
        f.write(W.tobytes())
        for mu in mus_list:
            f.write(mu.tobytes())
        for M in ms_list:
            f.write(M.tobytes())
        f.write(struct.pack("<4d", *cdens_list))

    exe_path = DATA_DIR / "bench_real_finance.exe"
    subprocess.run([
        "gcc", "-O3", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
        "-I", str(REPO_ROOT / "include"),
        str(REPO_ROOT / "src" / "xeno_jewels.c"),
        str(HERE / "bench_real_finance.c"),
        "-o", str(exe_path), "-lm",
    ], check=True)
    subprocess.run([str(exe_path), str(bin_path), str(c_out)], check=True)

    c_res = json.loads(c_out.read_text(encoding="utf-8"))
    ew = np.full(D, 1.0 / D, dtype=np.float64)

    regimes_out = []
    for row, mw in zip(c_res["regimes"], meta_windows):
        w_svd = W[row["svd_idx"]].astype(np.float64)
        w_nv = W[row["naive_idx"]].astype(np.float64)
        tr, te = mw["train_rets"], mw["oos_rets"]

        in_svd = realized_sharpe(tr @ w_svd)
        oos_svd = realized_sharpe(te @ w_svd)
        in_nv = realized_sharpe(tr @ w_nv)
        oos_nv = realized_sharpe(te @ w_nv)
        in_ew = realized_sharpe(tr @ ew)
        oos_ew = realized_sharpe(te @ ew)

        out_row = {k: v for k, v in row.items()}
        out_row.update({
            "train_range": mw["train_range"],
            "oos_range": mw["oos_range"],
            "rank8_explained_var": mw["rank8_explained_var"],
            "in_sample_sharpe_svd": round(in_svd, 3),
            "oos_sharpe_svd": round(oos_svd, 3),
            "in_sample_sharpe_naive": round(in_nv, 3),
            "oos_sharpe_naive": round(oos_nv, 3),
            "in_sample_sharpe_eqw": round(in_ew, 3),
            "oos_sharpe_eqw": round(oos_ew, 3),
        })
        regimes_out.append(out_row)
        print(
            f"  [Sharpe R{row['regime']}] {mw['train_range'][0]}..{mw['train_range'][1]} "
            f"(var8={mw['rank8_explained_var']*100:.1f}%) | "
            f"IS: SVD={in_svd:.2f} Naive={in_nv:.2f} EW={in_ew:.2f} | "
            f"OOS: SVD={oos_svd:.2f} Naive={oos_nv:.2f} EW={oos_ew:.2f}"
        )

    payload = {
        "source": "Yahoo Finance v8 chart API (real daily adjusted closes)",
        "tickers": tickers,
        "date_range": [dates[0], dates[-1]],
        "n_trading_days": int(T),
        "n_portfolios": N,
        "dim": D,
        "block_sz": BS,
        "n_blocks": c_res["n_blocks"],
        "rank": RANK,
        "build_ms": c_res["build_ms"],
        "rebuilds": 0,
        "all_exact": all(r["svd_exact"] and r["sep_exact"] and r["comb_exact"] for r in regimes_out),
        "avg_svd_vs_bf": round(float(np.mean([r["svd_vs_bf"] for r in regimes_out])), 2),
        "avg_svd_vs_sep": round(float(np.mean([r["svd_vs_sep"] for r in regimes_out])), 2),
        "avg_oos_sharpe_svd": round(float(np.mean([r["oos_sharpe_svd"] for r in regimes_out])), 3),
        "avg_oos_sharpe_naive": round(float(np.mean([r["oos_sharpe_naive"] for r in regimes_out])), 3),
        "avg_oos_sharpe_eqw": round(float(np.mean([r["oos_sharpe_eqw"] for r in regimes_out])), 3),
        "regimes": regimes_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[JSON] wrote {OUT_JSON}")
    return 0 if payload["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
