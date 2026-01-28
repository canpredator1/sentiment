from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf


def parse_us_time(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def choose_intraday_interval(span_days: int) -> str:
    if span_days <= 7:
        return "1m"
    if span_days <= 60:
        return "5m"
    return "1h"


def _download(ticker: str, start: str, end: str, interval: str, prepost: bool) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=True,
        prepost=prepost,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    return df


def download_intraday_utc(ticker: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp, interval: str, prepost: bool) -> pd.DataFrame:
    start = (start_utc - pd.Timedelta(days=3)).date().isoformat()
    end = (end_utc + pd.Timedelta(days=3)).date().isoformat()

    df = _download(ticker, start, end, interval, prepost=prepost)
    if df.empty:
        return df

    idx = df.index
    if getattr(idx, "tz", None) is None:
        df.index = pd.to_datetime(idx).tz_localize("UTC")
    else:
        df.index = idx.tz_convert("UTC")

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def download_daily(ticker: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
    start = (start_utc - pd.Timedelta(days=10)).date().isoformat()
    end = (end_utc + pd.Timedelta(days=25)).date().isoformat()

    df = _download(ticker, start, end, "1d", prepost=False)
    if df.empty:
        return df

    df.index = pd.to_datetime(df.index).tz_localize("UTC")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def build_price_series(px: pd.DataFrame, ticker: str, field: str) -> pd.Series:
    if px.empty:
        return pd.Series(dtype="float64")

    if isinstance(px.columns, pd.MultiIndex):
        if (field, ticker) in px.columns:
            s = px[(field, ticker)]
        else:
            s = px[field].iloc[:, 0]
    else:
        s = px[field]
    return pd.to_numeric(s, errors="coerce")


def to_ns_utc(ts: pd.Series) -> pd.Series:
    ts_utc = ts.dt.tz_convert("UTC")
    ts_naive = ts_utc.dt.tz_localize(None)
    return ts_naive.astype("datetime64[ns]").astype("int64")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--price-field", default="Close", choices=["Open", "High", "Low", "Close", "Adj Close"])
    ap.add_argument("--interval", default="auto", help="auto / 1m / 5m / 1h")
    ap.add_argument("--horizons", default="5,15,60,240,1440")
    ap.add_argument("--asof", choices=["forward", "backward", "nearest"], default="forward",
                    help="How to map news_time -> starting price. forward = next traded price (recommended).")
    ap.add_argument("--tolerance-hours", type=float, default=36.0,
                    help="Max gap allowed for mapping news->price and horizons. Larger keeps more rows.")
    ap.add_argument("--prepost", action="store_true", help="Include pre/post-market bars for intraday data.")
    ap.add_argument("--daily_cutoff_min", type=int, default=390,
                    help="Horizons >= this use DAILY close of future trading day (default 390m).")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    if "news_time_us" not in df.columns or "finbert_score" not in df.columns:
        raise SystemExit("❌ CSV must include: news_time_us, finbert_score")

    df["news_time_us"] = parse_us_time(df["news_time_us"])
    df["finbert_score"] = pd.to_numeric(df["finbert_score"], errors="coerce")
    df = df.dropna(subset=["news_time_us", "finbert_score"]).sort_values("news_time_us").reset_index(drop=True)

    # remove any old price/ret cols
    for c in list(df.columns):
        if c.startswith("aapl_price") or c.startswith("ret_"):
            df = df.drop(columns=[c])

    df["time_utc"] = df["news_time_us"].dt.tz_convert("UTC")

    start_utc = df["time_utc"].min()
    end_utc = df["time_utc"].max()
    span_days = int((end_utc - start_utc) / pd.Timedelta(days=1)) + 1
    interval = choose_intraday_interval(span_days) if args.interval == "auto" else args.interval

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    intraday_h = [h for h in horizons if h < args.daily_cutoff_min]
    daily_h = [h for h in horizons if h >= args.daily_cutoff_min]

    print(f"News range UTC: {start_utc} -> {end_utc} | span_days={span_days} | intraday_interval={interval} | prepost={args.prepost}")
    print(f"Horizons intraday: {intraday_h} | daily-mode: {daily_h} (>= {args.daily_cutoff_min}m)")
    print(f"Mapping news->price: direction={args.asof} | tolerance={args.tolerance_hours}h")

    # --- Intraday bars ---
    px_i = download_intraday_utc(args.ticker, start_utc, end_utc, interval, prepost=args.prepost)
    if px_i.empty:
        raise SystemExit("❌ yfinance intraday returned empty data (try --interval 1h)")

    s_i = build_price_series(px_i, args.ticker, args.price_field)
    df_px_i = pd.DataFrame({"price_time_utc": px_i.index, "px": s_i.values}).dropna().sort_values("price_time_utc")
    df_px_i = df_px_i[~df_px_i["price_time_utc"].duplicated(keep="first")].reset_index(drop=True)

    df = df.sort_values("time_utc").reset_index(drop=True)
    df["time_ns"] = to_ns_utc(df["time_utc"])
    df_px_i["price_time_ns"] = to_ns_utc(df_px_i["price_time_utc"])

    tol_ns = int(args.tolerance_hours * 3600 * 1e9)

    # starting price at news time
    merged_now = pd.merge_asof(
        df,
        df_px_i[["price_time_ns", "px"]],
        left_on="time_ns",
        right_on="price_time_ns",
        direction=args.asof,
        tolerance=tol_ns,
    ).rename(columns={"px": "aapl_price"})

    out = merged_now.dropna(subset=["aapl_price"]).reset_index(drop=True)

    # intraday horizons
    for h in intraday_h:
        future_ns = out["time_ns"] + int(h * 60 * 1e9)
        tmp = pd.DataFrame({"future_ns": future_ns}).sort_values("future_ns").reset_index(drop=True)

        merged_f = pd.merge_asof(
            tmp,
            df_px_i[["price_time_ns", "px"]],
            left_on="future_ns",
            right_on="price_time_ns",
            direction="forward",
            tolerance=tol_ns,
        ).rename(columns={"px": f"aapl_price_{h}m_later"})

        out[f"aapl_price_{h}m_later"] = pd.to_numeric(merged_f[f"aapl_price_{h}m_later"], errors="coerce").to_numpy()
        out[f"ret_{h}m"] = (out[f"aapl_price_{h}m_later"] / out["aapl_price"]) - 1.0

    # daily horizons (next trading day close)
    if daily_h:
        px_d = download_daily(args.ticker, start_utc, end_utc)
        if px_d.empty:
            raise SystemExit("❌ yfinance daily returned empty data")

        s_d = build_price_series(px_d, args.ticker, args.price_field)
        df_d = pd.DataFrame({"day_utc": px_d.index.normalize(), "px_day": s_d.values}).dropna().sort_values("day_utc").reset_index(drop=True)
        day_arr = df_d["day_utc"].to_numpy(dtype="datetime64[ns]")
        px_arr = df_d["px_day"].to_numpy(dtype=np.float64)

        news_day = out["time_utc"].dt.normalize().to_numpy(dtype="datetime64[ns]")

        for h in daily_h:
            days_ahead = int(np.ceil(h / 1440.0))
            target_day = news_day + np.timedelta64(days_ahead, "D")
            idx = np.searchsorted(day_arr, target_day, side="left")

            px_future = np.full(len(idx), np.nan, dtype=np.float64)
            ok = idx < len(px_arr)
            px_future[ok] = px_arr[idx[ok]]

            out[f"aapl_price_{h}m_later"] = px_future
            out[f"ret_{h}m"] = (out[f"aapl_price_{h}m_later"] / out["aapl_price"]) - 1.0

    keep_cols = ["news_time_us", "finbert_score", "aapl_price"] + \
                sum([[f"aapl_price_{h}m_later", f"ret_{h}m"] for h in horizons], [])

    out = out[keep_cols]
    out.to_csv(out_path, index=False)

    print(f"✅ Wrote {len(out)} rows -> {out_path}")
    print("Columns:", list(out.columns))


if __name__ == "__main__":
    main()
