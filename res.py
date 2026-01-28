from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yfinance as yf


def parse_dt_utc(s: str) -> pd.Timestamp:
    if not s:
        return pd.NaT
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        ts = pd.Timestamp(s)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts
    except Exception:
        return pd.NaT


def load_json_or_jsonl(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").lstrip()
    if not text:
        return []
    if text[0] == "[":
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def choose_interval(span_days: int) -> str:
    # Try to be as granular as Yahoo limits allow
    if span_days <= 7:
        return "1m"
    if span_days <= 60:
        return "5m"
    if span_days <= 730:
        return "1h"
    return "1d"


def download_prices(ticker: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp, interval: str) -> pd.DataFrame:
    start = (start_utc - pd.Timedelta(days=3)).date().isoformat()
    end = (end_utc + pd.Timedelta(days=3)).date().isoformat()

    # prepost=True tries to include pre-market/after-hours when available
    try:
        df = yf.download(
            tickers=ticker,
            start=start,
            end=end,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=True,
            prepost=True,
        )
    except TypeError:
        # Older yfinance versions might not support prepost in download()
        df = yf.download(
            tickers=ticker,
            start=start,
            end=end,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=True,
        )

    if df is None or df.empty:
        return pd.DataFrame()

    # Convert index to UTC
    idx = df.index
    if getattr(idx, "tz", None) is None:
        df.index = pd.to_datetime(df.index).tz_localize("UTC")
    else:
        df.index = idx.tz_convert("UTC")

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def build_price_table(px: pd.DataFrame, ticker: str, price_field: str, tz_out: str) -> pd.DataFrame:
    """
    Output columns:
      price_time_us, aapl_price
    Robust to yfinance MultiIndex columns.
    """
    if px.empty:
        return pd.DataFrame(columns=["price_time_us", "aapl_price"])

    if isinstance(px.columns, pd.MultiIndex):
        if (price_field, ticker) in px.columns:
            s = px[(price_field, ticker)]
        else:
            # first column under that field
            s = px[price_field].iloc[:, 0]
        df_px = s.to_frame(name="aapl_price").reset_index()
    else:
        if price_field not in px.columns:
            raise KeyError(f"price-field '{price_field}' not in columns: {list(px.columns)}")
        df_px = px[[price_field]].rename(columns={price_field: "aapl_price"}).reset_index()

    # first column is the datetime index name (Date/Datetime/etc)
    time_col = df_px.columns[0]
    df_px = df_px.rename(columns={time_col: "price_time_utc"}).sort_values("price_time_utc")

    # Ensure tz-aware UTC then convert to US tz
    ts = pd.to_datetime(df_px["price_time_utc"])
    if getattr(ts.dt, "tz", None) is None:
        df_px["price_time_utc"] = ts.dt.tz_localize("UTC")
    else:
        df_px["price_time_utc"] = ts.dt.tz_convert("UTC")

    df_px["price_time_us"] = df_px["price_time_utc"].dt.tz_convert(tz_out)

    df_px = df_px.dropna(subset=["aapl_price"])
    return df_px[["price_time_us", "aapl_price"]].sort_values("price_time_us")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)

    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--tz", default="America/New_York")

    ap.add_argument("--price-field", choices=["Open", "High", "Low", "Close", "Adj Close"], default="Close")
    ap.add_argument("--interval", default="auto")
    ap.add_argument("--tolerance-hours", type=int, default=168,  # 7 days to survive weekends/holidays
                    help="Max gap allowed for matching (default 168h).")
    ap.add_argument("--limit", type=int, default=0)

    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_json_or_jsonl(in_path)
    if not rows:
        raise SystemExit(f"❌ No records loaded from: {in_path}")

    # Build news table (US time)
    data = []
    for i, r in enumerate(rows, start=1):
        if args.limit and i > args.limit:
            break

        dt_utc = parse_dt_utc(r.get("dateTime") or r.get("dateTimePub") or "")
        if pd.isna(dt_utc):
            continue

        probs = r.get("finbert_probs") or {}
        pos = float(probs.get("positive", 0.0))
        neg = float(probs.get("negative", 0.0))
        finbert_score = pos - neg

        dt_us = dt_utc.tz_convert(args.tz)
        data.append({"news_time_us": dt_us, "finbert_score": finbert_score})

    df_news = pd.DataFrame(data).dropna(subset=["news_time_us"]).sort_values("news_time_us")
    if df_news.empty:
        raise SystemExit("❌ No valid news_time_us parsed.")

    # Pick interval + download prices
    start_utc = df_news["news_time_us"].min().tz_convert("UTC")
    end_utc = df_news["news_time_us"].max().tz_convert("UTC")
    span_days = int((end_utc - start_utc) / pd.Timedelta(days=1)) + 1
    interval = choose_interval(span_days) if args.interval == "auto" else args.interval

    print(f"Loaded {len(df_news)} news rows.")
    print(f"News range (US): {df_news['news_time_us'].min()} -> {df_news['news_time_us'].max()}")
    print(f"Downloading {args.ticker} prices interval={interval} (pre/post if available) ...")

    px = download_prices(args.ticker, start_utc, end_utc, interval)
    if px.empty:
        raise SystemExit("❌ Price download empty. Try --interval 1h or 1d.")

    df_px = build_price_table(px, args.ticker, args.price_field, args.tz)

    tol = pd.Timedelta(hours=args.tolerance_hours)

    # Price at time (use last known bar at/before time)
    m_at = pd.merge_asof(
        df_news,
        df_px,
        left_on="news_time_us",
        right_on="price_time_us",
        direction="backward",
        tolerance=tol,
    ).rename(columns={"aapl_price": "aapl_price"})

    # Price 5 minutes later (last known bar at/before time+5m)
    df_news_plus = df_news.copy()
    df_news_plus["news_time_us_plus_5m"] = df_news_plus["news_time_us"] + pd.Timedelta(minutes=1)

    m_5m = pd.merge_asof(
        df_news_plus.sort_values("news_time_us_plus_5m"),
        df_px,
        left_on="news_time_us_plus_5m",
        right_on="price_time_us",
        direction="backward",
        tolerance=tol,
    ).rename(columns={"aapl_price": "aapl_price_5m_later"})

    # Align back to original order by news_time_us
    m_5m = m_5m.sort_values("news_time_us").reset_index(drop=True)
    m_at = m_at.sort_values("news_time_us").reset_index(drop=True)

    out_df = pd.DataFrame({
        "news_time_us": m_at["news_time_us"],
        "finbert_score": m_at["finbert_score"],
        "aapl_price": m_at["aapl_price"],
        "aapl_price_5m_later": m_5m["aapl_price_5m_later"],
    }).dropna(subset=["aapl_price", "aapl_price_5m_later"])

    out_df.to_csv(out_path, index=False)
    print(f"✅ Wrote {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
