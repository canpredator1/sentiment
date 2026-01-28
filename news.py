from __future__ import annotations

from datetime import datetime, timedelta, timezone, date
from pathlib import Path
import argparse
import json
import hashlib

from eventregistry import EventRegistry, QueryArticlesIter, QueryItems

# ============== DEFAULTS (edit as you like) ==============
API_KEY = "302693b3-1f44-432a-95b7-1306821909ee"  # <-- put your key here (or pass --api-key)

OUT_DIR = Path("data/raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_OUT = OUT_DIR / "aapl_eventregistry_all_range.jsonl"

LANG = "eng"

# Event Registry location URI for United States (used only if --us-only is set)
US_LOCATION_URI = "http://en.wikipedia.org/wiki/United_States"

DEFAULT_KEYWORDS = ["Apple Inc", "AAPL", "Apple stock", "Apple shares"]
# =========================================================


def ymd(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def compute_window(days_back: int | None, start: str | None, end: str | None) -> tuple[str, str]:
    """
    Returns (dateStart, dateEnd) as YYYY-MM-DD strings (UTC day boundaries).
    - If start/end provided: use them.
    - Else if days_back provided: last N days INCLUDING today (UTC).
    """
    if start and end:
        return start, end

    if days_back is None:
        days_back = 10

    if days_back < 1:
        raise ValueError("--days-back must be >= 1")

    end_d = datetime.now(timezone.utc).date()
    start_d = end_d - timedelta(days=days_back - 1)  # inclusive window
    return ymd(start_d), ymd(end_d)


def fp_article(title: str, body: str) -> str:
    return hashlib.sha256((title.strip() + "\n" + body.strip()).encode("utf-8", errors="ignore")).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--api-key", default=API_KEY)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--days-back", type=int, default=10, help="Last N days incl. today (UTC). Ignored if --start/--end provided.")
    p.add_argument("--start", default=None, help="YYYY-MM-DD (UTC)")
    p.add_argument("--end", default=None, help="YYYY-MM-DD (UTC)")
    p.add_argument("--lang", default=LANG)
    p.add_argument("--us-only", action="store_true", help="Only sources located in the US")
    p.add_argument("--keywords", nargs="*", default=DEFAULT_KEYWORDS)

    args = p.parse_args()

    if not args.api_key:
        raise SystemExit("❌ Missing API key. Set API_KEY in the script or pass --api-key.")

    date_start_str, date_end_str = compute_window(args.days_back, args.start, args.end)

    # NOTE: If you query beyond last 30 days, NewsAPI.ai treats it as archive and token cost rises. :contentReference[oaicite:2]{index=2}
    er = EventRegistry(apiKey=args.api_key)

    print(f"Querying from {date_start_str} to {date_end_str} (UTC)")
    if args.us_only:
        print("Filter: sourceLocationUri = United States")
    print("Sorting: newest -> oldest\n")

    q_kwargs = dict(
        keywords=QueryItems.OR(args.keywords),
        dateStart=date_start_str,
        dateEnd=date_end_str,
        lang=args.lang,
        dataType=["news"],
        isDuplicateFilter="skipDuplicates",
        hasDuplicateFilter="skipDuplicates",
    )
    if args.us_only:
        q_kwargs["sourceLocationUri"] = US_LOCATION_URI

    q_iter = QueryArticlesIter(**q_kwargs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    raw = 0
    kept = 0

    # IMPORTANT: no maxItems -> downloads ALL matching results (in batches of 100 per call). :contentReference[oaicite:3]{index=3}
    with out_path.open("w", encoding="utf-8") as f:
        for art in q_iter.execQuery(er, sortBy="date"):  # newest -> oldest
            raw += 1

            title = art.get("title") or ""
            body = art.get("body") or ""
            url = art.get("url") or ""
            source = (art.get("source") or {}).get("title")
            dt_str = art.get("dateTime") or art.get("dateTimePub")

            # client-side dedup (extra safe)
            fp = fp_article(title, body)
            if fp in seen:
                continue
            seen.add(fp)

            # loose relevance gate (optional; keep if you want to avoid stray matches)
            text_upper = (title + " " + body).upper()
            if "AAPL" not in text_upper and "APPLE" not in text_upper:
                continue

            rec = {
                "title": title,
                "body": body,
                "url": url,
                "source": source,
                "dateTime": dt_str,
                "lang": art.get("lang"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

            if kept == 1:
                print("[DEBUG] First kept article:")
                print(json.dumps(rec, indent=2)[:800] + "...\n")

    print(f"Raw returned from iterator (before client dedup/filter): {raw}")
    print(f"Unique kept & written: {kept}")
    print(f"Output -> {out_path}")
    print("\nToken note: paging is done automatically in 100-article batches; each page is a search action/token. :contentReference[oaicite:4]{index=4}")


if __name__ == "__main__":
    main()
