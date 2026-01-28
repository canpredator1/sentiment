from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline


def build_pipeline(model_name: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    pipe = pipeline(
        task="text-classification",
        model=model,
        tokenizer=tokenizer,
        device=0 if device == "cuda" else -1,
        # We'll request all scores per chunk below
    )
    return pipe, tokenizer, device


def chunk_by_tokens(tokenizer, text: str, max_tokens: int) -> List[Tuple[str, int]]:
    """
    Split text into chunks based on tokenizer tokens to avoid BERT truncation.
    Returns list of (chunk_text, token_count).
    """
    if not text.strip():
        return []

    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []

    chunks = []
    for i in range(0, len(ids), max_tokens):
        chunk_ids = ids[i : i + max_tokens]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        chunks.append((chunk_text, len(chunk_ids)))
    return chunks


def normalize_label(lbl: str) -> str:
    # Handles variations like "positive", "Positive", "LABEL_0", etc.
    l = (lbl or "").strip().lower()
    if "pos" in l:
        return "positive"
    if "neg" in l:
        return "negative"
    if "neu" in l:
        return "neutral"
    return l or "unknown"


def get_all_scores(pipe, texts: List[str]) -> List[Dict[str, float]]:
    """
    Returns list of dicts: {"positive": p, "negative": p, "neutral": p} for each text.
    Works across transformers versions by trying top_k=None first, else return_all_scores=True.
    """
    # Newer HF: top_k=None returns all labels
    try:
        outputs = pipe(texts, top_k=None, truncation=True, max_length=512)
    except TypeError:
        # Older HF: return_all_scores=True
        outputs = pipe(texts, return_all_scores=True, truncation=True, max_length=512)

    # outputs is either:
    # - List[List[{"label":..., "score":...}, ...]]  (for top_k=None or return_all_scores)
    # - or occasionally List[{"label":..., "score":...}] if not all scores (we avoid this)
    all_scores = []
    for out in outputs:
        # Ensure list-of-dicts
        if isinstance(out, dict):
            out = [out]
        d = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        for item in out:
            d[normalize_label(item.get("label", ""))] = float(item.get("score", 0.0))
        # Some models might not include all keys; keep missing as 0
        all_scores.append(d)
    return all_scores


def aggregate_chunk_scores(chunk_scores: List[Dict[str, float]], weights: List[int]) -> Dict[str, float]:
    """
    Weighted average by token count to avoid short chunks dominating.
    """
    if not chunk_scores:
        return {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    w = np.array(weights, dtype=np.float64)
    w = w / w.sum()

    pos = sum(cs.get("positive", 0.0) * wi for cs, wi in zip(chunk_scores, w))
    neg = sum(cs.get("negative", 0.0) * wi for cs, wi in zip(chunk_scores, w))
    neu = sum(cs.get("neutral", 0.0) * wi for cs, wi in zip(chunk_scores, w))

    # Normalize just in case rounding or missing labels cause slight drift
    total = pos + neg + neu
    if total > 0:
        pos, neg, neu = pos / total, neg / total, neu / total

    return {"positive": float(pos), "negative": float(neg), "neutral": float(neu)}


def score_article(pipe, tokenizer, title: str, body: str, title_only: bool, max_tokens_per_chunk: int, batch_size: int):
    text = (title or "").strip() if title_only else (f"{(title or '').strip()}\n{(body or '').strip()}").strip()
    if not text:
        return "neutral", {"positive": 0.0, "negative": 0.0, "neutral": 0.0}, 0

    chunks = chunk_by_tokens(tokenizer, text, max_tokens=max_tokens_per_chunk)
    if not chunks:
        return "neutral", {"positive": 0.0, "negative": 0.0, "neutral": 0.0}, 0

    chunk_texts = [c[0] for c in chunks]
    weights = [c[1] for c in chunks]

    chunk_scores = []
    for i in range(0, len(chunk_texts), batch_size):
        batch = chunk_texts[i : i + batch_size]
        chunk_scores.extend(get_all_scores(pipe, batch))

    probs = aggregate_chunk_scores(chunk_scores, weights)
    label = max(probs, key=probs.get)
    return label, probs, len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Input JSONL (EventRegistry output)")
    ap.add_argument("--out", dest="out_path", required=True, help="Output JSONL with FinBERT fields added")

    ap.add_argument("--model", default="ProsusAI/finbert",
                    help="FinBERT model name (e.g., ProsusAI/finbert or yiyanghkust/finbert-tone)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--title-only", action="store_true", help="Use only title for sentiment (faster)")
    ap.add_argument("--max-tokens-per-chunk", type=int, default=450,
                    help="Token chunk size (<512). 450 is safe for BERT.")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size for chunk scoring")
    ap.add_argument("--limit", type=int, default=0, help="If >0, only process first N lines")

    args = ap.parse_args()

    pipe, tokenizer, actual_device = build_pipeline(args.model, args.device)
    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    written = 0

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            if args.limit and total > args.limit:
                break

            line = line.strip()
            if not line:
                continue

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = rec.get("title", "") or ""
            body = rec.get("body", "") or ""

            label, probs, n_chunks = score_article(
                pipe=pipe,
                tokenizer=tokenizer,
                title=title,
                body=body,
                title_only=args.title_only,
                max_tokens_per_chunk=args.max_tokens_per_chunk,
                batch_size=args.batch_size,
            )

            rec["finbert_model"] = args.model
            rec["finbert_label"] = label
            rec["finbert_probs"] = probs
            rec["finbert_chunks"] = n_chunks
            rec["finbert_device"] = actual_device

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

            if written == 1:
                print("[DEBUG] First scored record preview:")
                print(json.dumps(rec, indent=2)[:1200] + "\n")

    print(f"Done. Read lines: {total}, wrote: {written}")
    print(f"Output -> {out_path}")


if __name__ == "__main__":
    main()
