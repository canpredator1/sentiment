from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class Sample:
    x_items: np.ndarray
    x_ctx: np.ndarray
    y: np.ndarray          # (H,) 0/1
    r: np.ndarray          # (H,) returns
    t_us: pd.Timestamp


def parse_time_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def build_samples(
    df: pd.DataFrame,
    horizons: List[int],
    max_lookback_min: int,
    max_items: int,
    ablate_sentiment: str,
    seed: int,
) -> List[Sample]:
    df = df.copy()

    need = {"news_time_us", "finbert_score", "aapl_price"}
    if not need.issubset(df.columns):
        raise SystemExit(f"❌ CSV must contain {sorted(need)}. Found: {list(df.columns)}")

    for h in horizons:
        if f"ret_{h}m" not in df.columns:
            raise SystemExit(f"❌ Missing ret_{h}m in CSV. Rebuild with make_multihorizon_csv.py")

    df["news_time_us"] = parse_time_series(df["news_time_us"])
    df["finbert_score"] = pd.to_numeric(df["finbert_score"], errors="coerce")
    df["aapl_price"] = pd.to_numeric(df["aapl_price"], errors="coerce")
    df = df.dropna(subset=["news_time_us", "finbert_score", "aapl_price"]).sort_values("news_time_us").reset_index(drop=True)

    df["t_utc"] = df["news_time_us"].dt.tz_convert("UTC")
    times_ns = df["t_utc"].astype("int64").to_numpy()
    times_us = df["news_time_us"].to_list()

    score = df["finbert_score"].to_numpy(dtype=np.float32)

    if ablate_sentiment == "zero":
        score = np.zeros_like(score)
    elif ablate_sentiment == "shuffle":
        rng = np.random.default_rng(seed)
        score = score[rng.permutation(len(score))]

    R = np.stack(
        [pd.to_numeric(df[f"ret_{h}m"], errors="coerce").to_numpy(dtype=np.float32) for h in horizons],
        axis=1
    )
    good_row = np.isfinite(R).all(axis=1)
    df = df.loc[good_row].reset_index(drop=True)
    score = score[good_row]
    times_ns = times_ns[good_row]
    times_us = [t for t, ok in zip(times_us, good_row) if ok]
    R = R[good_row]

    Y = (R > 0).astype(np.float32)

    up_rates = Y.mean(axis=0)
    for h, ur in zip(horizons, up_rates):
        print(f"[INFO] Horizon {h}m up_rate={ur:.4f} | baseline_acc={max(ur, 1-ur):.4f}")

    lookback_ns = None if max_lookback_min <= 0 else int(max_lookback_min * 60 * 1e9)

    samples: List[Sample] = []
    j_ptr = 0

    for i in range(len(df)):
        if lookback_ns is not None:
            cutoff = times_ns[i] - lookback_ns
            while j_ptr < i and times_ns[j_ptr] < cutoff:
                j_ptr += 1
            j = j_ptr
        else:
            j = 0

        j = max(j, i - max_items + 1)
        if j > i:
            continue

        idx = np.arange(j, i + 1)

        age_min = ((times_ns[i] - times_ns[idx]).astype(np.float64) / 60e9).astype(np.float32)
        age_min = np.clip(age_min, 0.0, None)

        s = score[idx].astype(np.float32)

        # item features
        x_items = np.stack(
            [s, np.abs(s), s * s, np.tanh(2.0 * s), age_min, np.log1p(age_min)],
            axis=1
        ).astype(np.float32)

        # context
        t = times_us[i]
        minute_of_day = t.hour * 60 + t.minute
        tod = 2 * np.pi * (minute_of_day / 1440.0)
        x_ctx = np.array([np.log(float(df.loc[i, "aapl_price"])), np.sin(tod), np.cos(tod)], dtype=np.float32)

        samples.append(Sample(
            x_items=x_items,
            x_ctx=x_ctx,
            y=Y[i].astype(np.float32),
            r=R[i].astype(np.float32),
            t_us=times_us[i]
        ))

    return samples


class NewsDataset(Dataset):
    def __init__(self, samples: List[Sample]):
        self.s = samples

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        a = self.s[i]
        return a.x_items, a.x_ctx, a.y, a.r, str(a.t_us)


def collate_pad(batch):
    x_items_list, x_ctx_list, y_list, r_list, t_list = zip(*batch)
    B = len(batch)
    Nmax = max(x.shape[0] for x in x_items_list)
    F = x_items_list[0].shape[1]
    C = x_ctx_list[0].shape[0]
    H = y_list[0].shape[0]

    x_items = np.zeros((B, Nmax, F), dtype=np.float32)
    mask = np.zeros((B, Nmax), dtype=np.bool_)
    x_ctx = np.zeros((B, C), dtype=np.float32)
    y = np.zeros((B, H), dtype=np.float32)
    r = np.zeros((B, H), dtype=np.float32)

    for b in range(B):
        n = x_items_list[b].shape[0]
        x_items[b, :n, :] = x_items_list[b]
        mask[b, :n] = True
        x_ctx[b, :] = x_ctx_list[b]
        y[b, :] = y_list[b]
        r[b, :] = r_list[b]

    return (
        torch.from_numpy(np.nan_to_num(x_items)),
        torch.from_numpy(mask),
        torch.from_numpy(np.nan_to_num(x_ctx)),
        torch.from_numpy(np.nan_to_num(y)),
        torch.from_numpy(np.nan_to_num(r)),
        list(t_list),
    )


def time_split(samples: List[Sample], train_frac=0.7, val_frac=0.15):
    samples = sorted(samples, key=lambda s: s.t_us)
    n = len(samples)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)
    return samples[:n_tr], samples[n_tr:n_tr+n_va], samples[n_tr+n_va:]


class TimeBasis(nn.Module):
    def __init__(self, taus_min: Tuple[int, ...]):
        super().__init__()
        self.register_buffer("taus", torch.tensor(taus_min, dtype=torch.float32))

    def forward(self, age_min: torch.Tensor) -> torch.Tensor:
        taus = self.taus.view(1, 1, -1)
        return torch.exp(-age_min.unsqueeze(-1) / taus)


class TimeGate(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

    def forward(self, age_min: torch.Tensor) -> torch.Tensor:
        return self.net(age_min.unsqueeze(-1)).squeeze(-1)


class ContextPooling(nn.Module):
    def __init__(self, d_model: int, ctx_dim: int):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(ctx_dim, d_model), nn.Tanh())
        self.scale = d_model ** -0.5

    def forward(self, h: torch.Tensor, mask: torch.Tensor, x_ctx: torch.Tensor):
        q = self.q(x_ctx).unsqueeze(1)
        scores = (h * q).sum(-1) * self.scale
        scores = scores.masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=1)
        pooled = (h * attn.unsqueeze(-1)).sum(dim=1)
        return pooled, attn


class MultiHorizonAttention(nn.Module):
    def __init__(self, item_dim: int, ctx_dim: int, d_model: int, dropout: float, taus_min: Tuple[int, ...], H: int):
        super().__init__()
        self.tb = TimeBasis(taus_min)
        self.gate = TimeGate(d_model)
        k = len(taus_min)

        self.item_mlp = nn.Sequential(
            nn.Linear(item_dim + k, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )

        self.self_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.pool = ContextPooling(d_model, ctx_dim)

        self.head = nn.Sequential(
            nn.Linear(d_model + ctx_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, H),
        )

    def forward(self, x_items, mask, x_ctx):
        age_min = x_items[:, :, 4].clamp_min(0.0)
        tb = self.tb(age_min)
        x = torch.cat([x_items, tb], dim=-1)

        h = self.item_mlp(x)
        g = self.gate(age_min)
        h = h * g.unsqueeze(-1)

        h2, _ = self.self_attn(h, h, h, key_padding_mask=(~mask))
        h = h + torch.nan_to_num(h2)

        pooled, attn = self.pool(h, mask, x_ctx)
        logits = self.head(torch.cat([pooled, x_ctx], dim=1))
        logits = torch.nan_to_num(logits).clamp(-30, 30)
        return logits, attn


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, rs, ps = [], [], []
    for x_items, mask, x_ctx, y, r, _t in loader:
        x_items, mask, x_ctx = x_items.to(device), mask.to(device), x_ctx.to(device)
        logits, _ = model(x_items, mask, x_ctx)
        prob = torch.sigmoid(logits).cpu().numpy()
        ys.append(y.numpy())
        rs.append(r.numpy())
        ps.append(prob)
    return np.concatenate(ys), np.concatenate(rs), np.concatenate(ps)


def train_mu_stats(r_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H = r_train.shape[1]
    mu_up = np.zeros(H, dtype=np.float64)
    mu_dn = np.zeros(H, dtype=np.float64)
    for k in range(H):
        up = y_train[:, k] == 1
        dn = ~up
        mu_up[k] = float(np.mean(r_train[up, k])) if up.any() else 0.0
        mu_dn[k] = float(np.mean(r_train[dn, k])) if dn.any() else 0.0
    return mu_up, mu_dn


def expected_return(p: np.ndarray, mu_up: np.ndarray, mu_dn: np.ndarray) -> np.ndarray:
    return p * mu_up.reshape(1, -1) + (1.0 - p) * mu_dn.reshape(1, -1)


def horizon_auc_skill(y: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      auc_adj[k] = max(auc, 1-auc) (so inverted becomes good after flipping)
      flip[k] = True if auc < 0.5
      skill[k] = max(auc_adj - 0.5, 0)
    """
    H = y.shape[1]
    auc_adj = np.full(H, np.nan, dtype=np.float64)
    flip = np.zeros(H, dtype=bool)
    skill = np.zeros(H, dtype=np.float64)
    for k in range(H):
        yk = y[:, k]
        pk = p[:, k]
        if len(np.unique(yk)) < 2:
            auc_adj[k] = np.nan
            flip[k] = False
            skill[k] = 0.0
            continue
        auc = roc_auc_score(yk, pk)
        if auc < 0.5:
            flip[k] = True
            auc = 1.0 - auc
        auc_adj[k] = auc
        skill[k] = max(auc - 0.5, 0.0)
    return auc_adj, flip, skill


def policy_skill_gated(
    y: np.ndarray,
    r: np.ndarray,
    p: np.ndarray,
    mu_up: np.ndarray,
    mu_dn: np.ndarray,
    skill: np.ndarray,
    flip: np.ndarray,
    conf_thr: float,
    min_edge: float,
    cost_bps: float,
) -> Tuple[float, float, float, int, int]:
    """
    Choose horizon by (skill * (abs(E[ret]) - cost)).
    Trade direction by sign(E[ret]).
    Act only if:
      - confidence >= conf_thr
      - (abs(E[ret]) - cost) >= min_edge
      - skill > 0
    Returns: mean_pnl, total_pnl, acc_on_acted, acted, total
    """
    cost = cost_bps / 10000.0

    p2 = p.copy()
    if flip.any():
        p2[:, flip] = 1.0 - p2[:, flip]

    conf = np.abs(p2 - 0.5) * 2.0               # (N,H) in [0,1]
    eret = expected_return(p2, mu_up, mu_dn)    # (N,H)
    edge = np.abs(eret) - cost                   # (N,H)

    # skill-gated scoring
    s = (skill.reshape(1, -1) * edge)
    s[:, skill <= 0] = -1e18

    h_star = s.argmax(axis=1)
    s_star = s.max(axis=1)
    conf_star = conf[np.arange(len(h_star)), h_star]
    edge_star = edge[np.arange(len(h_star)), h_star]
    eret_star = eret[np.arange(len(h_star)), h_star]

    act = (conf_star >= conf_thr) & (edge_star >= min_edge) & (s_star > -1e17)
    acted = int(act.sum())
    total = int(len(act))
    if acted == 0:
        return -1e18, -1e18, 0.0, 0, total

    idx = np.where(act)[0]
    chosen = h_star[idx]

    pred_dir = (eret_star[idx] >= 0).astype(int)      # 1=long, 0=short
    true = y[idx, chosen].astype(int)

    acc = float(accuracy_score(true, pred_dir))

    realized = r[idx, chosen]
    pnl = np.where(pred_dir == 1, realized, -realized) - cost
    mean_pnl = float(np.mean(pnl))
    total_pnl = float(np.sum(pnl))
    return mean_pnl, total_pnl, acc, acted, total


def tune_policy_on_val(
    yv: np.ndarray,
    rv: np.ndarray,
    pv: np.ndarray,
    mu_up: np.ndarray,
    mu_dn: np.ndarray,
    skill: np.ndarray,
    flip: np.ndarray,
    cost_bps: float,
    min_actions: int,
    select_metric: str,
) -> Tuple[float, float, float]:
    # conf + min_edge grid
    best_score = -1e18
    best_conf = 0.0
    best_edge = 0.0

    conf_grid = np.linspace(0.0, 0.9, 19)
    edge_grid = np.array([0.0, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005], dtype=np.float64)

    for c in conf_grid:
        for e in edge_grid:
            mean_pnl, total_pnl, _acc, acted, _total = policy_skill_gated(
                y=yv, r=rv, p=pv, mu_up=mu_up, mu_dn=mu_dn,
                skill=skill, flip=flip,
                conf_thr=float(c), min_edge=float(e), cost_bps=cost_bps,
            )
            if acted < min_actions:
                continue

            score = total_pnl if select_metric == "pnl" else mean_pnl
            if score > best_score:
                best_score = score
                best_conf = float(c)
                best_edge = float(e)

    return best_conf, best_edge, best_score


def per_horizon_report(name: str, horizons: List[int], y: np.ndarray, p: np.ndarray):
    print(f"\n== {name}: per-horizon ==")
    for k, h in enumerate(horizons):
        yk = y[:, k]
        pk = p[:, k]
        acc = accuracy_score(yk, (pk >= 0.5).astype(int))
        auc = roc_auc_score(yk, pk) if len(np.unique(yk)) == 2 else float("nan")
        pr = average_precision_score(yk, pk) if len(np.unique(yk)) == 2 else float("nan")
        prec, rec, f1, _ = precision_recall_fscore_support(yk, (pk >= 0.5).astype(int), average="binary", zero_division=0)
        print(f"H={h:4d}m | acc@0.5={acc:.4f} auc={auc:.4f} pr_auc={pr:.4f} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--horizons", default="5,15,60,240,1440")
    ap.add_argument("--max-lookback-min", type=int, default=0, help="0=all history")
    ap.add_argument("--max-items", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ablate-sentiment", choices=["none", "zero", "shuffle"], default="none")
    ap.add_argument("--select-metric", choices=["pnl", "mean_pnl"], default="pnl")
    ap.add_argument("--min-actions", type=int, default=30)
    ap.add_argument("--cost-bps", type=float, default=0.0)
    args = ap.parse_args()

    seed_everything(args.seed)

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    df = pd.read_csv(args.csv)

    samples = build_samples(df, horizons, args.max_lookback_min, args.max_items, args.ablate_sentiment, args.seed)
    tr, va, te = time_split(samples)
    print(f"Samples={len(samples)} | train={len(tr)} val={len(va)} test={len(te)} | horizons={horizons}")

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ytr = np.stack([s.y for s in tr], axis=0)
    rtr = np.stack([s.r for s in tr], axis=0)
    mu_up, mu_dn = train_mu_stats(rtr, ytr)
    print("[INFO] mu_up per horizon:", {h: float(mu_up[i]) for i, h in enumerate(horizons)})
    print("[INFO] mu_dn per horizon:", {h: float(mu_dn[i]) for i, h in enumerate(horizons)})

    pos = ytr.sum(axis=0)
    neg = (1 - ytr).sum(axis=0)
    pos_weight = (neg / np.maximum(pos, 1.0)).astype(np.float32)
    print("[INFO] pos_weight per horizon:", {h: float(w) for h, w in zip(horizons, pos_weight)})

    H = len(horizons)
    taus_min = (5, 15, 60, 180, 720, 1440, 4320, 10080, 43200, 216000, 525600)

    model = MultiHorizonAttention(
        item_dim=6,
        ctx_dim=3,
        d_model=args.d_model,
        dropout=args.dropout,
        taus_min=taus_min,
        H=H
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    train_ld = DataLoader(NewsDataset(tr), batch_size=args.batch, shuffle=True, collate_fn=collate_pad)
    val_ld = DataLoader(NewsDataset(va), batch_size=args.batch, shuffle=False, collate_fn=collate_pad)
    test_ld = DataLoader(NewsDataset(te), batch_size=args.batch, shuffle=False, collate_fn=collate_pad)

    best_val_score = -1e18
    best_state = None
    best_conf = 0.0
    best_edge = 0.0
    best_flip = np.zeros(H, dtype=bool)
    best_skill = np.zeros(H, dtype=np.float64)

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []

        for x_items, mask, x_ctx, y, _r, _t in train_ld:
            x_items, mask, x_ctx, y = x_items.to(device), mask.to(device), x_ctx.to(device), y.to(device)

            opt.zero_grad(set_to_none=True)
            logits, _ = model(x_items, mask, x_ctx)

            loss_raw = bce(logits, y)  # (B,H)
            pw = torch.tensor(pos_weight, device=device).view(1, -1)
            loss = (loss_raw * (y * pw + (1 - y))).mean()

            if not torch.isfinite(loss):
                raise SystemExit("❌ Non-finite loss (NaN/inf).")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        yv, rv, pv = predict(model, val_ld, device)

        auc_adj, flip, skill = horizon_auc_skill(yv, pv)
        conf_thr, min_edge, val_score = tune_policy_on_val(
            yv=yv, rv=rv, pv=pv,
            mu_up=mu_up, mu_dn=mu_dn,
            skill=skill, flip=flip,
            cost_bps=args.cost_bps,
            min_actions=args.min_actions,
            select_metric=args.select_metric,
        )

        tr_loss = float(np.mean(losses)) if losses else float("nan")
        print(f"Epoch {ep:02d} | train_loss={tr_loss:.4f} | VAL best_conf_thr={conf_thr:.2f} | min_edge={min_edge:.6f} | VAL_policy_score={val_score:.6f}")

        if val_score > best_val_score:
            best_val_score = val_score
            best_conf = conf_thr
            best_edge = min_edge
            best_flip = flip.copy()
            best_skill = skill.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    yv, rv, pv = predict(model, val_ld, device)
    yt, rt, pt = predict(model, test_ld, device)

    per_horizon_report("VAL", horizons, yv, pv)
    per_horizon_report("TEST", horizons, yt, pt)

    # policy evaluation (skill+flip frozen from best epoch)
    v_mean, v_total, v_acc, v_act, v_tot = policy_skill_gated(
        y=yv, r=rv, p=pv, mu_up=mu_up, mu_dn=mu_dn,
        skill=best_skill, flip=best_flip,
        conf_thr=best_conf, min_edge=best_edge, cost_bps=args.cost_bps
    )
    t_mean, t_total, t_acc, t_act, t_tot = policy_skill_gated(
        y=yt, r=rt, p=pt, mu_up=mu_up, mu_dn=mu_dn,
        skill=best_skill, flip=best_flip,
        conf_thr=best_conf, min_edge=best_edge, cost_bps=args.cost_bps
    )

    print("\n[POLICY META]")
    print("flip_horizons:", {h: bool(best_flip[i]) for i, h in enumerate(horizons)})
    print("skill_horizons:", {h: float(best_skill[i]) for i, h in enumerate(horizons)})

    print(f"\n== VAL: POLICY(SkillGated) conf_thr={best_conf:.2f} min_edge={best_edge:.6f} cost_bps={args.cost_bps} ==")
    print(f"coverage={v_act/v_tot:.4f} | acted={v_act}/{v_tot} | acc_on_acted={v_acc:.4f} | mean_pnl={v_mean:.6f} | total_pnl={v_total:.6f}")

    print(f"\n== TEST: POLICY(SkillGated) conf_thr={best_conf:.2f} min_edge={best_edge:.6f} cost_bps={args.cost_bps} ==")
    print(f"coverage={t_act/t_tot:.4f} | acted={t_act}/{t_tot} | acc_on_acted={t_acc:.4f} | mean_pnl={t_mean:.6f} | total_pnl={t_total:.6f}")


if __name__ == "__main__":
    main()
