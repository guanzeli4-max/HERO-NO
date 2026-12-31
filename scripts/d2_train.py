"""Train one model / seed on D2 and write predictions (Plan 2a, Task 6).

    python scripts/d2_train.py --model heronet --seed 0
Selection on the validation split only; calibration/test/OOD are predicted after training.
Overwrite guard: refuses to start when <out>/<run>/seed_<s>/summary.json already exists (a finished run) unless
--force is given; d2_run_queue.py and d2_train_all.ps1 skip finished runs before calling this script."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from hero_no.d2nn.baselines import afl_residual, build, is_pinn
from hero_no.d2nn.dataset import DATA_DIR, D2Dataset, load_set, load_split, save_stats, target_stats
from hero_no.d2nn.metrics import field_metrics, normalized_mse

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {"heronet": dict(epochs=150, lr=5e-4), "fno_res": dict(epochs=150, lr=1e-3)}
BASE_DEFAULT = dict(epochs=100, lr=1e-3)
PDE_LAMBDA = 1.0
OOD = ("ood_epstau", "ood_T", "ood_rib")


def run_name(model: str, tag: str | None) -> str:
    return model if not tag else f"{model}__{tag}"


def _cosine_warmup(warm, total):
    def f(step):
        if step < warm:
            return step / max(1, warm)
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return f


def _clean_state(model):
    """neuralop's BaseModel.state_dict injects a non-tensor '_metadata' entry that load_state_dict rejects."""
    return {k: v for k, v in model.state_dict().items() if k != "_metadata"}


def _to(batch, dev):
    phys = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch["phys"].items()}
    return batch["x"].to(dev), batch["y"].to(dev), phys


def _loss(model, x, y, phys, std):
    pred = model(x, phys)
    loss = normalized_mse(pred, y, std)
    if is_pinn(model):
        r = afl_residual(pred[:, 1].double(), pred[:, 2].double(), phys["sigma"].double(),
                         phys["J"].double(), phys["la"].double())
        loss = loss + PDE_LAMBDA * (r ** 2).mean().float()
    return loss


@torch.no_grad()
def _val_loss(model, loader, std, dev):
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        x, y, phys = _to(b, dev)
        tot += normalized_mse(model(x, phys), y, std).item() * len(x)
        n += len(x)
    return tot / max(n, 1)


@torch.no_grad()
def _predict(model, ds, dev, batch):
    model.eval()
    P, Y = [], []
    for b in DataLoader(ds, batch_size=batch):
        x, y, phys = _to(b, dev)
        P.append(model(x, phys).float().cpu().numpy())
        Y.append(y.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y)


def train(model_name, seed, out_dir, data_dir=DATA_DIR, epochs=None, lr=None, batch=8, n_train=0,
          device=None, weight_decay=1e-5, warmup_epochs=5, tag: str | None = None,
          model_kw: dict | None = None, force: bool = False) -> dict:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hp = {**BASE_DEFAULT, **DEFAULTS.get(model_name, {})}
    epochs = epochs or hp["epochs"]
    lr = lr or hp["lr"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = Path(out_dir) / run_name(model_name, tag) / f"seed_{seed}"
    if (out / "summary.json").exists() and not force:
        raise FileExistsError(f"{out / 'summary.json'} exists (finished run); pass --force to retrain and overwrite")
    out.mkdir(parents=True, exist_ok=True)
    (out / "best.pt").unlink(missing_ok=True)

    tr_ds = load_split("train", res=64, data_dir=data_dir)
    if n_train:
        tr_ds.indices = tr_ds.indices[:n_train]
    va_ds = load_split("val", res=64, data_dir=data_dir)
    st = target_stats(tr_ds)
    save_stats(st, out / "target_stats.json")
    std = torch.tensor(st["std"], dtype=torch.float32, device=dev)

    model = build(model_name, **(model_kw or {})).to(dev)
    if hasattr(model, "set_target_stats"):
        model.set_target_stats(st["mean"], st["std"])
    n_par = sum(p.numel() for p in model.parameters())
    tr_ld = DataLoader(tr_ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_ld = DataLoader(va_ds, batch_size=batch)
    hist, best, best_ep, t0 = [], float("inf"), -1, time.time()
    if n_par:
        opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        steps = epochs * max(1, len(tr_ld))
        sch = LambdaLR(opt, _cosine_warmup(warmup_epochs * max(1, len(tr_ld)), steps))
        for ep in range(epochs):
            model.train()
            for b in tr_ld:
                x, y, phys = _to(b, dev)
                loss = _loss(model, x, y, phys, std)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            v = _val_loss(model, va_ld, std, dev)
            hist.append(v)
            if v < best:
                best, best_ep = v, ep
                torch.save({"model": _clean_state(model), "epoch": ep, "seed": seed}, out / "best.pt")
        if best_ep < 0:
            raise RuntimeError(f"{model_name} seed {seed}: no epoch produced a finite improving val loss "
                               f"(last val losses: {hist[-5:]}); no checkpoint saved")
        model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    else:
        best = _val_loss(model, va_ld, std, dev)
        hist = [best]

    preds = {}
    for key in ("val", "cal", "test"):
        ds = load_split(key, res=64, data_dir=data_dir)
        if len(ds):
            p, y = _predict(model, ds, dev, batch)
            np.savez_compressed(out / f"pred_{key}.npz", pred=p, y=y, index=np.asarray(ds.indices))
            preds[key] = field_metrics(p, y)
    te128 = load_split("test", res=128, data_dir=data_dir)
    if len(te128) and te128.has_labels:
        p, y = _predict(model, te128, dev, batch)
        np.savez_compressed(out / "pred_test_res128.npz", pred=p, y=y, index=np.asarray(te128.indices))
        preds["test_res128"] = field_metrics(p, y)
    for s in OOD:
        if (Path(data_dir) / f"d2_{s}.h5").exists():
            ds = load_set(s, res=64, data_dir=data_dir)
            p, y = _predict(model, ds, dev, batch)
            np.savez_compressed(out / f"pred_{s}.npz", pred=p, y=y, index=np.asarray(ds.indices))
            preds[s] = field_metrics(p, y)

    k_mean = None
    if getattr(model, "k_head", None) is not None:
        model.eval()
        acc, cnt = {}, 0
        with torch.no_grad():
            for b in DataLoader(load_split("test", res=64, data_dir=data_dir), batch_size=batch):
                x, _, phys = _to(b, dev)
                K = model.prior_fields(x, phys)[1]
                for q, v in K.items():
                    acc[q] = acc.get(q, 0.0) + v.double().sum().item()
                cnt += len(x)
        if cnt:
            k_mean = {q: s / cnt for q, s in acc.items()}

    summary = {"model": model_name, "tag": tag, "model_kw": model_kw or {}, "seed": seed, "epochs": epochs, "lr": lr, "batch": batch,
               "n_train": len(tr_ds), "dropped_train": tr_ds.dropped, "n_parameters": n_par,
               "best_epoch": best_ep, "best_val_nmse": best, "val_history": hist, "metrics": preds,
               "wall_s": time.time() - t0}
    if k_mean is not None:
        summary["K_test_mean"] = k_mean
    if hasattr(model, "gate_values"):
        summary["gate"] = model.gate_values()
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--model-kw", type=json.loads, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "d2nn")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--force", action="store_true", help="overwrite a finished run (existing summary.json)")
    a = ap.parse_args()
    s = train(a.model, a.seed, a.out, a.data_dir, a.epochs, a.lr, a.batch, a.n_train,
              tag=a.tag, model_kw=a.model_kw, force=a.force)
    print(json.dumps({k: s[k] for k in ("model", "seed", "best_epoch", "best_val_nmse", "wall_s")}, indent=2))


if __name__ == "__main__":
    main()
