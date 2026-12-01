"""Train one ensemble member.

Example:
    python -m allpred.train --dataset cnmc --root data/C-NMC_Leukemia/training_data \
        --split patient --arch resnet50 --seed 0 --out runs/cnmc_patient_resnet50_s0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import CellDataset, build_transforms, index_dataset, leakage_report, split_dataframe
from .metrics import classification_metrics
from .models import build_model, get_device
from .uncertainty import softmax


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["cnmc", "allidb2", "aria"])
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="patient", choices=["patient", "image"])
    p.add_argument("--split-seed", type=int, default=0, help="fixed across ensemble members")
    p.add_argument("--target", default="label", choices=["label", "subtype"])
    p.add_argument("--arch", default="resnet50")
    p.add_argument("--seed", type=int, default=0, help="initialisation / data-order seed")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--max-train-images", type=int, default=0, help="debug: subsample training set")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    df = split_dataframe(index_dataset(a.dataset, a.root), mode=a.split, seed=a.split_seed)
    df.to_csv(out / "split.csv", index=False)
    leak = leakage_report(df)
    tr = df[df.split == "train"]
    if a.max_train_images:
        tr = tr.sample(min(a.max_train_images, len(tr)), random_state=a.seed)
    va, te = df[df.split == "val"], df[df.split == "test"]
    n_cls = int(df[a.target].max()) + 1
    print(f"[data] train={len(tr)} val={len(va)} test={len(te)} classes={n_cls} leakage={leak} device={device}")

    mk = lambda d, train: DataLoader(CellDataset(d, build_transforms(a.img_size, train), a.target),
                                     batch_size=a.batch_size, shuffle=train, num_workers=a.workers,
                                     pin_memory=device.type == "cuda", drop_last=train and len(d) > a.batch_size)
    dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)

    model = build_model(a.arch, n_cls, a.dropout, pretrained=not a.no_pretrained).to(device)
    counts = np.bincount(tr[a.target], minlength=n_cls).astype(float)
    w = torch.tensor(counts.sum() / (n_cls * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * max(len(dl_tr), 1), pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, history = -1.0, []
    for ep in range(a.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        lv, yv = predict_logits(model, dl_va, device)
        m = classification_metrics(softmax(lv), yv)
        score = m["balanced_accuracy"]
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), **{f"val_{k}": v for k, v in m.items()}})
        print(f"[ep {ep:02d}] loss={tot / max(n, 1):.4f} val_bacc={score:.4f} val_auc={m.get('auc', float('nan')):.4f} ({time.time() - t0:.0f}s)")
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "model.pt")

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    lv, yv = predict_logits(model, dl_va, device)
    lt, yt = predict_logits(model, dl_te, device)
    np.savez(out / "logits.npz", val_logits=lv, val_y=yv, test_logits=lt, test_y=yt)
    test_m = classification_metrics(softmax(lt), yt)
    json.dump({"args": vars(a), "leakage": leak, "history": history, "best_val_bacc": best, "test": test_m},
              open(out / "train_summary.json", "w"), indent=2)
    print("[test]", json.dumps(test_m, indent=1))


if __name__ == "__main__":
    main()
