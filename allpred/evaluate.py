"""Evaluate a set of trained members (deep ensemble, optionally + MC dropout)
on the internal test split or an external dataset.

Example (internal):
    python -m allpred.evaluate --runs runs/cnmc_patient_resnet50_s{0,1,2,3,4} \
        --out results/cnmc_patient_internal.json
Example (external, cross-dataset):
    python -m allpred.evaluate --runs runs/cnmc_patient_resnet50_s{0,1,2,3,4} \
        --eval-dataset allidb2 --eval-root data/ALL_IDB2 --out results/cnmc_to_allidb2.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import CellDataset, build_transforms, index_dataset
from .metrics import bootstrap_ci, classification_metrics
from .models import build_model, enable_mc_dropout, get_device
from .uncertainty import (brier, decompose, ece, fit_temperature, risk_coverage, softmax,
                          threshold_for_risk)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run dirs of ensemble members (same split)")
    p.add_argument("--eval-dataset", default=None, choices=[None, "cnmc", "allidb2", "aria"])
    p.add_argument("--eval-root", default=None)
    p.add_argument("--mc-passes", type=int, default=0, help="MC-dropout passes on the first member (0 = off)")
    p.add_argument("--target-risk", type=float, default=0.02, help="max error allowed on auto-reported cases")
    p.add_argument("--sweep-risks", type=float, nargs="*", default=[0.02, 0.05, 0.10],
                   help="additional target risks reported in the referral sweep")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


@torch.no_grad()
def _logits(model, loader, device, mc: bool = False):
    enable_mc_dropout(model) if mc else model.eval()
    return torch.cat([model(x.to(device)).float().cpu() for x, _ in loader]).numpy()


def _summary(probs, y, groups, unc, n_boot, label):
    m = classification_metrics(probs, y)
    m["ece"] = ece(probs, y)
    m["brier"] = brier(probs, y)
    if unc is not None:
        m["aurc"] = risk_coverage(probs, y, unc)["aurc"]
    ci = bootstrap_ci(probs, y, groups, n_boot=n_boot) if n_boot else {}
    return {"name": label, "metrics": m, "ci95": ci}


def main(argv=None):
    a = parse_args(argv)
    device = get_device()
    run0 = Path(a.runs[0])
    targs = json.load(open(run0 / "train_summary.json"))["args"]
    split = pd.read_csv(run0 / "split.csv")
    val_df = split[split.split == "val"]
    if a.eval_dataset:
        if targs["target"] != "label":
            raise ValueError("Cross-dataset evaluation is defined for the binary task only.")
        eval_df, eval_name = index_dataset(a.eval_dataset, a.eval_root), f"{a.eval_dataset}(external)"
    else:
        eval_df, eval_name = split[split.split == "test"], f"{targs['dataset']}(internal-test)"

    tf = build_transforms(targs["img_size"], train=False)
    mk = lambda d: DataLoader(CellDataset(d, tf, targs["target"]), batch_size=a.batch_size, num_workers=a.workers)
    dl_val, dl_eval = mk(val_df), mk(eval_df)
    yv, ye = val_df[targs["target"]].to_numpy(), eval_df[targs["target"]].to_numpy()
    groups = eval_df["patient"].to_numpy()
    n_cls = int(split[targs["target"]].max()) + 1

    temps, val_raw, val_cal, eval_raw, eval_cal, eval_mc = [], [], [], [], [], []
    for r in a.runs:
        ra = json.load(open(Path(r) / "train_summary.json"))["args"]
        model = build_model(ra["arch"], n_cls, ra["dropout"], pretrained=False).to(device)
        model.load_state_dict(torch.load(Path(r) / "model.pt", map_location=device))
        lv, le = _logits(model, dl_val, device), _logits(model, dl_eval, device)
        T = fit_temperature(lv, yv)
        temps.append(T)
        val_raw.append(softmax(lv)); val_cal.append(softmax(lv, T))
        eval_raw.append(softmax(le)); eval_cal.append(softmax(le, T))
        if r == a.runs[0]:  # MC dropout is evaluated as a single-model alternative to ensembling
            for _ in range(a.mc_passes):
                eval_mc.append(softmax(_logits(model, dl_eval, device, mc=True), T))
        print(f"[member] {r}  T={T:.3f}")

    results = {"eval_set": eval_name, "n_images": int(len(ye)), "n_groups": int(len(np.unique(groups))),
               "members": a.runs, "temperatures": temps, "rows": []}
    single_raw, single_cal = eval_raw[0], eval_cal[0]
    ens = decompose(np.stack(eval_cal))
    results["rows"].append(_summary(single_raw, ye, groups, 1 - single_raw.max(1), a.n_boot, "single"))
    results["rows"].append(_summary(single_cal, ye, groups, 1 - single_cal.max(1), a.n_boot, "single+TS"))
    if eval_mc:
        mc = decompose(np.stack(eval_mc))
        results["rows"].append(_summary(mc["mean"], ye, groups, mc["total"], a.n_boot, f"single+MC-dropout(T={a.mc_passes})"))
    if len(a.runs) > 1:
        ens_raw = decompose(np.stack(eval_raw))
        results["rows"].append(_summary(ens_raw["mean"], ye, groups, ens_raw["total"], a.n_boot, f"ensemble(M={len(a.runs)})"))
        results["rows"].append(_summary(ens["mean"], ye, groups, ens["total"], a.n_boot, f"ensemble(M={len(a.runs)})+TS"))

    # Selective prediction / referral: threshold chosen on VALIDATION, applied to eval set.
    vens = decompose(np.stack(val_cal))

    def selective_at(risk):
        t = threshold_for_risk(vens["mean"], yv, vens["total"], risk)
        k = ens["total"] <= t
        s = {"target_risk": risk, "threshold": t, "coverage": float(k.mean()), "referral_rate": float(1 - k.mean())}
        if k.any():
            s["retained_metrics"] = classification_metrics(ens["mean"][k], ye[k])
            s["retained_error"] = float((ens["mean"][k].argmax(1) != ye[k]).mean())
        if (~k).any():
            s["referred_error_rate"] = float((ens["mean"][~k].argmax(1) != ye[~k]).mean())
        return s, t, k

    sel, thr, keep = selective_at(a.target_risk)
    results["selective"] = sel
    results["selective_sweep"] = [selective_at(r)[0] for r in sorted(set(a.sweep_risks) | {a.target_risk})]
    results["errors_captured_by_referral"] = float(
        (~keep & (ens["mean"].argmax(1) != ye)).sum() / max((ens["mean"].argmax(1) != ye).sum(), 1))
    rc = risk_coverage(ens["mean"], ye, ens["total"])
    results["risk_coverage"] = {"coverage": rc["coverage"][:: max(1, len(ye) // 200)].tolist(),
                                "risk": rc["risk"][:: max(1, len(ye) // 200)].tolist()}

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    pd.DataFrame({"path": eval_df["path"].to_numpy(), "y": ye, "p_blast": ens["mean"][:, -1] if n_cls == 2 else np.nan,
                  "pred": ens["mean"].argmax(1), "u_total": ens["total"], "u_epistemic": ens["epistemic"],
                  "referred": ~keep}).to_csv(out.with_suffix(".predictions.csv"), index=False)
    json.dump({"runs": [str(Path(r).resolve()) for r in a.runs], "temperatures": temps, "threshold": thr,
               "target_risk": a.target_risk, "img_size": targs["img_size"], "target": targs["target"], "n_classes": n_cls},
              open(out.with_suffix(".calibration.json"), "w"), indent=2)
    for row in results["rows"]:
        m = row["metrics"]
        print(f"{row['name']:<24} acc={m['accuracy']:.4f} bacc={m['balanced_accuracy']:.4f} "
              f"auc={m.get('auc', float('nan')):.4f} ece={m['ece']:.4f} aurc={m.get('aurc', float('nan')):.4f}")
    for s in results["selective_sweep"]:
        print("[selective]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                         for k, v in s.items() if k != "retained_metrics"}))


if __name__ == "__main__":
    main()
