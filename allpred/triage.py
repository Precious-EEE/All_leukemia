"""Human-in-the-loop triage workflow (the "agentic" component).

A small, auditable orchestrator that calls a sequence of tools for each image:

    1. quality_check  - reject blurred / badly exposed images
    2. classify       - calibrated deep-ensemble prediction
    3. uncertainty    - total + epistemic uncertainty
    4. decide         - auto-report only if uncertainty <= threshold frozen on
                        validation data; otherwise refer to a haematologist
    5. report         - structured JSON + Markdown with a full audit trail

Every decision is rule-based and logged, so the workflow is deterministic
and reviewable; nothing is ever finalised without a route to a human.

Example:
    python -m allpred.triage --calibration results/cnmc_patient_internal.calibration.json \
        --images path/to/cells/*.bmp --out reports/triage
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import build_transforms
from .models import build_model, get_device
from .uncertainty import decompose, softmax

BIN_NAMES = ["normal (hem)", "leukaemic blast (ALL)"]
SUB_NAMES = ["benign", "early pre-B", "pre-B", "pro-B"]


class TriageAgent:
    def __init__(self, calibration: str, blur_min: float = 15.0, bright_range=(30, 235)):
        self.cfg = json.load(open(calibration))
        self.device = get_device()
        self.tf = build_transforms(self.cfg["img_size"], train=False)
        self.blur_min, self.bright_range = blur_min, bright_range
        self.names = BIN_NAMES if self.cfg["n_classes"] == 2 else SUB_NAMES
        self.models = []
        for r in self.cfg["runs"]:
            ra = json.load(open(Path(r) / "train_summary.json"))["args"]
            m = build_model(ra["arch"], self.cfg["n_classes"], ra["dropout"], pretrained=False).to(self.device)
            m.load_state_dict(torch.load(Path(r) / "model.pt", map_location=self.device))
            self.models.append(m.eval())

    # ---- tools ------------------------------------------------------------ #
    def quality_check(self, img: Image.Image) -> dict:
        g = np.asarray(img.convert("L"), dtype=np.float32)
        lap = g[1:-1, 1:-1] * -4 + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        sharp, bright = float(lap.var()), float(g.mean())
        ok = sharp >= self.blur_min and self.bright_range[0] <= bright <= self.bright_range[1]
        return {"passed": ok, "sharpness": sharp, "brightness": bright}

    @torch.no_grad()
    def classify(self, img: Image.Image) -> dict:
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        probs = np.stack([softmax(m(x).float().cpu().numpy(), T) for m, T in zip(self.models, self.cfg["temperatures"])])
        d = decompose(probs)
        p = d["mean"][0]
        return {"probs": {n: float(v) for n, v in zip(self.names, p)}, "pred": self.names[int(p.argmax())],
                "u_total": float(d["total"][0]), "u_epistemic": float(d["epistemic"][0])}

    def decide(self, q: dict, c: dict | None) -> dict:
        if not q["passed"]:
            return {"action": "REJECT_REACQUIRE", "reason": "image failed quality check"}
        if c["u_total"] > self.cfg["threshold"]:
            return {"action": "REFER_TO_HAEMATOLOGIST",
                    "reason": f"uncertainty {c['u_total']:.3f} > threshold {self.cfg['threshold']:.3f}"}
        return {"action": "AUTO_REPORT_FOR_REVIEW",
                "reason": f"uncertainty within validated limit (target risk {self.cfg['target_risk']:.0%})"}

    # ---- loop ------------------------------------------------------------- #
    def run(self, path: str) -> dict:
        trail = []
        img = Image.open(path)
        q = self.quality_check(img); trail.append({"tool": "quality_check", "output": q})
        c = None
        if q["passed"]:
            c = self.classify(img); trail.append({"tool": "classify+uncertainty", "output": c})
        d = self.decide(q, c); trail.append({"tool": "decide", "output": d})
        return {"image": str(path), "decision": d, "prediction": c, "audit_trail": trail}


def to_markdown(results: list[dict]) -> str:
    lines = ["# ALL triage report", f"Generated {dt.datetime.now().isoformat(timespec='seconds')}", "",
             "| Image | Prediction | P(max) | Uncertainty | Action |", "|---|---|---|---|---|"]
    for r in results:
        c = r["prediction"] or {}
        pm = max(c["probs"].values()) if c else float("nan")
        lines.append(f"| {Path(r['image']).name} | {c.get('pred', '-')} | {pm:.3f} | {c.get('u_total', float('nan')):.3f} | {r['decision']['action']} |")
    n = len(results)
    ref = sum(r["decision"]["action"] != "AUTO_REPORT_FOR_REVIEW" for r in results)
    lines += ["", f"{ref}/{n} images routed to a human. Decision support only, not a diagnosis."]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--calibration", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--out", default="reports/triage")
    a = p.parse_args(argv)
    agent = TriageAgent(a.calibration)
    results = [agent.run(i) for i in a.images]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out / "triage.json", "w"), indent=2)
    (out / "triage.md").write_text(to_markdown(results))
    print(to_markdown(results))


if __name__ == "__main__":
    main()
