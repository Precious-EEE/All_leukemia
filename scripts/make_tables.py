"""Turn results/*.json into LaTeX tables + a risk-coverage figure for the paper,
so every number in the paper is generated from actual runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(m, k, ci=None, pct=True, nd=None):
    if k not in m:
        return "--"
    v = m[k] * (100 if pct else 1)
    nd = nd if nd is not None else (1 if pct else 3)
    s = f"{v:.{nd}f}"
    if ci and k in ci:
        lo, hi = (c * (100 if pct else 1) for c in ci[k])
        s += f" {{\\scriptsize[{lo:.{nd}f}, {hi:.{nd}f}]}}"
    return s


def esc(s):
    return s.replace("_", r"\_")


def row_named(res, prefix):
    rows = [r for r in res["rows"] if r["name"].startswith(prefix)]
    return rows[-1] if rows else res["rows"][0]


def sweep_cov(res, risk):
    for s in res.get("selective_sweep", [res.get("selective", {})]):
        if abs(s.get("target_risk", -1) - risk) < 1e-9:
            return f"{s['coverage'] * 100:.1f}"
    return "--"


PRETTY = {"single": "Single", "single+TS": "Single+TS"}


def pretty(name):
    if name in PRETTY:
        return PRETTY[name]
    if name.startswith("single+MC-dropout"):
        return "MC drop. ($T{=}" + name.split("T=")[1].rstrip(")") + "$)"
    if name.startswith("ensemble"):
        M = name.split("M=")[1].split(")")[0]
        return f"Ens. ($M{{=}}{M}$)" + ("+TS" if name.endswith("+TS") else "")
    return esc(name)


def table_leakage(R, out):
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Split & Bal. Acc. (\%) & AUC & AURC $\downarrow$ & Cov.@2\% & Cov.@5\% \\", r"\midrule"]
    for split in ("image", "patient"):
        f = next((k for k in sorted(R) if k.startswith(f"E1_cnmc_{split}_")), None)
        if f is None:
            continue
        res = R[f]
        row = row_named(res, "ensemble") if any(r["name"].endswith("+TS") for r in res["rows"]) else res["rows"][0]
        row = next((r for r in res["rows"] if r["name"].startswith("ensemble") and r["name"].endswith("+TS")), row)
        m, ci = row["metrics"], row["ci95"]
        label = "Image-level (leaky)" if split == "image" else "Patient-level"
        lines.append(f"{label} & {fmt(m, 'balanced_accuracy', ci)} & {fmt(m, 'auc', ci, pct=False)} & "
                     f"{fmt(m, 'aurc', pct=False, nd=4)} & {sweep_cov(res, 0.02)} & {sweep_cov(res, 0.05)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "leakage.tex").write_text("\n".join(lines))


def table_external(R, out):
    rows = [f for f in sorted(R) if f.startswith("E2_")]
    lines = [r"\begin{tabular}{llcccc}", r"\toprule", r"Test set & Backbone & Bal. Acc. & Sens. & Spec. & AUC \\", r"\midrule"]
    for f in rows:
        parts = f[:-5].split("_")
        m = row_named(R[f], "ensemble")["metrics"]
        lines.append(f"{parts[3].upper()} (external) & {esc('_'.join(parts[4:]))} & {fmt(m, 'balanced_accuracy')} & "
                     f"{fmt(m, 'sensitivity')} & {fmt(m, 'specificity')} & {fmt(m, 'auc', pct=False)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "external.tex").write_text("\n".join(lines))


def table_uncertainty(R, out):
    f = next((k for k in sorted(R) if k.startswith("E3_")), None)
    if f is None:
        return
    res = R[f]
    lines = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & BAcc (\%) & ECE$\downarrow$ & Brier$\downarrow$ & AURC$\downarrow$ \\", r"\midrule"]
    for row in res["rows"]:
        m = row["metrics"]
        lines.append(f"{pretty(row['name'])} & {fmt(m, 'balanced_accuracy')} & {fmt(m, 'ece', pct=False)} & "
                     f"{fmt(m, 'brier', pct=False)} & {fmt(m, 'aurc', pct=False, nd=4)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "uncertainty.tex").write_text("\n".join(lines))

    sw = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{ccccc}", r"\toprule",
          r"$r^\star$ & Auto & Referred & Err.\ auto & Err.\ referred \\", r"\midrule"]
    for s in res.get("selective_sweep", [res["selective"]]):
        sw.append(f"{s['target_risk'] * 100:.0f}\\% & {s['coverage'] * 100:.1f}\\% & {s['referral_rate'] * 100:.1f}\\% & "
                  f"{s.get('retained_error', float('nan')) * 100:.2f}\\% & {s.get('referred_error_rate', float('nan')) * 100:.1f}\\% \\\\")
    sw += [r"\bottomrule", r"\end{tabular}"]
    (out / "referral.tex").write_text("\n".join(sw))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.3, 2.3))
        styles = {"patient": ("#1f5fa8", "-", "Patient-level"), "image": ("#c0392b", "--", "Image-level (leaky)")}
        for split, (c, ls, lab) in styles.items():
            g = next((k for k in sorted(R) if k.startswith(f"E1_cnmc_{split}_")), None)
            if g and "risk_coverage" in R[g]:
                rc = R[g]["risk_coverage"]
                ax.plot(rc["coverage"], [r * 100 for r in rc["risk"]], color=c, ls=ls, lw=1.6, label=lab)
        ax.set_xlabel("Coverage (fraction auto-reported)")
        ax.set_ylabel("Error on retained (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "risk_coverage.pdf")
    except ImportError:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="paper/tables")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = {f.name: json.load(open(f)) for f in Path(a.results).glob("*.json")
         if not f.name.endswith(".calibration.json")}
    table_leakage(R, out); table_external(R, out); table_uncertainty(R, out)
    print("wrote tables to", out)


if __name__ == "__main__":
    main()
