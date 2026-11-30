"""Genera curvas (reward/perplejidad/diversidad vs iteracion) y tablas a partir de results/.
Uso: python plot_results.py --root results/imdb
"""
import argparse, glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(); p.add_argument("--root", default="results/imdb"); a = p.parse_args()

def curve(run):
    f = f"{a.root}/{run}/val_split_metrics.jsonl"
    if not os.path.exists(f): return None
    rows = [json.loads(l) for l in open(f)]
    return [r["epoch"] for r in rows], [r["metrics"] for r in rows]

def find(metrics, sub):
    return next((k for k in metrics[0] if sub in k and "mean" not in k.split("/")[-1][:0]), None)

runs = {"ppo_kl0.1": "PPO KL=0.1", "ppo_kl0": "PPO sin KL", "ppo_kl0_lr5e-6": "PPO sin KL (lr 5e-6)"}
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for r, label in runs.items():
    c = curve(r)
    if not c: continue
    ep, ms = c
    for ax, sub, t in zip(axs, ["learned_automodel", "perplexity"], ["Sentimiento (reward)", "Perplejidad"]):
        k = next((k for k in ms[0] if sub in k.lower() and "nopunct" not in k), None)
        if k: ax.plot(ep, [m[k] for m in ms], label=label); ax.set_title(t); ax.set_xlabel("iteracion"); ax.grid(alpha=0.3)
axs[0].legend(); plt.tight_layout()
os.makedirs("figures", exist_ok=True); plt.savefig("figures/reward_hacking.png", dpi=150)

def final_metrics(run):
    f = f"{a.root}/{run}/metrics.json"
    if os.path.exists(f): return json.load(open(f))
    c = curve(run)
    return c[1][-1] if c else None

# Plot 2: comparacion de metodos (zero-shot / supervised / PPO / NLPO)
exp2 = [
    ("zero_shot", "Zero-shot"),
    ("supervised", "Supervised"),
    ("ppo_on_supervised", "PPO\n(on Sup.)"),
    ("nlpo_on_supervised", "NLPO\n(on Sup.)"),
]
ms2 = [(label, final_metrics(r)) for r, label in exp2]
ms2 = [(label, m) for label, m in ms2 if m is not None]
if ms2:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#7f8c8d", "#3498db", "#e67e22", "#2ecc71"][:len(ms2)]
    labels = [label for label, _ in ms2]
    for ax, sub, t, fmt in zip(
        axs,
        ["learned_automodel", "perplexity"],
        ["Sentimiento (reward)", "Perplejidad"],
        [".3f", ".1f"],
    ):
        vals = [next((m[k] for k in m if sub in k.lower() and "nopunct" not in k), 0.0) for _, m in ms2]
        bars = ax.bar(labels, vals, color=colors)
        ax.set_title(t)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(vals) * 1.15)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:{fmt}}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig("figures/methods_comparison.png", dpi=150)

# Tabla zero-shot / supervised / PPO / NLPO (ultimo eval)
print("| modelo | metricas |\n|---|---|")
for r in ["zero_shot", "supervised", "ppo_on_supervised", "nlpo_on_supervised", "ppo_kl0.1", "ppo_kl0"]:
    m = final_metrics(r)
    if m: print(f"| {r} | {m} |")
