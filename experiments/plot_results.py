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
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for r, label in runs.items():
    c = curve(r)
    if not c: continue
    ep, ms = c
    for ax, sub, t in zip(axs, ["learned_automodel", "perplexity", "distinct-2"], ["Sentimiento (reward)", "Perplejidad", "Diversidad"]):
        k = next((k for k in ms[0] if sub in k.lower() and "nopunct" not in k), None)
        if k: ax.plot(ep, [m[k] for m in ms], label=label); ax.set_title(t); ax.set_xlabel("iteracion")
axs[0].legend(); plt.tight_layout()
os.makedirs("figures", exist_ok=True); plt.savefig("figures/reward_hacking.png", dpi=150)

# Tabla zero-shot / supervised / PPO / NLPO (ultimo eval)
print("| modelo | metricas |\n|---|---|")
for r in ["zero_shot", "supervised", "ppo_on_supervised", "nlpo_on_supervised", "ppo_kl0.1", "ppo_kl0"]:
    f = f"{a.root}/{r}/metrics.json"
    if os.path.exists(f): print(f"| {r} | {json.load(open(f))} |"); continue
    c = curve(r)
    if c: print(f"| {r} | {c[1][-1]} |")
