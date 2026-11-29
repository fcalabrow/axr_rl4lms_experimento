"""Genera los configs de los experimentos a partir de los configs oficiales de RL4LMs (IMDB)."""
import copy, os, yaml

SRC = "../rl4lms_src/scripts/training/task_configs/imdb_text_continuation"
OUT = "configs"
load = lambda n: yaml.safe_load(open(f"{SRC}/{n}.yml"))

def save(name, cfg):
    yaml.safe_dump(cfg, open(f"{OUT}/{name}.yml", "w"), sort_keys=False)

def tweak_eval(cfg, n_iters=30, every=5):
    te = cfg["train_evaluation"]
    te["n_iters"], te["eval_every"], te["save_every"] = n_iters, every, 15
    cfg["alg"]["args"]["batch_size"] = 16
    cfg["alg"]["args"]["n_steps"] = 64
    cfg["alg"]["args"]["n_epochs"] = 2
    te["max_eval_samples"] = 256  # evaluar solo 512 prompts de val/test (el set completo son 5000 y es muy lento)

# Experimento 1: reward hacking (PPO, mismo modelo y datos; solo cambia el KL)
ppo = load("gpt2_ppo")
tweak_eval(ppo)
for name, coeff in [("ppo_kl0.1", 0.1), ("ppo_kl0", 0.0)]:
    c = copy.deepcopy(ppo)
    c["alg"]["kl_div"]["coeff"] = coeff
    save(name, c)
# Variante con LR mayor para acelerar el hacking si no aparece en pocas iteraciones
c = copy.deepcopy(ppo)
c["alg"]["kl_div"]["coeff"] = 0.0
c["alg"]["args"]["learning_rate"] = 5e-6
save("ppo_kl0_lr5e-6", c)

# Experimento 2: zero-shot vs supervised vs supervised+NLPO / PPO
sup = load("gpt2_supervised")
sup["alg"]["training_args"]["report_to"] = "none"
sup["alg"]["training_args"]["num_train_epochs"] = 3
sup["train_evaluation"]["max_eval_samples"] = 256
save("supervised", sup)
for n in ["gpt2_nlpo_on_supervised", "gpt2_ppo_on_supervised"]:
    c = load(n)
    tweak_eval(c)
    save(n.replace("gpt2_", ""), c)
# Zero-shot: GPT-2 sin entrenar, se evalua con el mismo pipeline (ver zero_shot_eval.py)
