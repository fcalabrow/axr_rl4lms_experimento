"""Evalua GPT-2 sin entrenar (zero-shot) sobre prompts de IMDB con las mismas metricas
(sentimiento, perplejidad, diversidad) que usan los configs de RL4LMs.
Uso: python zero_shot_eval.py --out results/imdb/zero_shot [--n 256]
"""
import argparse, json, os
import torch
from rl4lms.data_pools.text_generation_pool import Sample
from rl4lms.envs.text_generation.registry import DataPoolRegistry, MetricRegistry
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--model", default="gpt2")
p.add_argument("--n", type=int, default=256)
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model, padding_side="left", truncation_side="left")
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model).to("cuda" if torch.cuda.is_available() else "cpu")

# mismo split "val" que usan los configs de entrenamiento para evaluar
pool = DataPoolRegistry.get("imdb", {"split": "val", "seed": 42})
samples = [pool[i][0] for i in range(a.n)]
prompts = [s.prompt_or_input_text for s in samples]

gens = []
for i in range(0, len(prompts), 32):
    enc = tok(prompts[i:i+32], return_tensors="pt", padding=True, truncation=True, max_length=64).to(model.device)
    out = model.generate(**enc, do_sample=True, min_length=enc.input_ids.shape[1] + 48,
                         max_new_tokens=48, pad_token_id=tok.eos_token_id)
    gens += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)

metric_cfgs = [
    ("learned_reward", {"model_name": "lvwerra/distilbert-imdb", "label_ix": 1, "batch_size": 100}),
    ("causal_perplexity", {"tokenizer_id": "gpt2", "stride": 512, "model_type": "causal"}),
    ("diversity", {}),
]
res = {}
for mid, args in metric_cfgs:
    m = MetricRegistry.get(mid, args)
    out = m.compute(prompts, gens, [s_.references for s_ in samples], [{}] * len(gens), model, "val")
    # cada metrica devuelve {nombre: (valores_por_muestra, valor_corpus)}
    res.update({k: (v[1] if isinstance(v, tuple) else v) for k, v in out.items()})
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=2, default=float)
json.dump([{"prompt": p_, "gen": g} for p_, g in zip(prompts, gens)], open(f"{a.out}/generations.json", "w"), indent=1)
print(res)
