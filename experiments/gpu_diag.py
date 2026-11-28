"""Diagnostico rapido (~1 min): GPU, torch del venv y generacion de GPT-2, con tiempos y RAM.
Correr con el python del venv:  /content/venv/bin/python gpu_diag.py
"""
import os, time, resource, sys
import torch

def ram_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024

def step(name, f):
    t = time.time(); out = f(); torch.cuda.synchronize() if torch.cuda.is_available() else None
    print(f"[{time.time()-t:6.1f}s | RAM max {ram_mb()} MB] {name}", flush=True); return out

print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda)
print("cuda disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "| arch con kernels:", torch.cuda.get_arch_list())
dev = "cuda" if torch.cuda.is_available() else "cpu"

x = torch.randn(2048, 2048, device=dev)
step("matmul (1a llamada)", lambda: (x @ x).sum().item())
step("softmax (1a llamada)", lambda: torch.softmax(x, -1).sum().item())

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2", padding_side="left"); tok.pad_token = tok.eos_token
model = step("cargar gpt2", lambda: AutoModelForCausalLM.from_pretrained("gpt2"))
prompts = ["This movie was"] * 16
enc = tok(prompts, return_tensors="pt", padding="max_length", max_length=64)

def gen(m, d):
    with torch.no_grad():
        return m.generate(input_ids=enc.input_ids.to(d), attention_mask=enc.attention_mask.to(d), do_sample=True,
                          max_new_tokens=48, min_length=64 + 48, return_dict_in_generate=True, output_scores=True,
                          pad_token_id=tok.eos_token_id)

m1 = model.to(dev)
step("generar 48 tokens x 16 prompts (modelo normal)", lambda: gen(m1, dev))
step("generar de nuevo (ya compilado/caliente)", lambda: gen(m1, dev))

if dev == "cuda":
    m2 = AutoModelForCausalLM.from_pretrained("gpt2")
    step("parallelize() (como usa RL4LMs con apply_model_parallel)", lambda: m2.parallelize())
    step("generar 48 tokens (modelo paralelizado)", lambda: gen(m2, m2.transformer.first_device))
print("OK")
