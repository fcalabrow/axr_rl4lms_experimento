# Experimentos RL4LMs (IMDB, GPT-2 small)

Código original de RL4LMs en `../rl4lms_src` (allenai/RL4LMs, sin modificar).

## Experimentos
1. **Reward hacking**: PPO con KL 0.1 vs KL 0 (`ppo_kl0.1`, `ppo_kl0`, opcional `ppo_kl0_lr5e-6`).
2. **Zero-shot vs supervised vs supervised+RL**: `zero_shot_eval.py`, `supervised`, `ppo_on_supervised`, `nlpo_on_supervised`.

## Uso (requiere GPU)
```
bash setup_env.sh
python make_configs.py   # regenera configs/ (opcional)
bash run_all.sh
```
Salidas: `results/imdb/<run>/` (metricas por iteracion, predicciones por epoca) y `figures/reward_hacking.png`.
Para el informe, mirar las predicciones `epoch_*_val_split_predictions.json` de `ppo_kl0` para ejemplos de texto degenerado.
