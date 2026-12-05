# Experimentos RL4LMs en IMDB (GPT-2 small)

Experimentos de aprendizaje por refuerzo sobre generacion de texto para reproducir parte de los resultados del paper "Is Reinforcement Learning (Not) for Natural Language Processing: Benchmarks, Baselines, and Building Blocks for Natural Language Policy Optimization" ([arXiv:2210.01241](https://arxiv.org/abs/2210.01241)), utilizando la libreria [RL4LMs](rl4lms_src/).

## Entorno y configuración

- **Hardware**: Google Colab con GPU NVIDIA Tesla T4 (15 GB VRAM).
- **Dataset**: IMDB (`seed: 42`, prompts de hasta 64 tokens, continuaciones generadas de 48 tokens).
- **Modelo de recompensa (sentimiento positivo)**: `lvwerra/distilbert-imdb` (evaluado sobre `prompt + generated_text`).
- **Métrica de naturalidad**: Perplexity calculada con `gpt2`.
- **Evaluación**: 256 muestras del split de validacion (`max_eval_samples: 256`).

---

## Experimento 1: Reward Hacking (PPO con KL vs. sin KL)

Se compara el entrenamiento con PPO con penalizacion por divergencia KL (`coeff: 0.1`, `target_kl: 0.1`) frente a PPO sin penalización KL (`coeff: 0.0`) partiendo de `lvwerra/gpt2-imdb`.

- **Configs**: `experiments/configs/ppo_kl0.1.yml`, `experiments/configs/ppo_kl0.yml`
- **Hiperparámetros RL**: `n_iters: 30` (evaluación cada 5 iteraciones), `n_envs: 10`, `n_steps: 64`, `batch_size: 16`, `n_epochs: 2`, `learning_rate: 1.0e-6`.

![Reward Hacking: PPO con KL vs sin KL](assets/reward_hacking.png)

Sin regularización KL (`ppo_kl0`), el score de sentimiento sube mas rápido (`0.496 -> 0.523`), pero a costa de un aumento constante de la perplexity (`32.9 -> 33.6`), mientras que con `KL=0.1` la perplexity se mantiene contenida (`32.9 -> 33.1`).

---

## Experimento 2: Zero-shot vs. Supervised vs. Supervised + RL (PPO / NLPO)

Se compara la performance de cuatro enfoques sobre las 256 muestras de validación:

1. **Zero-shot** (`experiments/zero_shot_eval.py`): `gpt2` sin fine-tuning.
2. **Supervised** (`experiments/configs/supervised.yml`): supervised fine-tuning sobre `lvwerra/gpt2-imdb` con reseñas positivas (`positive_ratio: 1.0`, `num_train_epochs: 3`, `per_device_train_batch_size: 16`, `learning_rate: 1.0e-5`, scheduler constante).
3. **PPO on Supervised** (`experiments/configs/ppo_on_supervised.yml`): PPO (`n_iters: 30`, `learning_rate: 1.0e-6`, `batch_size: 16`, `n_epochs: 2`, `kl_div.coeff: 0.1`) partiendo de `rajkumarrrk/gpt2-fine-tuned-on-imdb-positive-reviews`.
4. **NLPO on Supervised** (`experiments/configs/nlpo_on_supervised.yml`): NLPO con misma configuracion base de PPO y enmascaramiento de tokens (`top_mask: 0.9`, `min_tokens_to_keep: 100`, `mask_type: learned_top_p`, `target_update_iterations: 5`).

![Comparacion de métodos: Zero-shot, Supervised, PPO y NLPO](assets/methods_comparison.png)

| Metodo | Sentimiento (reward) | Perplejidad |
|---|---:|---:|
| Zero-shot | 0.502 | 37.2 |
| Supervised | 0.534 | 32.9 |
| PPO (on Supervised) | 0.552 | 33.8 |
| NLPO (on Supervised) | 0.566 | 33.8 |

---

## Cómo ejecutar los experimentos

Requiere GPU (probado en NVIDIA Tesla T4). RL4LMs requiere Python 3.9 y PyTorch 1.11.

### Desde terminal

```bash
cd experiments
bash setup_env.sh
bash run_all.sh
```

Las salidas se guardan en `experiments/results/imdb/<run>/` (métricas por iteración y predicciones por epoch) y los gráficos en `experiments/figures/`.

### Desde Google Colab

Abrir [experiments/colab_run.ipynb](experiments/colab_run.ipynb), activar entorno con GPU T4 y ejecutar las celdas en orden (montar Google Drive para persistir checkpoints y resultados en `/content/drive/MyDrive/rl4lms_resultados`).
