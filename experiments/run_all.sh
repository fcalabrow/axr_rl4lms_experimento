#!/bin/bash
# Corre todos los experimentos en orden de prioridad. Ejecutar desde experiments/
set -e
export PYTHONPATH=$PYTHONPATH:$(pwd)/../rl4lms_src
T=../rl4lms_src/scripts/training/train_text_generation.py
R=results
run() { python $T --config_path configs/$1.yml --experiment_name $1 --project_name imdb --base_path_to_store_results $R; }
run ppo_kl0.1
run ppo_kl0
python zero_shot_eval.py --out $R/imdb/zero_shot
run supervised
run ppo_on_supervised
run nlpo_on_supervised
# opcional: run ppo_kl0_lr5e-6
python plot_results.py --root $R/imdb
