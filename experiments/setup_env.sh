#!/bin/bash
# Entorno para Colab/servidor con GPU. Python 3.9/3.10 recomendado (RL4LMs es de 2022).
set -e
cd "$(dirname "$0")/../rl4lms_src"
pip install -e .
python -m spacy download en_core_web_sm
pip install matplotlib pyyaml
