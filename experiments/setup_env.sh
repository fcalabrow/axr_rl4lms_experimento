#!/bin/bash
# Instala RL4LMs en un venv Python 3.9 (probado en Linux CPU; en Colab usar con GPU).
# Uso: bash setup_env.sh [ruta_venv]   (por defecto /content/venv o ./venv)
set -e
VENV=${1:-$([ -d /content ] && echo /content/venv || echo ./venv)}
SRC="$(cd "$(dirname "$0")/../rl4lms_src" && pwd)"
pip -q install uv
uv venv --python 3.9 --clear "$VENV"
P="$VENV/bin/python"
# pip viejo + setuptools/wheel viejos: gym==0.21 y bert-score==0.3.11 tienen metadata invalida
# que uv y los pip/wheel nuevos rechazan.
uv pip install --python $P -q "pip==23.3.2" "setuptools==65.5.0" "wheel==0.37.1"
$P -m pip install -q --no-build-isolation gym==0.21.0
# requirements sin los paquetes problematicos (BLEURT no se usa en IMDB)
grep -v -i "^gym\|bert-score\|^BLEURT\|gem-metrics" "$SRC/requirements.txt" > /tmp/req.txt
$P -m pip install -q -r /tmp/req.txt pyyaml
$P -m pip install -q --no-deps bert-score==0.3.11 \
  "git+https://github.com/GEM-benchmark/GEM-metrics.git@431a8174bd6b3637e8d6118bfad2983e39e99733"
$P -m pip install -q diskcache logzero pycountry sacremoses "repro==0.1.4"
# fijar versiones que quedan incompatibles con las libs de 2022
$P -m pip install -q "numpy==1.21.6" "matplotlib<3.6" "protobuf==3.20.3" "pyarrow<15"
$P -m pip install -q --no-deps -e "$SRC"
$P -m spacy download en_core_web_sm -q || true
$P -c "import rl4lms.envs.text_generation.registry; print('RL4LMs import OK')"
