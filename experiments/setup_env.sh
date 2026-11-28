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
# datasets 2.5.1 ya no resuelve "imdb" (ahora es stanfordnlp/imdb) -> datasets 2.14 + fix en el pool (ya aplicado en rl4lms_src)
$P -m pip install -q "datasets==2.14.7" "huggingface_hub<0.24" "pyarrow<15" "numpy==1.21.6" "transformers==4.18.0" "tokenizers<0.13"
# transformers 4.18 no soporta el redirect relativo (Location: /api/resolve-cache/...) del Hub actual -> parche
HUB=$($P -c "import transformers.utils.hub as h; print(h.__file__)")
$P - "$HUB" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
old='                url_to_download = r.headers["Location"]\n'
new=old+'                if url_to_download.startswith("/"):\n                    url_to_download = "https://huggingface.co" + url_to_download\n'
if 'startswith("/")' not in s: open(p,"w").write(s.replace(old,new,1)); print("hub.py parcheado")
PY
$P -m pip install -q --no-deps -e "$SRC"
$P -m spacy download en_core_web_sm -q || true
$P -c "import rl4lms.envs.text_generation.registry; print('RL4LMs import OK')"
