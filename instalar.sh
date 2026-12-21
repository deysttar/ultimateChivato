#!/usr/bin/env bash
# Linux / macOS: instala la web en .venv y la arranca (./instalar.sh && ./iniciar.sh)
set -e; cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-web.txt
echo "Listo. Arranca con ./iniciar.sh"
