#!/usr/bin/env bash
set -e; cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./instalar.sh
echo "Vigía en http://localhost:8600 (Ctrl+C para parar)"
exec .venv/bin/python web/servidor.py "$@"
