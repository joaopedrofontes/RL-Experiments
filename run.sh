#!/bin/bash

VENV_DIR="./venv"

if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "Erro"
    exit 1
fi

python3 -m experiments.run_experiments

deactivate
echo "Execução finalizada."
