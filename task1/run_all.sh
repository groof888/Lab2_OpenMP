#!/bin/bash

set -e

TASK_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$TASK_DIR/.." && pwd)"

cd "$TASK_DIR"

if [ ! -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    echo "Ошибка: виртуальное окружение .venv не найдено."
    exit 1
fi

source "$PROJECT_DIR/.venv/bin/activate"

echo ""
echo "ШАГ 1. Запуск экспериментов..."

./run_experiments.sh


python plot_results.py
