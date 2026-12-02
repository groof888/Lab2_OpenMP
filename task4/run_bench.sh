$ErrorActionPrefere#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$TASK_DIR"

mkdir -p results
CSV="results/results.csv"
rm -f "$CSV"

echo ""
echo "ШАГ 1. Компиляция программы (g++ + OpenMP)..."
g++ -O3 -std=c++17 -fopenmp task.cpp -lm -o task

echo ""
echo "ШАГ 2А. Исследование масштабируемости и сходимости по N и потокам..."
S0=100
K=100
R=0.05
DELTA=0
SIGMA=0.2
T=1

ITERATIONS=(1000 10000 100000 1000000 10000000 50000000)
THREADS=(1 2 4 8)
REPETITIONS=3

TOTAL=$(( ${#ITERATIONS[@]} * ${#THREADS[@]} * REPETITIONS ))
CURRENT=0

for N in "${ITERATIONS[@]}"; do
    for TH in "${THREADS[@]}"; do
        echo ""
        echo "N = $N | Потоки = $TH"
        for ((REP=1; REP<=REPETITIONS; REP++)); do
            CURRENT=$((CURRENT + 1))
            ./task "$S0" "$K" "$R" "$DELTA" "$SIGMA" "$T" "$N" "$TH" "$REP"
            echo "Эксперимент $CURRENT из $TOTAL завершён."
        done
    done
done

echo ""
echo "ШАГ 2Б. Исследование зависимости от входных данных (K и sigma)..."
N_SENS=1000000
TH_SENS=4
for TEST_K in 80 100 120; do
    for TEST_SIGMA in 0.1 0.2 0.4; do
        if [[ "$TEST_K" == "$K" && "$TEST_SIGMA" == "$SIGMA" ]]; then
            continue
        fi
        echo "K = $TEST_K | sigma = $TEST_SIGMA | N = $N_SENS"
        ./task "$S0" "$TEST_K" "$R" "$DELTA" "$TEST_SIGMA" "$T" "$N_SENS" "$TH_SENS" 1
    done
done

echo ""
echo "Эксперименты завершены. Данные сохранены в $CSV"

if command -v python3 >/dev/null 2>&1 && [[ -f "analyze.py" ]]; then
    echo ""
    echo "ШАГ 3. Построение сводных таблиц и графиков..."
    python3 analyze.py
fi