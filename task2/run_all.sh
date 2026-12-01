
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")"

PROJECT_DIR="$(cd .. && pwd)"
source "$PROJECT_DIR/.venv/bin/activate"

POINTS=(100000 250000 500000 1000000 2000000)
THREADS=(1 2 4 8)
REPETITIONS=(1 2 3)

VISUALIZATION_N=1000000

mkdir -p data results graphs

TMP_HULL="results/.current_hull.tmp"
META_FILE="results/.meta.tmp"
REFERENCE="results/.hull_reference.tmp"
VIS_HULL="results/.hull_visualization.tmp"
CSV="results/results.csv"

cleanup() {
    rm -f "$TMP_HULL" "$META_FILE" "$REFERENCE" "$VIS_HULL"
}

trap cleanup EXIT

# Удаляем результаты старых версий.
rm -f results/hull_*.txt results/hull_visualization.txt

python -c "import numpy, pandas, matplotlib"


LIBOMP_PREFIX="$(brew --prefix libomp)"

clang++ -O2 -std=c++17 -Xpreprocessor -fopenmp \
    -I"$LIBOMP_PREFIX/include" \
    task2.cpp \
    -L"$LIBOMP_PREFIX/lib" \
    -Wl,-rpath,"$LIBOMP_PREFIX/lib" \
    -lomp -o task2_program


python generate_data.py

echo "N,requested_threads,actual_threads,execution_time,hull_vertices,repetition" > "$CSV"

TOTAL=$((${#POINTS[@]} * ${#THREADS[@]} * ${#REPETITIONS[@]}))
CURRENT=0


for N in "${POINTS[@]}"; do

    INPUT="data/points_${N}.txt"

    if [[ ! -f "$INPUT" ]]; then
        echo "ОШИБКА: не найден файл $INPUT"
        exit 1
    fi

    rm -f "$REFERENCE"

    for T in "${THREADS[@]}"; do

        for REP in "${REPETITIONS[@]}"; do

            CURRENT=$((CURRENT + 1))


            if ! ./task2_program "$T" \
                < "$INPUT" \
                > "$TMP_HULL" \
                2> "$META_FILE"; then

                echo "Ошибка выполнения программы:"
                cat "$META_FILE"
                exit 1
            fi

            if [[ ! -s "$TMP_HULL" || ! -s "$META_FILE" ]]; then
                echo "ОШИБКА: программа не вернула результат."
                exit 1
            fi

            if [[ "$(awk -F',' '{print NF}' "$META_FILE")" -ne 3 ]]; then
                echo "ОШИБКА: неправильный формат метаданных."
                cat "$META_FILE"
                exit 1
            fi

            IFS=',' read -r ELAPSED ACTUAL HULL_COUNT < "$META_FILE"

            if [[ ! "$ACTUAL" =~ ^[0-9]+$ ]] ||
               [[ ! "$HULL_COUNT" =~ ^[0-9]+$ ]] ||
               [[ ! "$ELAPSED" =~ ^[0-9]+([.][0-9]+)?$ ]]; then

                echo "ОШИБКА: некорректные метаданные."
                cat "$META_FILE"
                exit 1
            fi

            if [[ "$ACTUAL" -ne "$T" ]]; then
                echo "ОШИБКА: фактическое количество потоков не совпадает."
                exit 1
            fi

            HULL_LINES=$(wc -l < "$TMP_HULL" | tr -d '[:space:]')

            if [[ "$HULL_LINES" -ne $((HULL_COUNT + 1)) ]]; then
                echo "ОШИБКА: неправильное количество вершин."
                exit 1
            fi

            # Сохраняем эталон только во временный файл.
            if [[ "$T" -eq 1 && "$REP" -eq 1 ]]; then

                cp "$TMP_HULL" "$REFERENCE"

                if [[ "$N" -eq "$VISUALIZATION_N" ]]; then
                    cp "$TMP_HULL" "$VIS_HULL"
                fi

            elif ! cmp -s "$TMP_HULL" "$REFERENCE"; then

                echo "ОШИБКА: результаты построения оболочки различаются."
                echo "N=$N, потоки=$T, повторение=$REP"
                exit 1

            fi

            echo "$N,$T,$ACTUAL,$ELAPSED,$HULL_COUNT,$REP" >> "$CSV"

            echo "Время: $ELAPSED с | Вершин: $HULL_COUNT"

        done

    done

    rm -f "$REFERENCE"

done

ACTUAL_ROWS=$(($(wc -l < "$CSV") - 1))

if [[ "$ACTUAL_ROWS" -ne "$TOTAL" ]]; then
    echo "ОШИБКА: записано $ACTUAL_ROWS из $TOTAL измерений."
    exit 1
fi

if [[ ! -s "$VIS_HULL" ]]; then
    echo "ОШИБКА: не сохранена оболочка для визуализации."
    exit 1
fi


python plot_results.py


python visualize_hull.py



echo "Экспериментов: $ACTUAL_ROWS"
echo "Результаты: results/results.csv"
echo "Графики: graphs/"
