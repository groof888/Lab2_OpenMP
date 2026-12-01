
#!/bin/bash

set -e

cd "$(dirname "$0")"

POINTS=(100000 500000 1000000 5000000 10000000)
THREADS=(1 2 4 8)
REPETITIONS=3

mkdir -p results

CSV="results/results.csv"

LIBOMP_PREFIX="$(brew --prefix libomp)"
clang++ -O2 -std=c++17 -Xpreprocessor -fopenmp \
-I"$LIBOMP_PREFIX/include" \
task1.cpp \
-L"$LIBOMP_PREFIX/lib" \
-Wl,-rpath,"$LIBOMP_PREFIX/lib" \
-lomp -o task1_program


TOTAL=$((${#POINTS[@]} * ${#THREADS[@]} * REPETITIONS))
CURRENT=0

for N in "${POINTS[@]}"; do

    for T in "${THREADS[@]}"; do

        echo ""
        echo "Количество точек: $N | Потоки: $T"

        for REP in $(seq 1 "$REPETITIONS"); do

            CURRENT=$((CURRENT + 1))

            RESULT=$(./task1_program "$N" "$T" "$REP")

        done

    done

done

echo "Результаты сохранены в $CSV"
echo "Всего измерений: $TOTAL"
