import csv
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, pstdev

BASE_DIR = Path(__file__).resolve().parent
COMPILER = "clang++"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
RESULTS_FILE = RESULTS_DIR / "results.csv"
AVERAGE_FILE = RESULTS_DIR / "results_average.csv"

GRID_SIZES = [50, 100, 150, 200]
THREADS = [1, 2, 4, 8]
BLOCK_SIZES = [4, 8, 16]
REPEATS = 3
TIMEOUT_SECONDS = 1500

COMPILE_COMMAND = [
    COMPILER, "-std=c++17", "-O2",
    "-Xpreprocessor", "-fopenmp",
    "-I/opt/homebrew/opt/libomp/include",
    "-L/opt/homebrew/opt/libomp/lib",
    "-Wl,-rpath,/opt/homebrew/opt/libomp/lib",
    str(BASE_DIR / "main.cpp"), "-lomp",
    "-o", str(BASE_DIR / "task3")
]

RAW_FIELDS = [
    "method", "grid_size", "threads", "block_size", "iterations",
    "time", "max_temperature", "max_abs_difference", "repeat"
]


def compile_program():
    result = subprocess.run(COMPILE_COMMAND, capture_output=True, text=True, cwd=BASE_DIR)
    if result.returncode != 0:
        print("Compilation failed!\n", result.stderr)
        sys.exit(1)
    if result.stderr.strip():
        print(result.stderr)
    print("Compilation successful!")


def run_experiment(method, grid_size, threads, block_size, repeat):
    command = [str(BASE_DIR / "task3"), method, str(grid_size), str(threads)]
    if method == "blocked":
        command.append(str(block_size))

    print(
        f"\nMethod: {method} | Grid: {grid_size} | Threads: {threads} | "
        f"Block: {block_size} | Repeat: {repeat}/{REPEATS}"
    )
    result = subprocess.run(
        command, capture_output=True, text=True, cwd=BASE_DIR,
        timeout=TIMEOUT_SECONDS
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"C++ run failed: {method}, N={grid_size}, threads={threads}")

    match = re.search(
        r"RESULT,(\w+),(\d+),(\d+),(\d+),(\d+),"
        r"([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+)",
        result.stdout
    )
    if not match:
        print(result.stdout)
        raise RuntimeError("Строка RESULT не найдена или имеет неверный формат")

    method_out, n, thread_count, block, iterations, elapsed, max_temp, max_diff = match.groups()
    return {
        "method": method_out,
        "grid_size": int(n),
        "threads": int(thread_count),
        "block_size": int(block),
        "iterations": int(iterations),
        "time": float(elapsed),
        "max_temperature": float(max_temp),
        "max_abs_difference": float(max_diff),
        "repeat": repeat,
    }


def save_raw_results(results):
    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def calculate_averages(results):
    grouped = defaultdict(list)
    for item in results:
        key = (item["method"], item["grid_size"], item["threads"], item["block_size"])
        grouped[key].append(item)

    sequential_times = {}
    for (method, grid, _threads, _block), items in grouped.items():
        if method == "sequential":
            sequential_times[grid] = mean(x["time"] for x in items)

    averages = []
    for (method, grid, threads, block), items in grouped.items():
        avg_time = mean(x["time"] for x in items)
        baseline = sequential_times.get(grid)
        speedup = baseline / avg_time if baseline is not None and avg_time > 0 else 0.0
        efficiency = speedup / threads * 100.0 if threads else 0.0
        averages.append({
            "method": method,
            "grid_size": grid,
            "threads": threads,
            "block_size": block,
            "avg_iterations": mean(x["iterations"] for x in items),
            "avg_time": avg_time,
            "stddev_time": pstdev(x["time"] for x in items),
            "max_temperature": mean(x["max_temperature"] for x in items),
            "max_abs_difference": max(x["max_abs_difference"] for x in items),
            "speedup": speedup,
            "efficiency_percent": efficiency,
        })

    averages.sort(key=lambda x: (x["grid_size"], x["method"], x["threads"], x["block_size"]))
    fields = [
        "method", "grid_size", "threads", "block_size", "avg_iterations",
        "avg_time", "stddev_time", "max_temperature", "max_abs_difference",
        "speedup", "efficiency_percent"
    ]
    with AVERAGE_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(averages)


def main():
    compile_program()
    results = []
    total_runs = len(GRID_SIZES) * (1 + len(THREADS) + len(THREADS) * len(BLOCK_SIZES)) * REPEATS
    current = 0
    print(f"\n========== EXPERIMENTS STARTED: {total_runs} RUNS ==========")

    for grid in GRID_SIZES:
        for repeat in range(1, REPEATS + 1):
            current += 1
            print(f"\nExperiment {current}/{total_runs}")
            results.append(run_experiment("sequential", grid, 1, 0, repeat))
            save_raw_results(results)

        for threads in THREADS:
            for repeat in range(1, REPEATS + 1):
                current += 1
                print(f"\nExperiment {current}/{total_runs}")
                results.append(run_experiment("wavefront", grid, threads, 0, repeat))
                save_raw_results(results)

        for block in BLOCK_SIZES:
            for threads in THREADS:
                for repeat in range(1, REPEATS + 1):
                    current += 1
                    print(f"\nExperiment {current}/{total_runs}")
                    results.append(run_experiment("blocked", grid, threads, block, repeat))
                    save_raw_results(results)

    calculate_averages(results)
    print("\ COMPLETED ")
    print(f"Completed runs: {len(results)}")
    print(f"Raw results: {RESULTS_FILE}")
    print(f"Average results: {AVERAGE_FILE}")


if __name__ == "__main__":
    main()
