
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
RAW_FILE = RESULTS_DIR / "results.csv"
AVERAGE_FILE = RESULTS_DIR / "results_average.csv"

REPORT_DIR = RESULTS_DIR / "report"
GRAPHS_DIR = REPORT_DIR / "graphs"
TABLES_DIR = REPORT_DIR / "tables"

METHODS = ["sequential", "wavefront", "blocked"]

METHOD_NAMES = {
    "sequential": "Последовательный метод",
    "wavefront": "Волновой метод",
    "blocked": "Блочный волновой метод"
}

GRID_SIZES = [50, 100, 150, 200]
THREADS = [1, 2, 4, 8]
BLOCK_SIZES = [4, 8, 16]

CORRECTNESS_TOLERANCE = 1e-6


plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False



def create_directories():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Файл не найден: {RAW_FILE}")

    if not AVERAGE_FILE.exists():
        raise FileNotFoundError(f"Файл не найден: {AVERAGE_FILE}")

    raw = pd.read_csv(RAW_FILE)
    avg = pd.read_csv(AVERAGE_FILE)

    required_raw = {
        "method", "grid_size", "threads", "block_size",
        "iterations", "time", "max_temperature",
        "max_abs_difference", "repeat"
    }

    required_avg = {
        "method", "grid_size", "threads", "block_size",
        "avg_iterations", "avg_time", "stddev_time",
        "max_temperature", "max_abs_difference",
        "speedup", "efficiency_percent"
    }

    if not required_raw.issubset(raw.columns):
        raise ValueError(
            f"В results.csv отсутствуют столбцы: "
            f"{required_raw - set(raw.columns)}"
        )

    if not required_avg.issubset(avg.columns):
        raise ValueError(
            f"В results_average.csv отсутствуют столбцы: "
            f"{required_avg - set(avg.columns)}"
        )

    return raw, avg



def check_completeness(raw):
    print("\n========== ПРОВЕРКА ЭКСПЕРИМЕНТА ==========")

    expected = []

    for grid in GRID_SIZES:
        for repeat in range(1, 4):
            expected.append(
                ("sequential", grid, 1, 0, repeat)
            )

        for threads in THREADS:
            for repeat in range(1, 4):
                expected.append(
                    ("wavefront", grid, threads, 0, repeat)
                )

        for block in BLOCK_SIZES:
            for threads in THREADS:
                for repeat in range(1, 4):
                    expected.append(
                        ("blocked", grid, threads, block, repeat)
                    )

    actual = set(
        zip(
            raw["method"],
            raw["grid_size"],
            raw["threads"],
            raw["block_size"],
            raw["repeat"]
        )
    )

    missing = [item for item in expected if item not in actual]

    print(f"Ожидаемое количество запусков: {len(expected)}")
    print(f"Фактическое количество записей: {len(raw)}")
    print(f"Отсутствующие конфигурации: {len(missing)}")

    if missing:
        print("\nНекоторые отсутствующие конфигурации:")
        for item in missing[:20]:
            print(item)

        print(
            "\nВНИМАНИЕ: эксперимент неполный. "
            "Графики будут построены по имеющимся данным."
        )
    else:
        print("Все конфигурации присутствуют.")

    if raw.duplicated(
        ["method", "grid_size", "threads", "block_size", "repeat"]
    ).any():
        print("ВНИМАНИЕ: обнаружены повторяющиеся записи.")

    return len(missing) == 0



def create_tables(raw, avg):

    sequential = avg[
        avg["method"] == "sequential"
    ].copy()

    sequential.to_csv(
        TABLES_DIR / "table_sequential.csv",
        index=False
    )

    wavefront = avg[
        avg["method"] == "wavefront"
    ].copy()

    wavefront.to_csv(
        TABLES_DIR / "table_wavefront.csv",
        index=False
    )

    blocked = avg[
        avg["method"] == "blocked"
    ].copy()

    blocked.to_csv(
        TABLES_DIR / "table_blocked.csv",
        index=False
    )

    comparison = avg[
        avg["threads"] == 1
    ].copy()

    comparison = comparison[
        ["method", "grid_size", "avg_time",
         "avg_iterations", "speedup"]
    ]

    comparison.to_csv(
        TABLES_DIR / "table_comparison.csv",
        index=False
    )

    correctness = avg[
        ["method", "grid_size", "threads",
         "block_size", "max_abs_difference"]
    ].copy()

    correctness["is_correct"] = (
        correctness["max_abs_difference"]
        <= CORRECTNESS_TOLERANCE
    )

    correctness.to_csv(
        TABLES_DIR / "table_correctness.csv",
        index=False
    )

    raw.to_csv(
        TABLES_DIR / "table_raw_runs.csv",
        index=False
    )

    print("\nТаблицы сохранены.")



def plot_execution_time(avg):

    data = avg[avg["threads"] == 1].copy()

    # Для корректного сравнения выбираем один размер блока
    # для блочного метода
    data = data[
        (data["method"] != "blocked") |
        (data["block_size"] == 16)
    ]

    plt.figure(figsize=(10, 6))

    for method in METHODS:
        subset = data[data["method"] == method]

        if not subset.empty:
            subset = subset.sort_values("grid_size")

            plt.plot(
                subset["grid_size"],
                subset["avg_time"],
                marker="o",
                label=METHOD_NAMES[method]
            )

    plt.xlabel("Размер сетки (N)")
    plt.ylabel("Среднее время выполнения (с)")
    plt.title("Зависимость времени выполнения от размера сетки")
    plt.yscale("log")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / "01_execution_time.png",
        dpi=300
    )

    plt.close()



def plot_time_by_threads(avg):

    for method in ["wavefront", "blocked"]:

        data = avg[avg["method"] == method]

        if data.empty:
            continue

        plt.figure(figsize=(10, 6))

        for grid in sorted(data["grid_size"].unique()):

            subset = data[
                data["grid_size"] == grid
            ]

            if method == "blocked":
                subset = subset[
                    subset["block_size"] == 16
                ]

            subset = subset.sort_values("threads")

            if not subset.empty:
                plt.plot(
                    subset["threads"],
                    subset["avg_time"],
                    marker="o",
                    label=f"N={grid}"
                )

        plt.xlabel("Количество потоков")
        plt.ylabel("Среднее время выполнения (с)")
        plt.title(
            f"{METHOD_NAMES[method]}: "
            "зависимость времени от количества потоков"
        )
        plt.xticks(THREADS)
        plt.grid(True)
        plt.legend(title="Размер сетки")

        plt.tight_layout()

        plt.savefig(
            GRAPHS_DIR / f"02_time_threads_{method}.png",
            dpi=300
        )

        plt.close()



def plot_speedup(avg):

    for method in ["wavefront", "blocked"]:

        data = avg[avg["method"] == method]

        if data.empty:
            continue

        plt.figure(figsize=(10, 6))

        for grid in sorted(data["grid_size"].unique()):

            subset = data[
                data["grid_size"] == grid
            ]

            if method == "blocked":
                subset = subset[
                    subset["block_size"] == 16
                ]

            subset = subset.sort_values("threads")

            if not subset.empty:
                plt.plot(
                    subset["threads"],
                    subset["speedup"],
                    marker="o",
                    label=f"N={grid}"
                )

        plt.xlabel("Количество потоков")
        plt.ylabel("Ускорение")
        plt.title(
            f"{METHOD_NAMES[method]}: зависимость ускорения "
            "от количества потоков"
        )
        plt.xticks(THREADS)

        plt.axhline(
            y=1,
            linestyle="--",
            label="Ускорение = 1"
        )

        plt.grid(True)
        plt.legend(title="Размер сетки")
        plt.tight_layout()

        plt.savefig(
            GRAPHS_DIR / f"03_speedup_{method}.png",
            dpi=300
        )

        plt.close()



def plot_efficiency(avg):

    for method in ["wavefront", "blocked"]:

        data = avg[avg["method"] == method]

        if data.empty:
            continue

        plt.figure(figsize=(10, 6))

        for grid in sorted(data["grid_size"].unique()):

            subset = data[
                data["grid_size"] == grid
            ]

            if method == "blocked":
                subset = subset[
                    subset["block_size"] == 16
                ]

            subset = subset.sort_values("threads")

            if not subset.empty:
                plt.plot(
                    subset["threads"],
                    subset["efficiency_percent"],
                    marker="o",
                    label=f"N={grid}"
                )

        plt.xlabel("Количество потоков")
        plt.ylabel("Эффективность (%)")
        plt.title(
            f"{METHOD_NAMES[method]}: "
            "зависимость эффективности от количества потоков"
        )
        plt.xticks(THREADS)

        plt.axhline(
            y=100,
            linestyle="--",
            label="Эффективность = 100%"
        )

        plt.grid(True)
        plt.legend(title="Размер сетки")
        plt.tight_layout()

        plt.savefig(
            GRAPHS_DIR / f"04_efficiency_{method}.png",
            dpi=300
        )

        plt.close()



def plot_block_size(avg):

    data = avg[avg["method"] == "blocked"]

    if data.empty:
        return

    for threads in THREADS:

        subset_threads = data[
            data["threads"] == threads
        ]

        if subset_threads.empty:
            continue

        plt.figure(figsize=(10, 6))

        for grid in sorted(
            subset_threads["grid_size"].unique()
        ):

            subset = subset_threads[
                subset_threads["grid_size"] == grid
            ].sort_values("block_size")

            plt.plot(
                subset["block_size"],
                subset["avg_time"],
                marker="o",
                label=f"N={grid}"
            )

        plt.xlabel("Размер блока")
        plt.ylabel("Среднее время выполнения (с)")
        plt.title(
            "Влияние размера блока на время выполнения "
            f"({threads} потока)"
        )

        plt.xticks(BLOCK_SIZES)
        plt.grid(True)
        plt.legend(title="Размер сетки")
        plt.tight_layout()

        plt.savefig(
            GRAPHS_DIR / f"05_block_size_threads_{threads}.png",
            dpi=300
        )

        plt.close()

def main():

    create_directories()

    print("Загрузка CSV-файлов...")

    raw, avg = load_data()

    print(f"Количество исходных записей: {len(raw)}")
    print(f"Количество усреднённых записей: {len(avg)}")

    check_completeness(raw)

    print("\nСоздание таблиц...")
    create_tables(raw, avg)

    print("\nПостроение графиков...")

    plot_execution_time(avg)
    plot_time_by_threads(avg)
    plot_speedup(avg)
    plot_efficiency(avg)
    plot_block_size(avg)

    print("\n========== ОТЧЁТ СФОРМИРОВАН ==========")
    print(f"Графики: {GRAPHS_DIR}")
    print(f"Таблицы: {TABLES_DIR}")


if __name__ == "__main__":
    main()
