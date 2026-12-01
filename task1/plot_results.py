
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "results" / "results.csv"
GRAPHS_DIR = BASE_DIR / "graphs"


if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Не найден файл результатов: {CSV_PATH}"
    )


df = pd.read_csv(CSV_PATH)


required_columns = [
    "N",
    "requested_threads",
    "actual_threads",
    "serial_time",
    "parallel_time",
    "pi_serial",
    "pi_parallel",
    "repetition",
]


missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "В CSV отсутствуют столбцы: "
        + ", ".join(missing_columns)
    )



for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


if df[required_columns].isna().any().any():
    raise ValueError(
        "В CSV присутствуют пустые или некорректные значения."
    )


integer_columns = [
    "N",
    "requested_threads",
    "actual_threads",
    "repetition",
]

for column in integer_columns:

    if (df[column] % 1 != 0).any():
        raise ValueError(
            f"Столбец {column} должен содержать целые числа."
        )

    df[column] = df[column].astype(int)


if (df["N"] <= 0).any():
    raise ValueError("Количество точек должно быть больше нуля.")


if (df["requested_threads"] <= 0).any():
    raise ValueError("Количество потоков должно быть больше нуля.")


if (df["serial_time"] <= 0).any():
    raise ValueError("Последовательное время должно быть больше нуля.")


if (df["parallel_time"] <= 0).any():
    raise ValueError("Параллельное время должно быть больше нуля.")


mismatch = df[
    df["requested_threads"] != df["actual_threads"]
]

if not mismatch.empty:
    raise ValueError(
        "Фактическое количество потоков отличается от запрошенного.\n"
        "Проверь настройки OpenMP и результаты экспериментов.\n"
        + mismatch[
            ["N", "requested_threads", "actual_threads", "repetition"]
        ].to_string(index=False)
    )


duplicate_rows = df.duplicated(
    subset=["N", "requested_threads", "repetition"]
)

if duplicate_rows.any():
    raise ValueError(
        "В CSV обнаружены повторяющиеся эксперименты."
    )


df = df.sort_values(
    ["repetition", "N", "actual_threads"]
).reset_index(drop=True)


input_sizes = sorted(df["N"].unique())

repetitions = sorted(df["repetition"].unique())

thread_counts = sorted(df["actual_threads"].unique())


if not input_sizes or not repetitions or not thread_counts:
    raise ValueError("Нет данных для построения графиков.")


expected_rows = (
    len(input_sizes)
    * len(repetitions)
    * len(thread_counts)
)

if len(df) != expected_rows:
    raise ValueError(
        f"Получено {len(df)} измерений, "
        f"ожидалось {expected_rows}.\n"
        "Проверь полноту файла results.csv."
    )

baseline_rows = df[
    (df["requested_threads"] == 1)
    & (df["actual_threads"] == 1)
]


expected_baselines = len(input_sizes) * len(repetitions)

if len(baseline_rows) != expected_baselines:
    raise ValueError(
        "Не удалось найти последовательное время "
        "для каждого размера задачи и повторения."
    )


serial_baselines = {
    (int(row.N), int(row.repetition)): float(row.serial_time)
    for row in baseline_rows.itertuples()
}


df["serial_baseline"] = [
    serial_baselines[(int(row.N), int(row.repetition))]
    for row in df.itertuples()
]


df["speedup"] = (
    df["serial_baseline"] / df["parallel_time"]
)

# E(p) = S(p) / p * 100%

df["efficiency"] = (
    df["speedup"] / df["actual_threads"]
) * 100.0


GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

cmap = plt.get_cmap("tab10")

colors = {
    n: cmap(i % 10)
    for i, n in enumerate(input_sizes)
}


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 220,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})


def create_panels(title, ylabel):

    fig, axes = plt.subplots(
        nrows=len(repetitions),
        ncols=1,
        figsize=(11, 3.7 * len(repetitions)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    axes = axes.flatten()

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )

    for ax, repetition in zip(axes, repetitions):

        ax.set_title(
            f"Повторение {repetition}",
            loc="left",
            fontweight="bold",
        )

        ax.set_ylabel(ylabel)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.35,
        )

        ax.set_xticks(thread_counts)

    axes[-1].set_xlabel(
        "Количество потоков"
    )

    return fig, axes


size_handles = [
    Line2D(
        [0],
        [0],
        color=colors[n],
        marker="o",
        linewidth=2,
        label=f"N = {n:,}".replace(",", " "),
    )
    for n in input_sizes
]

fig, axes = create_panels(
    "Время выполнения в зависимости от количества потоков",
    "Время, секунды",
)


for ax, repetition in zip(axes, repetitions):

    repetition_data = df[
        df["repetition"] == repetition
    ]

    for n in input_sizes:

        group = repetition_data[
            repetition_data["N"] == n
        ].sort_values("actual_threads")

        color = colors[n]

        ax.plot(
            group["actual_threads"],
            group["parallel_time"],
            color=color,
            marker="o",
            linewidth=2,
            markersize=5,
        )

        serial_baseline = serial_baselines[(n, repetition)]

        ax.hlines(
            serial_baseline,
            min(thread_counts),
            max(thread_counts),
            colors=[color],
            linestyles="dashed",
            linewidth=1.4,
            alpha=0.8,
        )

    ax.set_ylim(bottom=0)


time_handles = [
    Line2D(
        [0],
        [0],
        color="black",
        linewidth=2,
        linestyle="-",
        label="Параллельная версия",
    ),

    Line2D(
        [0],
        [0],
        color="black",
        linewidth=1.5,
        linestyle="--",
        label="Последовательная версия",
    ),
]


fig.legend(
    handles=size_handles + time_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=min(len(size_handles) + len(time_handles), 7),
    frameon=False,
)

fig.tight_layout(rect=[0, 0.065, 1, 0.97])

fig.savefig(
    GRAPHS_DIR / "time_vs_threads.png",
    bbox_inches="tight",
)

plt.close(fig)

fig, axes = create_panels(
    "Ускорение в зависимости от количества потоков",
    "Ускорение S",
)


for ax, repetition in zip(axes, repetitions):

    repetition_data = df[
        df["repetition"] == repetition
    ]

    for n in input_sizes:

        group = repetition_data[
            repetition_data["N"] == n
        ].sort_values("actual_threads")

        ax.plot(
            group["actual_threads"],
            group["speedup"],
            color=colors[n],
            marker="o",
            linewidth=2,
            markersize=5,
        )

    ax.plot(
        thread_counts,
        thread_counts,
        color="black",
        linestyle=":",
        linewidth=1.5,
    )

speedup_handles = [
    Line2D(
        [0],
        [0],
        color="black",
        linestyle=":",
        label="Идеальное ускорение",
    )
]


fig.legend(
    handles=size_handles + speedup_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=min(len(size_handles) + 1, 6),
    frameon=False,
)

fig.tight_layout(rect=[0, 0.065, 1, 0.97])

fig.savefig(
    GRAPHS_DIR / "speedup_vs_threads.png",
    bbox_inches="tight",
)

plt.close(fig)

fig, axes = create_panels(
    "Эффективность в зависимости от количества потоков",
    "Эффективность, %",
)


for ax, repetition in zip(axes, repetitions):

    repetition_data = df[
        df["repetition"] == repetition
    ]

    for n in input_sizes:

        group = repetition_data[
            repetition_data["N"] == n
        ].sort_values("actual_threads")

        ax.plot(
            group["actual_threads"],
            group["efficiency"],
            color=colors[n],
            marker="o",
            linewidth=2,
            markersize=5,
        )

    ax.axhline(
        100,
        color="black",
        linestyle=":",
        linewidth=1.5,
    )


max_efficiency = max(100, float(df["efficiency"].max()))

upper_limit = max(110, max_efficiency * 1.08)

for ax in axes:
    ax.set_ylim(0, upper_limit)


efficiency_handles = [
    Line2D(
        [0],
        [0],
        color="black",
        linestyle=":",
        label="Идеальная эффективность — 100%",
    )
]


fig.legend(
    handles=size_handles + efficiency_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=min(len(size_handles) + 1, 6),
    frameon=False,
)

fig.tight_layout(rect=[0, 0.065, 1, 0.97])

fig.savefig(
    GRAPHS_DIR / "efficiency_vs_threads.png",
    bbox_inches="tight",
)

plt.close(fig)

print(f"Количество измерений: {len(df)}")
print(f"Размеры входных данных: {input_sizes}")
print(f"Количество потоков: {thread_counts}")
print(f"Повторения: {repetitions}")

print("\nСозданы файлы:")

print(f"1. {GRAPHS_DIR / 'time_vs_threads.png'}")
print(f"2. {GRAPHS_DIR / 'speedup_vs_threads.png'}")
print(f"3. {GRAPHS_DIR / 'efficiency_vs_threads.png'}")

