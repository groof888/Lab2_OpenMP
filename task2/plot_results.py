
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = BASE_DIR / "graphs"

CSV_PATH = RESULTS_DIR / "results.csv"

EXPECTED_POINTS = [
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_000_000
]

EXPECTED_THREADS = [1, 2, 4, 8]
EXPECTED_REPETITIONS = [1, 2, 3]


if not CSV_PATH.exists():
    raise FileNotFoundError(f"Файл не найден: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required_columns = [
    "N",
    "requested_threads",
    "actual_threads",
    "execution_time",
    "hull_vertices",
    "repetition"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        "Отсутствуют столбцы: " + ", ".join(missing)
    )

if df.empty:
    raise ValueError("Файл results.csv пустой.")

for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

if df[required_columns].isna().any().any():
    raise ValueError("В CSV обнаружены некорректные данные.")

integer_columns = [
    "N",
    "requested_threads",
    "actual_threads",
    "hull_vertices",
    "repetition"
]

for column in integer_columns:
    if (df[column] % 1 != 0).any():
        raise ValueError(f"Некорректные значения в {column}")

    df[column] = df[column].astype(int)

if (df["execution_time"] <= 0).any():
    raise ValueError("Время выполнения должно быть больше нуля.")

if not (df["requested_threads"] == df["actual_threads"]).all():
    raise ValueError("Запрошенное и фактическое количество потоков различаются.")

if df.duplicated(
    subset=["N", "actual_threads", "repetition"]
).any():
    raise ValueError("Обнаружены повторяющиеся эксперименты.")



expected = {
    (n, threads, rep)
    for n in EXPECTED_POINTS
    for threads in EXPECTED_THREADS
    for rep in EXPECTED_REPETITIONS
}

actual = set(
    zip(
        df["N"],
        df["actual_threads"],
        df["repetition"]
    )
)

if actual != expected:
    raise ValueError(
        f"Неполная экспериментальная матрица. "
        f"Отсутствует: {len(expected - actual)}, "
        f"лишних: {len(actual - expected)}."
    )

df = df.sort_values(
    ["repetition", "N", "actual_threads"]
).reset_index(drop=True)


baseline_rows = df[df["actual_threads"] == 1]

baselines = {
    (int(row.N), int(row.repetition)): float(row.execution_time)
    for row in baseline_rows.itertuples()
}

if len(baselines) != 15:
    raise ValueError("Не удалось получить все последовательные замеры.")

df["serial_baseline"] = [
    baselines[(int(row.N), int(row.repetition))]
    for row in df.itertuples()
]

df["speedup"] = (
    df["serial_baseline"] / df["execution_time"]
)

df["efficiency"] = (
    df["speedup"] / df["actual_threads"] * 100
)


GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

old_visualization = GRAPHS_DIR / "convex_hull_visualization.png"

if old_visualization.exists():
    old_visualization.unlink()

input_sizes = EXPECTED_POINTS
thread_counts = EXPECTED_THREADS
repetitions = EXPECTED_REPETITIONS

cmap = plt.get_cmap("tab10")

colors = {
    n: cmap(i)
    for i, n in enumerate(input_sizes)
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 250,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10
})


def create_panels(title, ylabel):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True,
        sharey=False
    )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
        y=0.99
    )

    for ax, rep in zip(axes, repetitions):

        ax.set_title(
            f"Повторение {rep}",
            loc="left",
            fontweight="bold"
        )

        ax.set_ylabel(ylabel)
        ax.set_xticks(thread_counts)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

    axes[-1].set_xlabel("Количество потоков")

    return fig, axes


def set_zoom(ax, values):

    values = [float(v) for v in values]

    low = min(values)
    high = max(values)

    span = high - low

    if span == 0:
        padding = max(abs(high) * 0.08, 1e-12)
    else:
        padding = span * 0.18

    lower = low - padding
    upper = high + padding

    if lower >= 0:
        lower = max(0, lower)

    if upper <= lower:
        upper = lower + 1e-12

    ax.set_ylim(lower, upper)


size_handles = [
    Line2D(
        [0],
        [0],
        color=colors[n],
        marker="o",
        linewidth=2,
        label=f"N = {n:,}".replace(",", " ")
    )
    for n in input_sizes
]


fig, axes = create_panels(
    "Время выполнения в зависимости от количества потоков",
    "Время, секунды"
)

for ax, rep in zip(axes, repetitions):

    subset = df[df["repetition"] == rep]

    values_for_scale = []

    for n in input_sizes:

        group = subset[
            subset["N"] == n
        ].sort_values("actual_threads")

        color = colors[n]

        ax.plot(
            group["actual_threads"],
            group["execution_time"],
            color=color,
            marker="o",
            linewidth=2,
            markersize=6
        )

        serial_time = baselines[(n, rep)]

        ax.axhline(
            serial_time,
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.75
        )

        values_for_scale.extend(group["execution_time"].tolist())
        values_for_scale.append(serial_time)

    set_zoom(ax, values_for_scale)


time_handles = [
    Line2D(
        [0], [0],
        color="black",
        linestyle="-",
        label="Параллельная версия"
    ),
    Line2D(
        [0], [0],
        color="black",
        linestyle="--",
        label="Последовательная версия"
    )
]

fig.legend(
    handles=size_handles + time_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=4,
    frameon=False
)

fig.tight_layout(rect=[0, 0.07, 1, 0.96])

fig.savefig(
    GRAPHS_DIR / "time_vs_threads.png",
    bbox_inches="tight"
)

plt.close(fig)


fig, axes = create_panels(
    "Ускорение в зависимости от количества потоков",
    "Ускорение S"
)

for ax, rep in zip(axes, repetitions):

    subset = df[df["repetition"] == rep]

    values_for_scale = []

    for n in input_sizes:

        group = subset[
            subset["N"] == n
        ].sort_values("actual_threads")

        ax.plot(
            group["actual_threads"],
            group["speedup"],
            color=colors[n],
            marker="o",
            linewidth=2,
            markersize=6
        )

        values_for_scale.extend(group["speedup"].tolist())

    set_zoom(ax, values_for_scale)


fig.legend(
    handles=size_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=5,
    frameon=False
)

fig.tight_layout(rect=[0, 0.06, 1, 0.96])

fig.savefig(
    GRAPHS_DIR / "speedup_vs_threads.png",
    bbox_inches="tight"
)

plt.close(fig)



fig, axes = create_panels(
    "Эффективность в зависимости от количества потоков",
    "Эффективность, %"
)

for ax, rep in zip(axes, repetitions):

    subset = df[df["repetition"] == rep]

    values_for_scale = []

    for n in input_sizes:

        group = subset[
            subset["N"] == n
        ].sort_values("actual_threads")

        ax.plot(
            group["actual_threads"],
            group["efficiency"],
            color=colors[n],
            marker="o",
            linewidth=2,
            markersize=6
        )

        values_for_scale.extend(group["efficiency"].tolist())

    set_zoom(ax, values_for_scale)


fig.legend(
    handles=size_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=5,
    frameon=False
)

fig.tight_layout(rect=[0, 0.06, 1, 0.96])

fig.savefig(
    GRAPHS_DIR / "efficiency_vs_threads.png",
    bbox_inches="tight"
)

plt.close(fig)


print("Графики успешно построены:")
print(GRAPHS_DIR / "time_vs_threads.png")
print(GRAPHS_DIR / "speedup_vs_threads.png")
print(GRAPHS_DIR / "efficiency_vs_threads.png")
