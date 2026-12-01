
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "points_1000000.txt"
HULL_PATH = BASE_DIR / "results" / ".hull_visualization.tmp"
OUTPUT_PATH = BASE_DIR / "graphs" / "convex_hull_visualization.png"

SAMPLE_SIZE = 100_000
CHUNK_SIZE = 100_000


# Загрузка точек.

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Файл не найден: {DATA_PATH}")

with DATA_PATH.open("r") as file:
    n = int(file.readline().strip())

points = np.loadtxt(
    DATA_PATH,
    skiprows=1,
    dtype=np.float64
)

if points.shape != (n, 2):
    raise ValueError("Некорректный формат исходных точек.")



if not HULL_PATH.exists():
    raise FileNotFoundError(f"Файл не найден: {HULL_PATH}")

with HULL_PATH.open("r") as file:
    hull_count = int(file.readline().strip())

hull = np.loadtxt(
    HULL_PATH,
    skiprows=1,
    dtype=np.float64,
    ndmin=2
)

if hull.shape != (hull_count, 2):
    raise ValueError("Количество вершин не совпадает с заголовком.")

if hull_count < 3:
    raise ValueError("Недостаточно вершин для построения многоугольника.")

if len(np.unique(hull, axis=0)) != hull_count:
    raise ValueError("Обнаружены повторяющиеся вершины оболочки.")


sorted_indices = np.lexsort(
    (points[:, 1], points[:, 0])
)

sorted_points = points[sorted_indices]

for vertex in hull:

    left = np.searchsorted(
        sorted_points[:, 0],
        vertex[0],
        side="left"
    )

    right = np.searchsorted(
        sorted_points[:, 0],
        vertex[0],
        side="right"
    )

    matches = np.all(
        sorted_points[left:right] == vertex,
        axis=1
    )

    if not np.any(matches):
        raise ValueError(
            f"Вершина {vertex} отсутствует в исходном наборе."
        )


hull_ld = hull.astype(np.longdouble)

scale = max(
    1.0,
    float(np.ptp(points[:, 0])),
    float(np.ptp(points[:, 1]))
)

tolerance = (
    128
    * np.finfo(np.longdouble).eps
    * scale
    * scale
)

area = np.sum(
    hull_ld[:, 0] * np.roll(hull_ld[:, 1], -1)
    -
    np.roll(hull_ld[:, 0], -1) * hull_ld[:, 1],
    dtype=np.longdouble
)

if area <= tolerance:
    raise ValueError(
        "Неверное направление обхода или вырожденная оболочка."
    )

for i in range(hull_count):

    a = hull_ld[i]
    b = hull_ld[(i + 1) % hull_count]
    c = hull_ld[(i + 2) % hull_count]

    turn = (
        (b[0] - a[0]) * (c[1] - b[1])
        -
        (b[1] - a[1]) * (c[0] - b[0])
    )

    if turn < -tolerance:
        raise ValueError("Оболочка не является выпуклым многоугольником.")


for i in range(hull_count):

    a = hull_ld[i]
    b = hull_ld[(i + 1) % hull_count]

    for start in range(0, n, CHUNK_SIZE):

        block = points[
            start:start + CHUNK_SIZE
        ].astype(np.longdouble)

        cross_values = (
            (b[0] - a[0]) * (block[:, 1] - a[1])
            -
            (b[1] - a[1]) * (block[:, 0] - a[0])
        )

        if np.any(cross_values < -tolerance):
            raise ValueError(
                f"Найдена точка вне оболочки. Сторона {i + 1}."
            )


print("Проверка корректности пройдена.")
print(f"Исходных точек: {n}")
print(f"Вершин оболочки: {hull_count}")
print("Направление обхода: против часовой стрелки.")
print("Все исходные точки находятся внутри оболочки.")

rng = np.random.default_rng(42)

sample_size = min(SAMPLE_SIZE, n)

indices = rng.choice(
    n,
    size=sample_size,
    replace=False
)

sample = points[indices]

closed_hull = np.vstack([
    hull,
    hull[0]
])


fig, ax = plt.subplots(figsize=(10, 9))

ax.scatter(
    sample[:, 0],
    sample[:, 1],
    s=3,
    alpha=0.25,
    color="steelblue",
    label=f"Исходные точки (выборка {sample_size:,})".replace(",", " ")
)

ax.fill(
    hull[:, 0],
    hull[:, 1],
    color="orange",
    alpha=0.15,
    label="Выпуклая оболочка"
)

ax.plot(
    closed_hull[:, 0],
    closed_hull[:, 1],
    color="darkorange",
    linewidth=2,
    label="Граница оболочки"
)

ax.scatter(
    hull[:, 0],
    hull[:, 1],
    color="red",
    s=25,
    zorder=3,
    label="Вершины оболочки"
)

ax.set_title(
    f"Выпуклая оболочка для {n:,} точек\n"
    f"Количество вершин: {hull_count}".replace(",", " ")
)

ax.set_xlabel("X")
ax.set_ylabel("Y")

ax.set_aspect("equal", adjustable="box")
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend()

fig.tight_layout()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    OUTPUT_PATH,
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Изображение сохранено: {OUTPUT_PATH}")
