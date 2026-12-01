
from pathlib import Path
import argparse
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

POINT_SIZES = [
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_000_000
]


def valid_file(path, expected_n):

    if not path.exists():
        return False

    try:
        with path.open("r", encoding="utf-8") as file:

            first_line = file.readline().strip()

            if first_line != str(expected_n):
                return False

            line_count = sum(1 for _ in file)

        return line_count == expected_n

    except (OSError, UnicodeError):
        return False


def generate_dataset(n, force=False):

    path = DATA_DIR / f"points_{n}.txt"

    if not force and valid_file(path, n):

        print(
            f"Данные для N={n:,} уже существуют".replace(",", " ")
        )

        return

    print(f"Генерация {n:,} точек...".replace(",", " "))

    rng = np.random.default_rng(20261127 + n)

    points = rng.uniform(
        -1000.0,
        1000.0,
        size=(n, 2)
    )

    if np.unique(points, axis=0).shape[0] != n:
        raise RuntimeError(
            f"Обнаружены повторяющиеся точки при N={n}"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:

        file.write(f"{n}\n")

        np.savetxt(
            file,
            points,
            fmt="%.17g"
        )

    print(f"Сохранено: {path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true",
        help="Пересоздать все наборы точек"
    )

    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for n in POINT_SIZES:
        generate_dataset(n, args.force)

    print("Все наборы точек готовы.")


if __name__ == "__main__":
    main()
