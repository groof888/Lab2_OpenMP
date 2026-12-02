from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv", sep=',')


base = df[
    (df["S0"] == 100.0)
    & (df["K"] == 100.0)
    & (df["r"] == 0.05)
    & (df["delta"] == 0.0)
    & (df["sigma"] == 0.2)
    & (df["T"] == 1.0)
]

summary = (
    base.groupby(["N", "requested_threads"], as_index=False)
    .agg(
        Analytical_Time=("Analytical_Time", "mean"),
        MCG59_Time=("MCG59_Time", "mean"),
        Sobol_Time=("Sobol_Time", "mean"),
        Analytical_Price=("Analytical_Price", "first"),
        MCG59_Price=("MCG59_Price", "mean"),
        Sobol_Price=("Sobol_Price", "mean"),
        MCG59_Error=("MCG59_Error", "mean"),
        Sobol_Error=("Sobol_Error", "mean"),
    )
)

# Расчёт ускорения S_p = T_1 / T_p и эффективности E_p = S_p / p
t1_mcg = summary[summary["requested_threads"] == 1].set_index("N")["MCG59_Time"]
t1_sob = summary[summary["requested_threads"] == 1].set_index("N")["Sobol_Time"]

summary["MCG59_Speedup"] = summary.apply(lambda r: t1_mcg[r["N"]] / r["MCG59_Time"], axis=1)
summary["Sobol_Speedup"] = summary.apply(lambda r: t1_sob[r["N"]] / r["Sobol_Time"], axis=1)
summary["MCG59_Efficiency"] = summary["MCG59_Speedup"] / summary["requested_threads"]
summary["Sobol_Efficiency"] = summary["Sobol_Speedup"] / summary["requested_threads"]

summary.to_csv("summary.csv", index=False)
print("=== СВОДНАЯ ТАБЛИЦА (БАЗОВЫЕ ПАРАМЕТРЫ) ===")
print(summary.to_string(index=False))

# Выбираем 3 характерных объёма задач для графиков масштабируемости
selected_N = sorted(summary["N"].unique())
if len(selected_N) > 3:
    selected_N = [selected_N[len(selected_N) // 2], selected_N[-2], selected_N[-1]]

# График 1: Время выполнения от числа потоков
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for n_val in selected_N:
    sub = summary[summary["N"] == n_val].sort_values("requested_threads")
    axes[0].plot(sub["requested_threads"], sub["MCG59_Time"], marker="o", label=f"N = {n_val:,}")
    axes[1].plot(sub["requested_threads"], sub["Sobol_Time"], marker="s", label=f"N = {n_val:,}")

axes[0].set_title("Время выполнения: MCG59")
axes[1].set_title("Время выполнения: Sobol")
for ax in axes:
    ax.set_xlabel("Число потоков p")
    ax.set_ylabel("Время, с")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
plt.tight_layout()
plt.savefig("time_vs_threads.png", dpi=150)
plt.close()

# График 2: Ускорение от числа потоков
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
threads_axis = sorted(summary["requested_threads"].unique())
for n_val in selected_N:
    sub = summary[summary["N"] == n_val].sort_values("requested_threads")
    axes[0].plot(sub["requested_threads"], sub["MCG59_Speedup"], marker="o", label=f"N = {n_val:,}")
    axes[1].plot(sub["requested_threads"], sub["Sobol_Speedup"], marker="s", label=f"N = {n_val:,}")

for ax in axes:
    ax.plot(threads_axis, threads_axis, linestyle="--", color="gray", label="Идеальное S_p = p")
    ax.set_xlabel("Число потоков p")
    ax.set_ylabel("Ускорение S_p = T_1 / T_p")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
axes[0].set_title("Ускорение: MCG59")
axes[1].set_title("Ускорение: Sobol")
plt.tight_layout()
plt.savefig("speedup_vs_threads.png", dpi=150)
plt.close()

# График 3: Эффективность от числа потоков
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for n_val in selected_N:
    sub = summary[summary["N"] == n_val].sort_values("requested_threads")
    axes[0].plot(sub["requested_threads"], sub["MCG59_Efficiency"], marker="o", label=f"N = {n_val:,}")
    axes[1].plot(sub["requested_threads"], sub["Sobol_Efficiency"], marker="s", label=f"N = {n_val:,}")

for ax in axes:
    ax.axhline(1.0, linestyle="--", color="gray", label="Идеальная E_p = 1.0")
    ax.set_xlabel("Число потоков p")
    ax.set_ylabel("Эффективность E_p = S_p / p")
    ax.set_ylim(0, 1.15)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
axes[0].set_title("Эффективность: MCG59")
axes[1].set_title("Эффективность: Sobol")
plt.tight_layout()
plt.savefig("efficiency_vs_threads.png", dpi=150)
plt.close()

# График 4: Сходимость погрешности от числа итераций N
err_df = summary[summary["requested_threads"] == 1].sort_values("N")
plt.figure(figsize=(8, 5))
plt.loglog(err_df["N"], err_df["MCG59_Error"], marker="o", label="MCG59 (ПСЧ)")
plt.loglog(err_df["N"], err_df["Sobol_Error"], marker="s", label="Sobol (квазислучайные)")
plt.xlabel("Число итераций N")
plt.ylabel("Относительная погрешность, %")
plt.title("Зависимость погрешности от числа итераций N")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("error_vs_N.png", dpi=150)
plt.close()

# График 5: Зависимость от входных данных (K и sigma при N=1_000_000, threads=4)
sens = df[(df["N"] == 1000000) & (df["requested_threads"] == 4)].copy()
if len(sens) > 1:
    sens_agg = (
        sens.groupby(["K", "sigma"], as_index=False)
        .agg(
            Analytical_Price=("Analytical_Price", "first"),
            MCG59_Error=("MCG59_Error", "mean"),
            Sobol_Error=("Sobol_Error", "mean"),
        )
    )
    sens_agg.to_csv("sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for k_val in sorted(sens_agg["K"].unique()):
        sub = sens_agg[sens_agg["K"] == k_val].sort_values("sigma")
        axes[0].plot(sub["sigma"], sub["Analytical_Price"], marker="o", label=f"K = {k_val}")
        axes[1].plot(sub["sigma"], sub["MCG59_Error"], marker="o", linestyle="--", label=f"MCG59 (K={k_val})")
        axes[1].plot(sub["sigma"], sub["Sobol_Error"], marker="s", label=f"Sobol (K={k_val})")

    axes[0].set_title("Цена опциона от волатильности σ и страйка K")
    axes[0].set_xlabel("Волатильность σ")
    axes[0].set_ylabel("Справедливая цена C")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].set_title("Относительная погрешность от σ и K (N=10^6)")
    axes[1].set_xlabel("Волатильность σ")
    axes[1].set_ylabel("Погрешность, %")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("input_sensitivity.png", dpi=150)
    plt.close()

print("Все таблицы и графики сохранены в папку results/.")