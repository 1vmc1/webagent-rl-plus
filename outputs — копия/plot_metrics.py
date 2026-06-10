"""plot_metrics.py
Построение графиков обучения WebAgent-RL+ из metrics.csv

Использование:
    python plot_metrics.py                          # ищет metrics.csv рядом со скриптом
    python plot_metrics.py path/to/metrics.csv      # явный путь
    python plot_metrics.py m1.csv m2.csv m3.csv     # сравнение нескольких runs

Зависимости:
    pip install pandas matplotlib seaborn
"""

import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Настройки внешнего вида ────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "#1e1e2e",
    "axes.facecolor":   "#181825",
    "axes.edgecolor":   "#313244",
    "axes.labelcolor":  "#cdd6f4",
    "xtick.color":      "#a6adc8",
    "ytick.color":      "#a6adc8",
    "text.color":       "#cdd6f4",
    "grid.color":       "#313244",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": "#181825",
    "legend.edgecolor": "#313244",
    "font.family":      "DejaVu Sans",
})

COLORS = ["#6366f1", "#10b981", "#f59e0b", "#f38ba8", "#89dceb", "#a6e3a1"]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Нормализуем названия колонок на случай разных версий
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def smooth(series: pd.Series, window: int = 5) -> pd.Series:
    """Скользящее среднее для сглаживания кривых."""
    return series.rolling(window=window, min_periods=1, center=True).mean()


def plot_single(df: pd.DataFrame, label: str, color: str, axes: list, smooth_w: int = 5):
    """Рисует один run на набор осей."""
    x = df["iteration"]

    metrics = [
        ("success_pct", axes[0], "Success Rate (%)"),
        ("reward",      axes[1], "Reward"),
        ("entropy",     axes[2], "Entropy"),
    ]

    for col, ax, _ in metrics:
        if col not in df.columns:
            continue
        raw = df[col]
        smoothed = smooth(raw, smooth_w)
        ax.plot(x, raw, alpha=0.25, color=color, linewidth=1)
        ax.plot(x, smoothed, color=color, linewidth=2.5, label=label)


def annotate_best(ax, x, y, fmt="{:.1f}", prefix=""):
    """Подписывает максимальное значение на графике."""
    idx = y.idxmax()
    best_x = x.iloc[idx]
    best_y = y.iloc[idx]
    ax.annotate(
        f"{prefix}{fmt.format(best_y)}",
        xy=(best_x, best_y),
        xytext=(best_x + max(1, len(x) * 0.03), best_y),
        fontsize=9, color="#cba6f7",
        arrowprops=dict(arrowstyle="->", color="#cba6f7", lw=1.2),
    )


def make_figure(files: list[str], smooth_w: int = 5, save_path: str = None):
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    fig.patch.set_facecolor("#1e1e2e")

    titles = ["Success Rate (%)", "Reward", "Entropy"]
    ylabels = ["success_pct (%)", "reward", "entropy"]

    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title, fontsize=13, fontweight="bold", color="#cba6f7", pad=8)
        ax.set_ylabel(ylabel, fontsize=11)

    for i, (fpath, color) in enumerate(zip(files, COLORS)):
        label = os.path.splitext(os.path.basename(fpath))[0]
        df = load_csv(fpath)
        plot_single(df, label, color, axes, smooth_w)

        # Аннотация лучшего success rate для первого файла
        if i == 0 and "success_pct" in df.columns:
            annotate_best(axes[0], df["iteration"], df["success_pct"],
                          fmt="{:.1f}%", prefix="max: ")

    axes[-1].set_xlabel("Итерация", fontsize=11)

    for ax in axes:
        ax.legend(fontsize=10, loc="upper left")
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

    # Заголовок
    run_names = ", ".join(os.path.splitext(os.path.basename(f))[0] for f in files)
    fig.suptitle(
        f"WebAgent-RL+ · Кривые обучения\n{run_names}",
        fontsize=14, fontweight="bold", color="#cdd6f4", y=1.01
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Сохранено: {save_path}")
    else:
        plt.show()

    plt.close()


def make_comparison_figure(files: list[str], smooth_w: int = 5, save_path: str = None):
    """
    Специальный режим сравнения для ablation study.
    Рисует только success_pct для всех runs на одном графике.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#181825")

    for fpath, color in zip(files, COLORS):
        label = os.path.splitext(os.path.basename(fpath))[0]
        df = load_csv(fpath)
        if "success_pct" not in df.columns:
            continue
        x = df["iteration"]
        raw = df["success_pct"]
        smoothed = smooth(raw, smooth_w)
        ax.plot(x, raw, alpha=0.2, color=color, linewidth=1)
        ax.plot(x, smoothed, color=color, linewidth=2.5, label=label)

    ax.set_title("Ablation Study · Success Rate (%)",
                 fontsize=14, fontweight="bold", color="#cba6f7")
    ax.set_xlabel("Итерация", fontsize=12)
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(True, alpha=0.4)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Сохранено: {save_path}")
    else:
        plt.show()

    plt.close()


# ── Точка входа ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = sys.argv[1:]

    # Если аргументов нет — ищем metrics.csv рядом со скриптом
    if not args:
        default = os.path.join(os.path.dirname(__file__), "metrics.csv")
        if os.path.exists(default):
            args = [default]
        else:
            print("Использование:")
            print("  python plot_metrics.py metrics.csv")
            print("  python plot_metrics.py run1.csv run2.csv run3.csv  # ablation")
            sys.exit(1)

    # Проверяем что файлы существуют
    for f in args:
        if not os.path.exists(f):
            print(f"Файл не найден: {f}")
            sys.exit(1)

    # Определяем режим
    if len(args) == 1:
        # Один файл — полные графики (3 метрики)
        out = args[0].replace(".csv", "_plot.png")
        print(f"Строим графики для: {args[0]}")
        make_figure(args, smooth_w=5, save_path=out)
    else:
        # Несколько файлов — ablation comparison
        out_full = "ablation_full.png"
        out_comp = "ablation_comparison.png"
        print(f"Ablation mode: {len(args)} runs")
        make_figure(args, smooth_w=5, save_path=out_full)
        make_comparison_figure(args, smooth_w=5, save_path=out_comp)
        print("Готово!")
