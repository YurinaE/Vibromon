"""Блок визуализации сигнала (графики для отчётов и проверки)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

# Палитра: фиксированный порядок категориальных цветов, серый — для «сырого» сигнала
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
GRAY = "#9a9893"
INK, INK2 = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "figure.figsize": (7.5, 3.4),
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#c9c7c1",
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ecebe7",
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "savefig.bbox": "tight",
})


class CommaFormatter(ScalarFormatter):
    """Подписи делений с десятичной запятой (как принято в русском тексте)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def save(fig, path):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "linear":
                axis.set_major_formatter(CommaFormatter())
    fig.savefig(path)
    plt.close(fig)


def line_plot(path, title, x, series, xlabel="Время, с", ylabel="Виброскорость, мм/с",
              xlim=None, step=False):
    """series: список (y, подпись, цвет, толщина)."""
    fig, ax = plt.subplots()
    for y, label, color, lw in series:
        if step:
            ax.step(x, y, where="post", color=color, lw=lw, label=label)
        else:
            ax.plot(x, y, color=color, lw=lw, label=label)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlim:
        ax.set_xlim(*xlim)
    if len(series) > 1:
        ax.legend(loc="upper right", ncol=len(series))
    save(fig, path)
