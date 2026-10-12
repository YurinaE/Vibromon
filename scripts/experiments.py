"""Эксперименты для отчётов (по функции на работу): графики в out/lrN/, числа в out/results.json.

Запуск:  python scripts/experiments.py --variant 3
"""
import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vibromon import plots  # noqa: E402
from vibromon.acquisition import Acquirer, RealClock  # noqa: E402
from vibromon.adc import ADC  # noqa: E402
from vibromon.buffer import RingBuffer  # noqa: E402
from vibromon.config import SystemConfig  # noqa: E402
from vibromon.filters import EMA, FIRFilter, rmse  # noqa: E402
from vibromon.pipeline import acquire_and_process, build_sensor  # noqa: E402
from vibromon.plots import C1, C2, C3, GRAY, plt  # noqa: E402

WIN = (0, 10)   # окно для графиков во времени, с


def ru(x):
    """Число с десятичной запятой для подписей."""
    return f"{x:g}".replace(".", ",")


def lr2(cfg, res, out, R):
    t = res.t
    plots.line_plot(f"{out}/01_input.png", "Входной сигнал датчика после АЦП", t,
                    [(res.raw, "принятые отсчёты (с шумом)", GRAY, 1.0),
                     (res.clean, "полезный сигнал (эталон)", C1, 1.8)], xlim=WIN)
    plots.line_plot(f"{out}/02_ema.png", f"Сглаживание EMA, N = {res.ema_n} (α = {ru(round(2 / (res.ema_n + 1), 3))})", t,
                    [(res.raw, "до обработки", GRAY, 1.0),
                     (res.ema, f"EMA, N = {res.ema_n}", C2, 1.8),
                     (res.clean, "эталон", C1, 1.2)], xlim=WIN)
    # подбор N
    ns = [r[0] for r in res.ema_table]
    errs = [r[1] for r in res.ema_table]
    fig, ax = plt.subplots()
    ax.plot(ns, errs, color=C2, marker="o", ms=4)
    ax.axhline(res.metrics["rmse_raw"], color=GRAY, lw=1.2, ls="--")
    ax.annotate("без обработки", (ns[-1], res.metrics["rmse_raw"]), textcoords="offset points",
                xytext=(0, 5), ha="right", color=plots.INK2)
    ax.annotate(f"минимум: N = {res.ema_n}", (res.ema_n, min(errs)), textcoords="offset points",
                xytext=(12, 18), color=plots.INK, arrowprops=dict(arrowstyle="-", color=plots.INK2, lw=0.8))
    ax.set_title("Экспериментальный подбор периода EMA", loc="left")
    ax.set_xlabel("Период сглаживания N")
    ax.set_ylabel("СКО от эталона, мм/с")
    ax.set_xticks(ns[::2])
    plots.save(fig, f"{out}/03_ema_sweep.png")
    # EMA с большим N — наглядно показывает запаздывание
    ema10 = EMA(10).apply(res.raw)
    plots.line_plot(f"{out}/04_ema_lag.png", "EMA с N = 10: шум подавлен, но сигнал запаздывает и теряет амплитуду", t,
                    [(ema10, "EMA, N = 10", C2, 1.8), (res.clean, "эталон", C1, 1.2)], xlim=WIN)
    plots.line_plot(f"{out}/05_fir.png", f"КИХ-фильтр: число коэффициентов {cfg.fir_taps}, срез {ru(cfg.cutoff)} Гц", t,
                    [(res.raw, "до обработки", GRAY, 1.0),
                     (res.fir_aligned, "после КИХ-фильтра (с учётом задержки)", C3, 1.8),
                     (res.clean, "эталон", C1, 1.2)], xlim=WIN)
    plots.line_plot(f"{out}/05b_fir_delay.png", f"Выход КИХ-фильтра в реальном времени: задержка {ru(res.metrics['fir_delay_s'])} с", t,
                    [(res.fir, "выход фильтра y_n", C3, 1.8), (res.clean, "эталон", C1, 1.2)], xlim=(0, 5))
    f, h = FIRFilter(res.fir_coeffs).frequency_response(cfg.fs_hz)
    fig, ax = plt.subplots()
    ax.plot(f, h, color=C3)
    for fk in cfg.frequencies:
        ax.axvline(fk, color=C1, lw=1, ls=":")
    ax.annotate("частоты гармоник сигнала", (cfg.frequencies[-1], 0.5), textcoords="offset points",
                xytext=(6, 0), color=plots.INK2)
    ax.set_title("АЧХ КИХ-фильтра", loc="left")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Коэффициент передачи")
    plots.save(fig, f"{out}/06_fir_response.png")
    # реальное время: проверка блока синхронизации
    sensor, cond = build_sensor(cfg)
    acq = Acquirer(sensor, cond, ADC(cfg.adc_bits), cfg.fs_hz, RingBuffer(64), RealClock())
    acq.run(40)
    j = np.array(acq.jitter) * 1e3
    R["lr2"] = {
        "ema_n": res.ema_n, "ema_alpha": 2 / (res.ema_n + 1),
        "ema_table": res.ema_table,
        "rmse_raw": res.metrics["rmse_raw"], "rmse_ema": res.metrics["rmse_ema"],
        "rmse_fir": res.metrics["rmse_fir"], "rmse_ema10": rmse(ema10[31:], res.clean[31:]),
        "fir_delay_s": res.metrics["fir_delay_s"], "fir_taps": cfg.fir_taps, "cutoff": cfg.cutoff,
        "fir_coeffs": [round(float(b), 6) for b in res.fir_coeffs],
        "noise_std": res.metrics["noise_std"], "n": res.metrics["n"],
        "rt_samples": 40, "rt_jitter_mean_ms": float(np.mean(j)), "rt_jitter_max_ms": float(np.max(j)),
        "rt_buffer_capacity": 64, "dropped": res.dropped,
        "first_samples": [(int(i), round(float(tt), 2), int(c), round(float(v), 4))
                          for i, tt, c, v in zip(range(8), res.t, res.codes, res.raw)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=3)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    cfg = SystemConfig(variant=a.variant)
    res = acquire_and_process(cfg)
    R = {"variant": cfg.variant, "A": cfg.amplitudes, "F": cfg.frequencies, "fs": cfg.fs_hz,
         "bits": cfg.adc_bits, "duration": cfg.duration_s, "noise_rel": cfg.noise_rel}
    for name in ("lr2", "lr3", "lr4"):
        fn = globals().get(name)
        if fn is None:          # эксперименты следующих работ ещё не добавлены
            continue
        os.makedirs(f"{a.out}/{name}", exist_ok=True)
        fn(cfg, res, f"{a.out}/{name}", R)
    with open(f"{a.out}/results.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in R.items() if k in ("variant", "A", "F")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
