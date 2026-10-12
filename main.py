"""Точка входа: приём сигнала от модели датчика и предварительная обработка.

Пример:
    python main.py --variant 3
    python main.py --variant 3 --realtime --duration 5    # опрос в реальном времени
"""
import argparse
import sys

from vibromon.acquisition import RealClock
from vibromon.config import VARIANTS, SystemConfig
from vibromon.pipeline import acquire_and_process


def main():
    ap = argparse.ArgumentParser(description="Мониторинг вибрации: приём и обработка сигнала")
    ap.add_argument("--variant", type=int, default=3, choices=sorted(VARIANTS))
    ap.add_argument("--fs", type=float, default=20.0, help="частота дискретизации, Гц")
    ap.add_argument("--bits", type=int, default=12, help="разрядность АЦП")
    ap.add_argument("--duration", type=float, default=40.0, help="длительность записи, с")
    ap.add_argument("--realtime", action="store_true", help="опрашивать датчик в реальном времени")
    args = ap.parse_args()

    cfg = SystemConfig(variant=args.variant, fs_hz=args.fs, adc_bits=args.bits, duration_s=args.duration)
    if not cfg.nyquist_ok:
        sys.exit(f"Ошибка: fs = {cfg.fs_hz:g} Гц не больше 2·Fmax = {2 * cfg.f_max:g} Гц — "
                 "возникнет наложение спектров. Увеличьте частоту дискретизации (--fs).")

    res = acquire_and_process(cfg, RealClock() if args.realtime else None)
    m = res.metrics
    print(f"Вариант {cfg.variant}: A={cfg.amplitudes}, F={cfg.frequencies} Гц")
    print(f"Принято отсчётов: {m['n']}, потеряно в буфере: {res.dropped}, "
          f"макс. отклонение момента опроса: {res.max_jitter * 1e3:.2f} мс")
    print(f"СКО от эталона: без обработки {m['rmse_raw']:.3f}, EMA(N={res.ema_n}) {m['rmse_ema']:.3f}, "
          f"КИХ {m['rmse_fir']:.3f} мм/с (задержка КИХ {m['fir_delay_s']:g} с)")


if __name__ == "__main__":
    main()
