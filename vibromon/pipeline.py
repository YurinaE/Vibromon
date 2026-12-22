"""Конвейер приёма и обработки: датчик -> АЦП -> буфер -> фильтры.

Шифрование и запись в БД выполняет main.py через Repository (storage.py).
"""
from dataclasses import dataclass

import numpy as np

from .acquisition import Acquirer, SimulatedClock
from .adc import ADC
from .buffer import RingBuffer
from .config import SystemConfig
from .filters import EMA, FIRFilter, choose_ema_n, design_lowpass_fir, rmse
from .sensor import HarmonicVibrationSensor, SignalConditioner


@dataclass
class AcquisitionResult:
    t: np.ndarray            # моменты отсчётов
    codes: np.ndarray        # коды АЦП
    raw: np.ndarray          # отсчёты в мм/с после АЦП (с шумом и квантованием)
    clean: np.ndarray        # эталон без шума (для оценки качества)
    ema: np.ndarray
    fir: np.ndarray          # выход КИХ-фильтра (с групповой задержкой)
    fir_aligned: np.ndarray  # выход КИХ, отнесённый к моменту t_(n-d); в конце NaN
    ema_n: int
    ema_table: list
    fir_coeffs: np.ndarray
    metrics: dict
    dropped: int
    max_jitter: float
    batches: int = 0


def build_sensor(cfg: SystemConfig):
    peak = float(np.sum(cfg.amplitudes))
    sensor = HarmonicVibrationSensor(cfg.amplitudes, cfg.frequencies,
                                     noise_std=cfg.noise_rel * peak, seed=cfg.seed)
    # шкала рассчитана на полезный сигнал + 3 СКО шума
    conditioner = SignalConditioner(peak + 3 * sensor.noise_std, v_ref=cfg.v_ref)
    return sensor, conditioner


def acquire_and_process(cfg: SystemConfig, clock=None) -> AcquisitionResult:
    sensor, conditioner = build_sensor(cfg)
    adc = ADC(cfg.adc_bits, cfg.v_ref)
    n = int(round(cfg.duration_s * cfg.fs_hz))
    buf = RingBuffer(cfg.buffer_size)        # фиксированная ёмкость (1024 отсчёта)
    acq = Acquirer(sensor, conditioner, adc, cfg.fs_hz, buf, clock or SimulatedClock())

    coeffs = design_lowpass_fir(cfg.fir_taps, cfg.cutoff, cfg.fs_hz)
    fir_f = FIRFilter(coeffs)
    d = int(fir_f.group_delay)
    samples, fir_out = [], []

    def consume(batch):
        """Обработка пакета из буфера: КИХ-фильтр работает потоково, его состояние
        (линия задержки) сохраняется между пакетами."""
        samples.extend(batch)
        fir_out.extend(fir_f.update(s.value) for s in batch)

    acq.run(n, consumer=consume, batch_size=cfg.batch_size)

    t = np.array([s.t for s in samples])
    codes = np.array([s.code for s in samples])
    raw = np.array([s.value for s in samples])
    clean = sensor.clean(t)
    skip = min(cfg.fir_taps, max(0, n - d - 1) // 2)   # переходный процесс в начале не учитываем

    ema_n = cfg.ema_n
    ema_n_best, table = choose_ema_n(raw, clean, skip=skip)
    if not ema_n:
        ema_n = ema_n_best
    ema = EMA(ema_n).apply(raw)

    fir = np.array(fir_out)
    # для сравнения с эталоном компенсируем групповую задержку КИХ-фильтра
    metrics = {
        "rmse_raw": rmse(raw[skip:], clean[skip:]),
        "rmse_ema": rmse(ema[skip:], clean[skip:]),
        "rmse_fir": rmse(fir[skip + d:], clean[skip:len(clean) - d]),
        "fir_delay_samples": d,
        "fir_delay_s": d / cfg.fs_hz,
        "noise_std": sensor.noise_std,
        "lsb_mm_s": adc.lsb / conditioner.gain,
        "n": n,
    }
    # y_n КИХ-фильтра с линейной ФЧХ описывает вход в момент t_(n-d): сдвигаем на d
    fir_aligned = np.concatenate([fir[d:], np.full(d, np.nan)])
    return AcquisitionResult(t, codes, raw, clean, ema, fir, fir_aligned, ema_n, table, coeffs,
                             metrics, buf.dropped, acq.max_jitter(), acq.batches)
