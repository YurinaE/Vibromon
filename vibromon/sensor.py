"""Математическая модель датчика вибрации (блок «Источник сигнала»).

Полезный сигнал — аддитивная сумма гармоник
    x(t) = A1*sin(2*pi*F1*t) + A2*sin(2*pi*F2*t) + ... + Ak*sin(2*pi*Fk*t).
В формуле методички пропущено время t: без него сумма синусов — константа.

К полезному сигналу добавляется белый гауссов шум измерительного тракта,
чтобы у блока предварительной обработки была реальная работа.
Модель «аналоговая»: её можно опросить в любой момент времени t.
"""
import numpy as np


class HarmonicVibrationSensor:
    """Аналоговый датчик виброскорости, мм/с."""

    unit = "мм/с"

    def __init__(self, amplitudes, frequencies, noise_std=0.0, seed=None):
        if len(amplitudes) != len(frequencies):
            raise ValueError("Векторы амплитуд и частот должны быть одной длины")
        self.A = np.asarray(amplitudes, dtype=float)
        self.F = np.asarray(frequencies, dtype=float)
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)

    @property
    def peak(self):
        """Максимально возможное отклонение полезного сигнала."""
        return float(np.sum(np.abs(self.A)))

    def clean(self, t):
        """Полезный сигнал без шума (эталон для оценки качества фильтрации)."""
        t = np.asarray(t, dtype=float)
        return np.sum(self.A[:, None] * np.sin(2 * np.pi * self.F[:, None] * np.atleast_1d(t)), axis=0)

    def read(self, t):
        """Показание датчика в момент(ы) t: полезный сигнал + шум."""
        x = self.clean(t)
        if self.noise_std > 0:
            x = x + self._rng.normal(0.0, self.noise_std, size=x.shape)
        return x


class SignalConditioner:
    """Нормирующий преобразователь: мм/с -> напряжение 0..Vref для входа АЦП.

    Сигнал смещается на середину шкалы (Vref/2), а коэффициент передачи
    выбирается так, чтобы пиковое значение занимало 80 % половины шкалы.
    """

    def __init__(self, peak, v_ref=3.3, headroom=0.8):
        self.v_ref = v_ref
        self.offset = v_ref / 2
        self.gain = headroom * (v_ref / 2) / peak   # В на мм/с

    def to_volts(self, x):
        return np.clip(self.offset + self.gain * np.asarray(x), 0.0, self.v_ref)

    def to_units(self, v):
        return (np.asarray(v) - self.offset) / self.gain
