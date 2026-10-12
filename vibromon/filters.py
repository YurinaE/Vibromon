"""Блок предварительной обработки: скользящие средние и цифровой КИХ-фильтр."""
import math

import numpy as np


class EMA:
    """Экспоненциальное скользящее среднее (потоковая реализация).

    EMA_n = alpha * P_n + (1 - alpha) * EMA_{n-1},  alpha = 2 / (N + 1).
    Вычисляется в эквивалентной форме EMA_n = EMA_{n-1} + alpha * (P_n - EMA_{n-1}):
    одно умножение на отсчёт. Первый выход равен первому входу (иначе фильтр «стартует» с нуля).
    """

    def __init__(self, n):
        if n < 1:
            raise ValueError("N >= 1")
        self.n = n
        self.alpha = 2.0 / (n + 1)
        self._prev = None

    def update(self, p):
        self._prev = p if self._prev is None else self._prev + self.alpha * (p - self._prev)
        return self._prev

    def apply(self, x):
        self._prev = None
        return np.array([self.update(v) for v in x])


class SMA:
    """Простое скользящее среднее по окну из N отсчётов."""

    def __init__(self, n):
        self.n = n

    def apply(self, x):
        x = np.asarray(x, dtype=float)
        out = np.empty_like(x)
        csum = np.cumsum(np.insert(x, 0, 0.0))
        for i in range(len(x)):
            lo = max(0, i - self.n + 1)
            out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
        return out


def design_lowpass_fir(num_taps, cutoff_hz, fs):
    """Коэффициенты ФНЧ методом окон (sinc * окно Хэмминга).

    Коэффициенты нормируются так, чтобы на нулевой частоте усиление было 1.
    """
    if num_taps % 2 == 0:
        raise ValueError("Число коэффициентов должно быть нечётным (линейная ФЧХ)")
    fc = cutoff_hz / fs                     # нормированная частота среза
    m = (num_taps - 1) / 2
    b = []
    for j in range(num_taps):
        k = j - m
        h = 2 * fc if k == 0 else math.sin(2 * math.pi * fc * k) / (math.pi * k)
        w = 0.54 - 0.46 * math.cos(2 * math.pi * j / (num_taps - 1))
        b.append(h * w)
    b = np.array(b)
    return b / b.sum()


class FIRFilter:
    """КИХ-фильтр по формуле методички: Y_n = sum_j X_{n-j} * B_j.

    Реализован потоково (линия задержки), как он работал бы в микроконтроллере.
    До заполнения линии задержки «прошлые» отсчёты считаются равными первому.
    """

    def __init__(self, coeffs):
        self.b = np.asarray(coeffs, dtype=float)
        self._line = None

    @property
    def group_delay(self):
        return (len(self.b) - 1) / 2       # задержка в отсчётах

    def update(self, x):
        if self._line is None:
            self._line = np.full(len(self.b), x, dtype=float)
        self._line = np.roll(self._line, 1)
        self._line[0] = x
        return float(np.dot(self.b, self._line))

    def apply(self, x):
        self._line = None
        return np.array([self.update(v) for v in x])

    def frequency_response(self, fs, n_points=512):
        f = np.linspace(0, fs / 2, n_points)
        j = np.arange(len(self.b))
        h = np.array([np.sum(self.b * np.exp(-2j * np.pi * fi / fs * j)) for fi in f])
        return f, np.abs(h)


def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def choose_ema_n(noisy, clean, candidates=range(1, 21), skip=0):
    """Экспериментальный подбор N для EMA: минимум СКО от эталонного сигнала.

    Первые skip отсчётов (переходный процесс) в оценку не входят.

    Возвращает лучшее N и таблицу (N, СКО) для отчёта.
    """
    table = [(n, rmse(EMA(n).apply(noisy)[skip:], clean[skip:])) for n in candidates]
    best = min(table, key=lambda r: r[1])[0]
    return best, table
