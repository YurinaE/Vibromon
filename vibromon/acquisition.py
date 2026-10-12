"""Блок приёма данных и синхронизации выборки (ЛР № 2).

Опрос датчика идёт по расписанию t_n = t0 + n / fs. Момент следующего опроса
вычисляется от начала, а не от предыдущего отсчёта, поэтому задержки
отдельных итераций не накапливаются (нет «уплывания» частоты выборки).
Часы подменяемые: SimulatedClock — для быстрых экспериментов,
RealClock — для работы в реальном времени.
"""
import time

import numpy as np

from .buffer import Sample


class SimulatedClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep_until(self, t):
        self.t = max(self.t, t)


class RealClock:
    def __init__(self):
        self._start = time.monotonic()

    def now(self):
        return time.monotonic() - self._start

    def sleep_until(self, t):
        delay = t - self.now()
        if delay > 0:
            time.sleep(delay)


class Acquirer:
    """Опрашивает датчик через нормирующий преобразователь и АЦП."""

    def __init__(self, sensor, conditioner, adc, fs, buffer, clock=None):
        self.sensor = sensor
        self.conditioner = conditioner
        self.adc = adc
        self.fs = fs
        self.buffer = buffer
        self.clock = clock or SimulatedClock()
        self.jitter = []          # фактическое время опроса минус плановое

    def run(self, n_samples):
        t0 = self.clock.now()
        for n in range(n_samples):
            planned = t0 + n / self.fs
            self.clock.sleep_until(planned)
            actual = self.clock.now()
            self.jitter.append(actual - planned)
            volts = self.conditioner.to_volts(self.sensor.read(planned))[0]
            code = int(self.adc.quantize(volts))
            value = float(self.conditioner.to_units(self.adc.code_to_volts(code)))
            self.buffer.push(Sample(seq=n, t=planned, code=code, value=value))
        return self.buffer

    def max_jitter(self):
        return float(np.max(np.abs(self.jitter))) if self.jitter else 0.0
