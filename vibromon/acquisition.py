"""Блок приёма данных и синхронизации выборки (ЛР № 2).

Опрос датчика идёт по расписанию t_n = t0 + n / fs. Момент следующего опроса
вычисляется от начала, а не от предыдущего отсчёта, поэтому задержки
отдельных итераций не накапливаются (нет «уплывания» частоты выборки).
Часы подменяемые: SimulatedClock — для быстрых экспериментов,
RealClock — для работы в реальном времени.

Приём и обработка развязаны кольцевым буфером: приём кладёт в него каждый
отсчёт, а потребитель (consumer) забирает накопившиеся отсчёты пакетами
по batch_size штук, как обработчик прерывания DMA «половина/весь буфер»
в микроконтроллере.
"""
import time

import numpy as np

from .adc import ADC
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

    def run(self, n_samples, consumer=None, batch_size=32):
        """Принять n_samples отсчётов.

        consumer(список отсчётов) вызывается каждый раз, когда в буфере
        накопилось batch_size отсчётов, и в конце для остатка.
        Без consumer отсчёты остаются в буфере (их забирают pop_all()).
        """
        if batch_size < 1:
            raise ValueError("batch_size >= 1")
        self.jitter = []
        t0 = self.clock.now()
        schedule = ADC.sample_times(self.fs, n_samples / self.fs, t0)   # t_n = t0 + n / fs
        self.batches = 0
        for n, planned in enumerate(schedule):
            planned = float(planned)
            self.clock.sleep_until(planned)
            actual = self.clock.now()
            self.jitter.append(actual - planned)
            volts = self.conditioner.to_volts(self.sensor.read(planned))[0]
            code = int(self.adc.quantize(volts))
            value = float(self.conditioner.to_units(self.adc.code_to_volts(code)))
            self.buffer.push(Sample(seq=n, t=planned, code=code, value=value))
            if consumer is not None and len(self.buffer) >= batch_size:
                consumer(self.buffer.pop_all())
                self.batches += 1
        if consumer is not None and len(self.buffer):
            consumer(self.buffer.pop_all())
            self.batches += 1
        return self.buffer

    def max_jitter(self):
        return float(np.max(np.abs(self.jitter))) if self.jitter else 0.0
