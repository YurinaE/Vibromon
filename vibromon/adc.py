"""Модель аппаратной части: АЦП с дискретизацией и квантованием (ЛР № 3)."""
import numpy as np


class ADC:
    """Идеальная модель АЦП (как 12-битный АЦП STM32).

    Моделируется результат преобразования, а не внутренний алгоритм
    последовательного приближения: шумы, нелинейность и время
    преобразования реального АЦП не учитываются.

    * дискретизация — взятие отсчётов в моменты t_n = n / fs;
    * квантование — округление напряжения к ближайшему из 2**bits уровней.
    """

    def __init__(self, bits=12, v_ref=3.3):
        self.bits = bits
        self.v_ref = v_ref
        self.levels = 2 ** bits
        self.lsb = v_ref / self.levels          # цена младшего разряда, В

    def quantize(self, volts):
        """Напряжение -> целочисленный код АЦП 0..2**bits-1."""
        code = np.floor(np.asarray(volts) / self.lsb + 0.5)
        return np.clip(code, 0, self.levels - 1).astype(np.int64)

    def code_to_volts(self, code):
        return np.asarray(code) * self.lsb

    def theoretical_snr_db(self):
        """Идеальное отношение сигнал/шум квантования для синуса: 6.02*N + 1.76 дБ."""
        return 6.02 * self.bits + 1.76

    @staticmethod
    def sample_times(fs, duration, t0=0.0):
        n = int(round(duration * fs))
        return t0 + np.arange(n) / fs
