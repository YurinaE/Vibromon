"""Модель АЦП: квантование кода (ЛР № 2); дискретизация и ОСШ исследуются в ЛР № 3."""
import numpy as np


class ADC:
    """Модель АЦП последовательного приближения.

    Квантование — округление напряжения к ближайшему из 2**bits уровней.
    Моменты взятия отсчётов задаёт блок синхронизации выборки (acquisition.py).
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
