"""Параметры системы мониторинга вибрации.

Таблица вариантов взята из методических указаний к ЛР № 2.
В варианте 1 методички вектор частот указан как (0.1, 0.1, 0.4): частота 0.1
повторяется дважды, хотя в тексте ЛР № 1 для того же набора амплитуд
используется 0.05. Считаем это опечаткой и берём (0.05, 0.1, 0.4).
"""
from dataclasses import dataclass, field

VARIANTS = {
    1: {"A": (1.0, 0.5, 0.25), "F": (0.05, 0.1, 0.4)},
    2: {"A": (2.5, 1.5, 0.35), "F": (0.55, 0.2, 1.4)},
    3: {"A": (2.0, 1.5, 0.75), "F": (0.5, 0.7, 2.4)},
    4: {"A": (1.5, 0.5, 1.25), "F": (0.75, 1.1, 1.64)},
    5: {"A": (1.0, 5.5, 1.75), "F": (1.5, 0.3, 2.2)},
}

DEFAULT_VARIANT = 3


@dataclass
class SystemConfig:
    variant: int = DEFAULT_VARIANT
    # Модель датчика
    noise_rel: float = 0.10          # СКО шума относительно суммы амплитуд
    seed: int = 42
    # Модель АЦП (как у 12-битного АЦП микроконтроллера STM32, Vref = 3.3 В)
    fs_hz: float = 20.0              # частота дискретизации
    adc_bits: int = 12
    v_ref: float = 3.3
    duration_s: float = 40.0
    # Буфер
    buffer_size: int = 1024
    # Предобработка
    ema_n: int = 0                   # 0 — подобрать экспериментально
    fir_taps: int = 31
    fir_cutoff_hz: float = 0.0       # 0 — 1.4 * максимальная частота гармоник
    # Хранилище
    db_path: str = "data/vibromon.db"
    extra: dict = field(default_factory=dict)

    @property
    def amplitudes(self):
        return VARIANTS[self.variant]["A"]

    @property
    def frequencies(self):
        return VARIANTS[self.variant]["F"]

    @property
    def f_max(self):
        return max(self.frequencies)

    @property
    def nyquist_ok(self):
        """Теорема Котельникова: частота дискретизации больше удвоенной максимальной частоты."""
        return self.fs_hz > 2 * self.f_max

    @property
    def cutoff(self):
        return self.fir_cutoff_hz or round(1.4 * self.f_max, 3)
