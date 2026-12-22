"""Параметры системы мониторинга вибрации.

Таблица вариантов взята из методических указаний к ЛР № 2.
В варианте 1 методички вектор частот указан как (0.1, 0.1, 0.4): частота 0.1
повторяется дважды, хотя в тексте ЛР № 1 для того же набора амплитуд
используется 0.05. Считаем это опечаткой и берём (0.05, 0.1, 0.4).
"""
import math
from dataclasses import dataclass, field

VARIANTS = {
    1: {"A": (1.0, 0.5, 0.25), "F": (0.05, 0.1, 0.4)},
    2: {"A": (2.5, 1.5, 0.35), "F": (0.55, 0.2, 1.4)},
    3: {"A": (2.0, 1.5, 0.75), "F": (0.5, 0.7, 2.4)},
    4: {"A": (1.5, 0.5, 1.25), "F": (0.75, 1.1, 1.64)},
    5: {"A": (1.0, 5.5, 1.75), "F": (1.5, 0.3, 2.2)},
}

DEFAULT_VARIANT = 3
MAX_SAMPLES = 1_000_000          # защита от случайного ввода огромных fs или длительности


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
    batch_size: int = 32             # обработка забирает отсчёты из буфера пакетами по 32 (1,6 с)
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

    def validate(self):
        """Проверка параметров перед запуском. Возвращает список ошибок (пустой — всё в порядке)."""
        errors = []
        if not (math.isfinite(self.fs_hz) and self.fs_hz > 0):
            return [f"частота дискретизации должна быть положительным числом (задано {self.fs_hz:g})."]
        if not (math.isfinite(self.duration_s) and self.duration_s > 0):
            return [f"длительность записи должна быть положительным числом (задано {self.duration_s:g})."]
        if not self.nyquist_ok:
            # остальные проверки зависят от fs и при неверной fs только запутают
            return [f"fs = {self.fs_hz:g} Гц не больше 2·Fmax = {2 * self.f_max:g} Гц — "
                    "возникнет наложение спектров. Увеличьте частоту дискретизации (--fs)."]
        if self.cutoff >= self.fs_hz / 2:
            errors.append(f"частота среза КИХ-фильтра {self.cutoff:g} Гц не меньше fs/2 = {self.fs_hz / 2:g} Гц — "
                          f"фильтр нельзя построить. Нужна fs > {2 * self.cutoff:g} Гц.")
        if not 1 <= self.adc_bits <= 24:
            errors.append(f"разрядность АЦП {self.adc_bits} вне диапазона 1…24 бит.")
        min_n = 4 * self.fir_taps
        n = round(self.duration_s * self.fs_hz)          # столько отсчётов будет принято
        if n < min_n:
            errors.append(f"запись слишком короткая: нужно не меньше {min_n} отсчётов "
                          f"(4 длины КИХ-фильтра), т. е. не меньше {min_n / self.fs_hz:.1f} с при fs = {self.fs_hz:g} Гц.")
        if n > MAX_SAMPLES:
            errors.append(f"слишком много отсчётов ({n}); допускается не больше {MAX_SAMPLES}.")
        if self.batch_size < 1 or self.batch_size > self.buffer_size:
            errors.append("размер пакета должен быть от 1 до ёмкости буфера.")
        return errors
