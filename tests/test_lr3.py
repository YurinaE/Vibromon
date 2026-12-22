"""Тесты ЛР 3: модель АЦП (квантование, дискретизация), доработанные блоки приёма и буфера."""
import numpy as np
import pytest

from vibromon.adc import ADC
from vibromon.config import SystemConfig
from vibromon.filters import FIRFilter
from vibromon.pipeline import acquire_and_process


def test_adc_quantization_error_within_half_lsb():
    adc = ADC(bits=10, v_ref=3.3)
    v = np.linspace(0, 3.3 - adc.lsb, 5000)
    err = adc.code_to_volts(adc.quantize(v)) - v
    assert np.max(np.abs(err)) <= adc.lsb / 2 + 1e-12


def test_adc_snr_formula_and_sampling_times():
    assert ADC(12).theoretical_snr_db() == pytest.approx(74.0)
    t = ADC.sample_times(20.0, 1.0)
    assert len(t) == 20 and t[1] == pytest.approx(0.05)


def test_batches_from_buffer_give_same_result():
    # обработка пакетами из буфера фиксированной ёмкости даёт тот же выход КИХ, что и обработка всей записи
    res = acquire_and_process(SystemConfig())
    assert res.batches == 25 and res.dropped == 0          # 800 отсчётов / 32 = 25 пакетов
    ref = FIRFilter(res.fir_coeffs).apply(res.raw)
    assert np.allclose(res.fir, ref)


def test_config_validation():
    assert SystemConfig().validate() == []
    assert SystemConfig(fs_hz=6).validate()               # срез 3,36 Гц ≥ fs/2 = 3 Гц
    assert SystemConfig(adc_bits=0).validate()
    assert SystemConfig(duration_s=1).validate()          # 20 отсчётов < 4·31
