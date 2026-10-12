"""Тесты ЛР 3: модель АЦП (квантование, дискретизация)."""
import numpy as np
import pytest

from vibromon.adc import ADC


def test_adc_quantization_error_within_half_lsb():
    adc = ADC(bits=10, v_ref=3.3)
    v = np.linspace(0, 3.3 - adc.lsb, 5000)
    err = adc.code_to_volts(adc.quantize(v)) - v
    assert np.max(np.abs(err)) <= adc.lsb / 2 + 1e-12


def test_adc_snr_formula_and_sampling_times():
    assert ADC(12).theoretical_snr_db() == pytest.approx(74.0)
    t = ADC.sample_times(20.0, 1.0)
    assert len(t) == 20 and t[1] == pytest.approx(0.05)
