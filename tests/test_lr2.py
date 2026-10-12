"""Тесты ЛР 2: модель датчика, буфер, синхронизация выборки, фильтры."""
import numpy as np
import pytest

from vibromon.acquisition import SimulatedClock
from vibromon.buffer import RingBuffer, Sample
from vibromon.config import SystemConfig
from vibromon.filters import EMA, SMA, FIRFilter, design_lowpass_fir
from vibromon.pipeline import acquire_and_process
from vibromon.sensor import HarmonicVibrationSensor


def test_sensor_is_sum_of_harmonics():
    s = HarmonicVibrationSensor([2, 1], [0.5, 2.0])
    t = np.array([0.5])            # sin(pi/2)=1, sin(2pi)=0
    assert s.clean(t)[0] == pytest.approx(2.0)


def test_ring_buffer_drops_oldest():
    b = RingBuffer(3)
    for i in range(5):
        b.push(Sample(i, i, 0, 0.0))
    assert [s.seq for s in b.snapshot()] == [2, 3, 4] and b.dropped == 2


def test_sampling_schedule_is_exact():
    cfg = SystemConfig(duration_s=2)
    res = acquire_and_process(cfg, SimulatedClock())
    assert np.allclose(np.diff(res.t), 1 / cfg.fs_hz)
    assert res.max_jitter == 0.0


def test_ema_on_constant_and_alpha():
    e = EMA(9)
    assert e.alpha == pytest.approx(0.2)
    assert np.allclose(e.apply(np.full(10, 5.0)), 5.0)


def test_sma_window():
    assert SMA(2).apply([1, 3, 5])[-1] == pytest.approx(4.0)


def test_fir_unity_dc_gain_and_attenuation():
    b = design_lowpass_fir(31, 3.0, 20.0)
    assert b.sum() == pytest.approx(1.0)
    f, h = FIRFilter(b).frequency_response(20.0)
    assert h[0] == pytest.approx(1.0)
    assert h[f > 6.0].max() < 0.05       # полоса задерживания


def test_filters_reduce_error():
    res = acquire_and_process(SystemConfig())
    m = res.metrics
    assert m["rmse_fir"] < m["rmse_raw"] and m["rmse_ema"] < m["rmse_raw"]


def test_ema_matches_textbook_formula():
    x = np.random.default_rng(1).normal(size=50)
    e, a = EMA(5), 2 / 6
    ref, prev = [], None
    for v in x:
        prev = v if prev is None else a * v + (1 - a) * prev
        ref.append(prev)
    assert np.allclose(e.apply(x), ref)


def test_nyquist_check():
    assert SystemConfig(fs_hz=20).nyquist_ok          # 20 > 2·2,4
    assert not SystemConfig(fs_hz=4).nyquist_ok       # 4 < 4,8 — наложение спектров
