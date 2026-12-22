"""Эксперименты для отчётов ЛР 2–4: графики в out/lrN/, числа в out/results.json.

Запуск:  python scripts/experiments.py --variant 3
"""
import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vibromon import plots  # noqa: E402
from vibromon.acquisition import Acquirer, RealClock  # noqa: E402
from vibromon.adc import ADC  # noqa: E402
from vibromon.buffer import RingBuffer  # noqa: E402
from vibromon.config import VARIANTS, SystemConfig  # noqa: E402
from vibromon.filters import EMA, FIRFilter, rmse  # noqa: E402
from vibromon.pipeline import acquire_and_process, build_sensor  # noqa: E402
from vibromon.plots import C1, C2, C3, GRAY, plt  # noqa: E402

WIN = (0, 10)   # окно для графиков во времени, с


def ru(x):
    """Число с десятичной запятой для подписей."""
    return f"{x:g}".replace(".", ",")


def lr2(cfg, res, out, R):
    t = res.t
    plots.line_plot(f"{out}/01_input.png", "Входной сигнал датчика после АЦП", t,
                    [(res.raw, "принятые отсчёты (с шумом)", GRAY, 1.0),
                     (res.clean, "полезный сигнал (эталон)", C1, 1.8)], xlim=WIN)
    plots.line_plot(f"{out}/02_ema.png", f"Сглаживание EMA, N = {res.ema_n} (α = {ru(round(2 / (res.ema_n + 1), 3))})", t,
                    [(res.raw, "до обработки", GRAY, 1.0),
                     (res.ema, f"EMA, N = {res.ema_n}", C2, 1.8),
                     (res.clean, "эталон", C1, 1.2)], xlim=WIN)
    # подбор N
    ns = [r[0] for r in res.ema_table]
    errs = [r[1] for r in res.ema_table]
    fig, ax = plt.subplots()
    ax.plot(ns, errs, color=C2, marker="o", ms=4)
    ax.axhline(res.metrics["rmse_raw"], color=GRAY, lw=1.2, ls="--")
    ax.annotate("без обработки", (ns[-1], res.metrics["rmse_raw"]), textcoords="offset points",
                xytext=(0, 5), ha="right", color=plots.INK2)
    ax.annotate(f"минимум: N = {res.ema_n}", (res.ema_n, min(errs)), textcoords="offset points",
                xytext=(12, 18), color=plots.INK, arrowprops=dict(arrowstyle="-", color=plots.INK2, lw=0.8))
    ax.set_title("Экспериментальный подбор периода EMA", loc="left")
    ax.set_xlabel("Период сглаживания N")
    ax.set_ylabel("СКО от эталона, мм/с")
    ax.set_xticks(ns[::2])
    plots.save(fig, f"{out}/03_ema_sweep.png")
    # EMA с большим N — наглядно показывает запаздывание
    ema10 = EMA(10).apply(res.raw)
    plots.line_plot(f"{out}/04_ema_lag.png", "EMA с N = 10: шум подавлен, но сигнал запаздывает и теряет амплитуду", t,
                    [(ema10, "EMA, N = 10", C2, 1.8), (res.clean, "эталон", C1, 1.2)], xlim=WIN)
    plots.line_plot(f"{out}/05_fir.png", f"КИХ-фильтр: число коэффициентов {cfg.fir_taps}, срез {ru(cfg.cutoff)} Гц", t,
                    [(res.raw, "до обработки", GRAY, 1.0),
                     (res.fir_aligned, "после КИХ-фильтра (с учётом задержки)", C3, 1.8),
                     (res.clean, "эталон", C1, 1.2)], xlim=WIN)
    plots.line_plot(f"{out}/05b_fir_delay.png", f"Выход КИХ-фильтра без компенсации задержки: задержка {ru(res.metrics['fir_delay_s'])} с", t,
                    [(res.fir, "выход фильтра y_n", C3, 1.8), (res.clean, "эталон", C1, 1.2)], xlim=(0, 5))
    f, h = FIRFilter(res.fir_coeffs).frequency_response(cfg.fs_hz)
    fig, ax = plt.subplots()
    ax.plot(f, h, color=C3)
    for fk in cfg.frequencies:
        ax.axvline(fk, color=C1, lw=1, ls=":")
    ax.annotate("частоты гармоник сигнала", (cfg.frequencies[-1], 0.5), textcoords="offset points",
                xytext=(6, 0), color=plots.INK2)
    ax.set_title("АЧХ КИХ-фильтра", loc="left")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Коэффициент передачи")
    plots.save(fig, f"{out}/06_fir_response.png")
    # реальное время: проверка блока синхронизации
    sensor, cond = build_sensor(cfg)
    acq = Acquirer(sensor, cond, ADC(cfg.adc_bits), cfg.fs_hz, RingBuffer(64), RealClock())
    acq.run(40)
    j = np.array(acq.jitter) * 1e3
    R["lr2"] = {
        "ema_n": res.ema_n, "ema_alpha": 2 / (res.ema_n + 1),
        "ema_table": res.ema_table,
        "rmse_raw": res.metrics["rmse_raw"], "rmse_ema": res.metrics["rmse_ema"],
        "rmse_fir": res.metrics["rmse_fir"], "rmse_ema10": rmse(ema10[31:], res.clean[31:]),
        "fir_delay_s": res.metrics["fir_delay_s"], "fir_taps": cfg.fir_taps, "cutoff": cfg.cutoff,
        "fir_coeffs": [round(float(b), 6) for b in res.fir_coeffs],
        "noise_std": res.metrics["noise_std"], "n": res.metrics["n"],
        "rt_samples": 40, "rt_jitter_mean_ms": float(np.mean(j)), "rt_jitter_max_ms": float(np.max(j)),
        "rt_buffer_capacity": 64, "dropped": res.dropped,
        "first_samples": [(int(i), round(float(tt), 2), int(c), round(float(v), 4))
                          for i, tt, c, v in zip(range(8), res.t, res.codes, res.raw)],
    }


def lr3(cfg, res, out, R):
    sensor, cond = build_sensor(cfg)
    t_fine = np.arange(0, 3, 0.001)
    x_fine = sensor.clean(t_fine)
    t_s = ADC.sample_times(cfg.fs_hz, 3)
    x_s = sensor.clean(t_s)
    fig, ax = plt.subplots()
    ax.plot(t_fine, x_fine, color=C1, label="аналоговый сигнал")
    ax.vlines(t_s, 0, x_s, color=C2, lw=1)
    ax.plot(t_s, x_s, "o", color=C2, ms=4, label=f"отсчёты, fs = {cfg.fs_hz:g} Гц")
    ax.set_title("Дискретизация по времени", loc="left")
    ax.set_xlabel("Время, с"); ax.set_ylabel("Виброскорость, мм/с")
    ax.legend(loc="upper right", ncol=2)
    plots.save(fig, f"{out}/01_sampling.png")

    # квантование: грубый 4-битный АЦП, чтобы ступеньки были видны
    adc4 = ADC(4, cfg.v_ref)
    v = cond.to_volts(x_fine)
    q4 = cond.to_units(adc4.code_to_volts(adc4.quantize(v)))
    fig, ax = plt.subplots()
    ax.plot(t_fine, x_fine, color=C1, label="аналоговый сигнал")
    ax.plot(t_fine, q4, color=C2, lw=1.4, label="после квантования, 4 бита")
    ax.set_title("Квантование по уровню (для наглядности — 4-битный АЦП, 16 уровней)", loc="left")
    ax.set_xlabel("Время, с"); ax.set_ylabel("Виброскорость, мм/с")
    ax.legend(loc="upper right", ncol=2)
    plots.save(fig, f"{out}/02_quantization.png")

    # ОСШ квантования от разрядности
    t_long = ADC.sample_times(cfg.fs_hz, 200)
    xc = sensor.clean(t_long)
    rows = []
    for bits in range(4, 17, 2):
        adc = ADC(bits, cfg.v_ref)
        xq = cond.to_units(adc.code_to_volts(adc.quantize(cond.to_volts(xc))))
        e = xq - xc
        snr = 10 * np.log10(np.mean(xc ** 2) / np.mean(e ** 2))
        rows.append((bits, float(snr), adc.theoretical_snr_db(), float(adc.lsb * 1e3),
                     float(np.max(np.abs(e))), float(adc.lsb / cond.gain / 2)))
    fig, ax = plt.subplots()
    ax.plot([r[0] for r in rows], [r[1] for r in rows], color=C2, marker="o", ms=5, label="измерено на модели")
    ax.plot([r[0] for r in rows], [r[2] for r in rows], color=C1, ls="--", label="теория: 6,02·N + 1,76 дБ")
    ax.set_title("Отношение сигнал/шум квантования", loc="left")
    ax.set_xlabel("Разрядность АЦП N, бит"); ax.set_ylabel("ОСШ, дБ")
    ax.legend(loc="upper left")
    plots.save(fig, f"{out}/03_snr_bits.png")

    # наложение спектров при fs < 2*Fmax
    fk = cfg.f_max
    fs_bad = round(1.25 * fk, 3)          # заведомо меньше 2·Fmax (для варианта 3 — 3 Гц)
    alias = abs(fk - round(fk / fs_bad) * fs_bad)
    tb = np.arange(0, 5, 1 / fs_bad)
    fig, ax = plt.subplots()
    t5 = np.arange(0, 5, 0.001)
    ax.plot(t5, np.sin(2 * np.pi * fk * t5), color=C1, lw=1.2, label=f"гармоника {ru(fk)} Гц")
    ax.plot(t5, np.sin(2 * np.pi * (fk - round(fk / fs_bad) * fs_bad) * t5),
            color=C2, lw=1.8, ls="--", label=f"что «видит» АЦП: {ru(round(alias, 3))} Гц")
    ax.plot(tb, np.sin(2 * np.pi * fk * tb), "o", color=plots.INK, ms=5, label=f"отсчёты, fs = {fs_bad:g} Гц")
    ax.set_title(f"Наложение спектров: fs = {ru(fs_bad)} Гц < 2·{ru(fk)} Гц", loc="left")
    ax.set_xlabel("Время, с"); ax.set_ylabel("Амплитуда, отн. ед.")
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    ax.set_ylim(-1.35, 1.6)
    plots.save(fig, f"{out}/04_aliasing.png")

    # спектр до/после фильтра
    def spectrum(x):
        w = np.hanning(len(x))
        X = np.abs(np.fft.rfft((x - np.mean(x)) * w)) * 2 / np.sum(w)
        return np.fft.rfftfreq(len(x), 1 / cfg.fs_hz), X
    f1, X1 = spectrum(res.raw)
    f2, X2 = spectrum(res.fir)
    fig, ax = plt.subplots()
    ax.plot(f1, X1, color=GRAY, lw=1.0, label="до обработки")
    ax.plot(f2, X2, color=C3, lw=1.6, label="после КИХ-фильтра")
    ax.set_yscale("log"); ax.set_ylim(1e-6, 5)
    ax.set_title("Амплитудный спектр сигнала", loc="left")
    ax.set_xlabel("Частота, Гц"); ax.set_ylabel("Амплитуда, мм/с")
    ax.legend(loc="upper right", ncol=2)
    plots.save(fig, f"{out}/05_spectrum.png")
    peaks = []
    for fk_ in cfg.frequencies:
        i = int(np.argmin(np.abs(f1 - fk_)))
        peaks.append((fk_, float(X1[i]), float(X2[i])))
    hf = f1 > 1.4 * cfg.f_max + 1
    noise_db = 20 * np.log10(np.mean(X2[hf]) / np.mean(X1[hf]))

    adc = ADC(cfg.adc_bits, cfg.v_ref)
    R["lr3"] = {
        "snr_rows": rows, "alias_hz": alias, "fs_bad": fs_bad,
        "lsb_mv": adc.lsb * 1e3, "lsb_mm_s": adc.lsb / cond.gain, "gain_v_per_mm_s": cond.gain,
        "levels": adc.levels, "peaks": peaks, "hf_noise_reduction_db": float(noise_db),
        "nyquist": cfg.fs_hz / 2, "codes_minmax": [int(res.codes.min()), int(res.codes.max())],
    }


def lr4(cfg, res, out, R):
    from vibromon.crypto import DecryptionError
    from vibromon.storage import Repository
    db = f"{out}/vibromon.db"
    if os.path.exists(db):
        os.remove(db)
    t0 = time.perf_counter()
    repo = Repository(db, "Demo-passphrase-2026")   # учебный пароль для автоматического построения графиков
    t_kdf = time.perf_counter() - t0
    uid = repo.add_user("efimova", "student@example.com")
    aid = repo.add_address("ул. Промышленная, 1", city="Таганрог", country="Россия",
                           latitude=47.2036, longitude=38.9446, ip="192.168.0.10")
    pid = repo.add_platform("Насосная станция №1", uid, aid)
    sid = repo.add_sensor("Вибродатчик подшипника насоса", "vibration", "мм/с", pid)
    run = repo.start_run(sid, cfg.variant, cfg.fs_hz, cfg.adc_bits, "FIR",
                         f"taps={cfg.fir_taps};fc={cfg.cutoff}")
    d = int(res.metrics["fir_delay_samples"])
    m = len(res.t) - d   # последние d отсчётов ещё не прошли фильтр полностью
    rows = [(i, float(res.t[i]), float(res.raw[i]), float(res.fir_aligned[i])) for i in range(m)]
    t0 = time.perf_counter()
    repo.save_measurements(run, rows)
    t_save = time.perf_counter() - t0
    t0 = time.perf_counter()
    back = repo.read_measurements(run)
    t_read = time.perf_counter() - t0
    max_diff = max(max(abs(a[2] - b[2]), abs(a[3] - b[3])) for a, b in zip(rows, back))
    repo.close()

    con = sqlite3.connect(db)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    counts = {tname: con.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0] for tname in tables}
    sample = [(r[0], r[1], round(r[2], 2), r[3].hex()[:40], len(r[3]))
              for r in con.execute("SELECT id, seq, t_s, value_enc FROM measurements ORDER BY id LIMIT 4")]
    join = con.execute("""
        SELECT u.username, p.name, a.city, s.name, s.uuid, r.id, r.n_samples, r.fs_hz, r.adc_bits
        FROM measurements m JOIN acquisition_runs r ON m.run_id = r.id
        JOIN sensors s ON r.sensor_id = s.id JOIN platforms p ON s.platform_id = p.id
        JOIN users u ON p.owner_id = u.id LEFT JOIN addresses a ON p.address_id = a.id
        LIMIT 1""").fetchone()
    file_bytes = open(db, "rb").read()
    import struct
    leaked = sum(struct.pack("<d", r[3]) in file_bytes for r in rows[:50])
    # подмена шифртекста
    con.execute("UPDATE measurements SET value_enc = (SELECT value_enc FROM measurements WHERE seq = 1) WHERE seq = 0")
    con.commit(); con.close()
    repo = Repository(db, "Demo-passphrase-2026")   # учебный пароль для автоматического построения графиков
    try:
        repo.read_measurements(run); tamper = "не обнаружена"
    except DecryptionError as e:
        tamper = f"DecryptionError: {e}"
    repo.close()
    try:
        Repository(db, "wrong"); wrong = "принят"
    except DecryptionError as e:
        wrong = f"DecryptionError: {e}"

    tb = np.array([b[1] for b in back]); rb = np.array([b[2] for b in back]); vb = np.array([b[3] for b in back])
    plots.line_plot(f"{out}/01_from_db.png", "Сигнал, прочитанный из БД и расшифрованный", tb,
                    [(rb, "raw_enc → до обработки", GRAY, 1.0), (vb, "value_enc → после КИХ-фильтра", C3, 1.8)],
                    xlim=(0, 20))
    R["lr4"] = {
        "tables": counts, "sample": sample, "join": list(join), "t_kdf_ms": t_kdf * 1e3,
        "t_save_ms": t_save * 1e3, "t_read_ms": t_read * 1e3, "n_rows": len(rows), "max_diff": max_diff,
        "plaintext_found_in_file": int(leaked), "tamper": tamper, "wrong_pass": wrong,
        "db_size_kb": os.path.getsize(db) / 1024, "blob_len": sample[0][4],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=3, choices=sorted(VARIANTS))
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    cfg = SystemConfig(variant=a.variant)
    res = acquire_and_process(cfg)
    R = {"variant": cfg.variant, "A": cfg.amplitudes, "F": cfg.frequencies, "fs": cfg.fs_hz,
         "bits": cfg.adc_bits, "duration": cfg.duration_s, "noise_rel": cfg.noise_rel}
    for name in ("lr2", "lr3", "lr4"):
        fn = globals()[name]
        os.makedirs(f"{a.out}/{name}", exist_ok=True)
        fn(cfg, res, f"{a.out}/{name}", R)
    with open(f"{a.out}/results.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in R.items() if k in ("variant", "A", "F")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
