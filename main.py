"""Точка входа: полный цикл работы системы мониторинга вибрации.

Пример:
    python main.py --variant 3                            # спросит парольную фразу
    python main.py --variant 3 --realtime --duration 10   # опрос в реальном времени

Парольную фразу можно передать и через переменную окружения VIBROMON_PASSPHRASE —
это допущение для автоматических запусков в учебном проекте: переменные окружения
видны другим процессам того же пользователя, в реальной системе так делать не следует.
"""
import argparse
import getpass
import os
import sys

from vibromon.acquisition import RealClock
from vibromon.config import VARIANTS, SystemConfig
from vibromon.crypto import DecryptionError, check_passphrase
from vibromon.pipeline import acquire_and_process
from vibromon.storage import Repository


def main():
    ap = argparse.ArgumentParser(description="Мониторинг вибрации: сбор, обработка, защищённое хранение")
    ap.add_argument("--variant", type=int, default=3, choices=sorted(VARIANTS))
    ap.add_argument("--fs", type=float, default=20.0, help="частота дискретизации, Гц")
    ap.add_argument("--bits", type=int, default=12, help="разрядность АЦП")
    ap.add_argument("--duration", type=float, default=40.0, help="длительность записи, с")
    ap.add_argument("--db", default="data/vibromon.db")
    ap.add_argument("--realtime", action="store_true", help="опрашивать датчик в реальном времени")
    args = ap.parse_args()

    cfg = SystemConfig(variant=args.variant, fs_hz=args.fs, adc_bits=args.bits,
                       duration_s=args.duration, db_path=args.db)
    errors = cfg.validate()
    if errors:
        sys.exit("Ошибка: " + "\nОшибка: ".join(errors))
    try:
        passphrase = os.environ.get("VIBROMON_PASSPHRASE") or getpass.getpass("Парольная фраза БД: ")
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nОшибка: парольная фраза не введена.")
    try:
        check_passphrase(passphrase)
    except ValueError as e:
        sys.exit(f"Ошибка: {e}.")

    # пароль проверяем сразу, до приёма сигнала: с неверным паролем работать незачем
    os.makedirs(os.path.dirname(cfg.db_path) or ".", exist_ok=True)
    try:
        repo = Repository(cfg.db_path, passphrase)
    except DecryptionError:
        sys.exit("Ошибка: неверная парольная фраза (или данные в БД были изменены).")

    res = acquire_and_process(cfg, RealClock() if args.realtime else None)
    m = res.metrics
    print(f"Вариант {cfg.variant}: A={cfg.amplitudes}, F={cfg.frequencies} Гц")
    print(f"Принято отсчётов: {m['n']} (обработано пакетами: {res.batches}), потеряно в буфере: {res.dropped}, "
          f"макс. отклонение момента опроса: {res.max_jitter * 1e3:.2f} мс")
    print(f"СКО от эталона: без обработки {m['rmse_raw']:.3f}, EMA(N={res.ema_n}) {m['rmse_ema']:.3f}, "
          f"КИХ {m['rmse_fir']:.3f} мм/с")
    sensor = repo.conn.execute("SELECT id FROM sensors LIMIT 1").fetchone()
    if sensor is None:              # первый запуск: заполняем справочники
        uid = repo.add_user("efimova", "student@example.com")
        aid = repo.add_address("ул. Промышленная, 1", city="Таганрог", country="Россия",
                               latitude=47.2036, longitude=38.9446, ip="192.168.0.10")
        pid = repo.add_platform("Насосная станция №1", uid, aid)
        sid = repo.add_sensor("Вибродатчик подшипника насоса", "vibration", "мм/с", pid)
    else:
        sid = sensor[0]

    run_id = repo.start_run(sid, cfg.variant, cfg.fs_hz, cfg.adc_bits, "FIR", f"taps={cfg.fir_taps};fc={cfg.cutoff}")
    n_rows = len(res.t) - res.metrics["fir_delay_samples"]   # хвост ещё не прошёл фильтр
    rows = [(i, float(res.t[i]), float(res.raw[i]), float(res.fir_aligned[i])) for i in range(n_rows)]
    repo.save_measurements(run_id, rows)
    try:
        back = repo.read_measurements(run_id)
    except DecryptionError:
        sys.exit("Ошибка: данные в БД были изменены (не прошла проверка тега GCM).")
    ok = all(abs(a[2] - b[2]) < 1e-12 and abs(a[3] - b[3]) < 1e-12 for a, b in zip(rows, back))
    print(f"Сессия {run_id}: записано {len(rows)} зашифрованных отсчётов, "
          f"прочитано и расшифровано {len(back)}, совпадение: {'да' if ok else 'НЕТ'}")
    repo.close()


if __name__ == "__main__":
    main()
