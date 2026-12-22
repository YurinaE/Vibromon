"""Тесты ЛР 4: база данных и шифрование."""
import sqlite3

import pytest

from vibromon.crypto import DecryptionError, check_passphrase
from vibromon.storage import Repository


def test_repository_roundtrip_and_encryption(tmp_path):
    db = tmp_path / "t.db"
    repo = Repository(str(db), "pass")
    uid = repo.add_user("u", "u@example.com")
    aid = repo.add_address("addr")
    pid = repo.add_platform("p", uid, aid)
    sid = repo.add_sensor("s", "vibration", "мм/с", pid)
    run = repo.start_run(sid, 3, 20.0, 12, "FIR", "x")
    rows = [(i, i / 20, 1.5 * i, -0.25 * i) for i in range(10)]
    repo.save_measurements(run, rows)
    assert repo.read_measurements(run) == rows
    # в поле raw_enc нет открытого значения
    raw = sqlite3.connect(str(db)).execute("SELECT raw_enc FROM measurements WHERE seq=2").fetchone()[0]
    assert b"\x00\x00\x00\x00\x00\x00\x08@" not in raw     # 3.0 в формате float64
    repo.close()
    with pytest.raises(DecryptionError):
        Repository(str(db), "wrong")


def test_tampering_is_detected(tmp_path):
    db = tmp_path / "t.db"
    repo = Repository(str(db), "pass")
    uid = repo.add_user("u", "u@example.com")
    pid = repo.add_platform("p", uid)
    sid = repo.add_sensor("s", "vibration", "мм/с", pid)
    run = repo.start_run(sid, 3, 20.0, 12, "FIR", "x")
    repo.save_measurements(run, [(0, 0.0, 1.0, 1.0), (1, 0.05, 2.0, 2.0)])
    # злоумышленник меняет местами шифртексты двух строк
    c = repo.conn
    a = c.execute("SELECT value_enc FROM measurements WHERE seq=0").fetchone()[0]
    b = c.execute("SELECT value_enc FROM measurements WHERE seq=1").fetchone()[0]
    c.execute("UPDATE measurements SET value_enc=? WHERE seq=0", (b,))
    c.execute("UPDATE measurements SET value_enc=? WHERE seq=1", (a,))
    with pytest.raises(DecryptionError):
        repo.read_measurements(run)


def test_foreign_keys_enforced(tmp_path):
    repo = Repository(str(tmp_path / "t.db"), "pass")
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_sensor("s", "vibration", "мм/с", platform_id=999)


def test_short_passphrase_rejected():
    with pytest.raises(ValueError):
        check_passphrase("1234567")          # 7 символов — слишком коротко
    check_passphrase("Vibro-2026")           # 10 символов — допустимо
