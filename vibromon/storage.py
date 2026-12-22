"""Программная прослойка над SQLite (ЛР № 4).

Схема (см. docs/schema.dbml) — 7 таблиц, 6 из них связаны внешними ключами:
users 1—* platforms 1—1 addresses, platforms 1—* sensors 1—* acquisition_runs
1—* measurements, плюс служебная crypto_meta (параметры KDF и проверка ключа).
Отсчёты шифруются в Repository, поэтому остальная программа работает
с обычными числами и ничего не знает о шифровании.
"""
import sqlite3
import uuid as uuidlib
from datetime import datetime, timezone

from . import crypto

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id        INTEGER PRIMARY KEY,
    username  TEXT    NOT NULL,
    email     TEXT    NOT NULL UNIQUE,
    created   TEXT    NOT NULL,
    active    INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS addresses (
    id        INTEGER PRIMARY KEY,
    line_1    TEXT NOT NULL,
    line_2    TEXT,
    city      TEXT,
    country   TEXT,
    latitude  REAL,
    longitude REAL,
    ip        TEXT
);

CREATE TABLE IF NOT EXISTS platforms (
    id         INTEGER PRIMARY KEY,
    name       TEXT    NOT NULL,
    created    TEXT    NOT NULL,
    owner_id   INTEGER NOT NULL REFERENCES users(id),
    address_id INTEGER UNIQUE REFERENCES addresses(id)      -- 1:1
);

CREATE TABLE IF NOT EXISTS sensors (
    id          INTEGER PRIMARY KEY,
    name        TEXT    NOT NULL,
    uuid        TEXT    NOT NULL UNIQUE,
    kind        TEXT    NOT NULL,
    unit        TEXT    NOT NULL,
    created     TEXT    NOT NULL,
    platform_id INTEGER NOT NULL REFERENCES platforms(id)
);

CREATE TABLE IF NOT EXISTS acquisition_runs (
    id           INTEGER PRIMARY KEY,
    sensor_id    INTEGER NOT NULL REFERENCES sensors(id),
    started      TEXT    NOT NULL,
    variant      INTEGER NOT NULL,
    fs_hz        REAL    NOT NULL,
    adc_bits     INTEGER NOT NULL,
    filter_type  TEXT    NOT NULL,
    filter_param TEXT    NOT NULL,
    n_samples    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS measurements (
    id        INTEGER PRIMARY KEY,
    run_id    INTEGER NOT NULL REFERENCES acquisition_runs(id) ON DELETE CASCADE,
    seq       INTEGER NOT NULL,
    t_s       REAL    NOT NULL,
    created   TEXT    NOT NULL,
    raw_enc   BLOB    NOT NULL,     -- AES-256-GCM: значение до обработки
    value_enc BLOB    NOT NULL,     -- AES-256-GCM: значение после обработки
    UNIQUE (run_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_measurements_run ON measurements(run_id);

CREATE TABLE IF NOT EXISTS crypto_meta (
    id        INTEGER PRIMARY KEY CHECK (id = 1),
    kdf       TEXT    NOT NULL,
    salt      BLOB    NOT NULL,
    n         INTEGER NOT NULL,
    r         INTEGER NOT NULL,
    p         INTEGER NOT NULL,
    key_check BLOB    NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Repository:
    def __init__(self, path, passphrase):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        try:
            self.cipher = self._init_crypto(passphrase)
        except BaseException:
            self.conn.close()      # неверный пароль: файл БД не должен оставаться открытым
            raise

    # --- ключ ---------------------------------------------------------
    def _init_crypto(self, passphrase):
        row = self.conn.execute("SELECT * FROM crypto_meta WHERE id = 1").fetchone()
        if row is None:
            salt = crypto.new_salt()
            key = crypto.derive_key(passphrase, salt)
            cipher = crypto.ValueCipher(key)
            check = cipher.encrypt_bytes(crypto.KEY_CHECK_PLAINTEXT, b"key-check")
            p = crypto.KDF_PARAMS
            with self.conn:
                self.conn.execute(
                    "INSERT INTO crypto_meta VALUES (1, 'scrypt', ?, ?, ?, ?, ?)",
                    (salt, p["n"], p["r"], p["p"], check))
            return cipher
        key = crypto.derive_key(passphrase, row["salt"], row["n"], row["r"], row["p"])
        cipher = crypto.ValueCipher(key)
        cipher.decrypt_bytes(row["key_check"], b"key-check")   # DecryptionError при неверном пароле
        return cipher

    # --- справочники ----------------------------------------------------
    def add_user(self, username, email):
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO users (username, email, created) VALUES (?, ?, ?)",
                (username, email, _now()))
        return cur.lastrowid

    def add_address(self, line_1, city=None, country=None, latitude=None, longitude=None, ip=None, line_2=None):
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO addresses (line_1, line_2, city, country, latitude, longitude, ip) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (line_1, line_2, city, country, latitude, longitude, ip))
        return cur.lastrowid

    def add_platform(self, name, owner_id, address_id=None):
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO platforms (name, created, owner_id, address_id) VALUES (?, ?, ?, ?)",
                (name, _now(), owner_id, address_id))
        return cur.lastrowid

    def add_sensor(self, name, kind, unit, platform_id):
        sensor_uuid = str(uuidlib.uuid4())
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO sensors (name, uuid, kind, unit, created, platform_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (name, sensor_uuid, kind, unit, _now(), platform_id))
        return cur.lastrowid

    def sensor_uuid(self, sensor_id):
        return self.conn.execute("SELECT uuid FROM sensors WHERE id = ?", (sensor_id,)).fetchone()[0]

    # --- измерения ------------------------------------------------------
    def start_run(self, sensor_id, variant, fs_hz, adc_bits, filter_type, filter_param):
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO acquisition_runs (sensor_id, started, variant, fs_hz, adc_bits, "
                "filter_type, filter_param) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sensor_id, _now(), variant, fs_hz, adc_bits, filter_type, str(filter_param)))
        return cur.lastrowid

    def save_measurements(self, run_id, rows):
        """rows: итерируемое из (seq, t_s, raw, value). Пишется одной транзакцией."""
        run = self.conn.execute("SELECT sensor_id FROM acquisition_runs WHERE id = ?", (run_id,)).fetchone()
        s_uuid = self.sensor_uuid(run["sensor_id"])
        created = _now()
        payload = [
            (run_id, seq, t, created,
             self.cipher.encrypt_float(raw, crypto.make_aad(s_uuid, run_id, seq, "raw")),
             self.cipher.encrypt_float(val, crypto.make_aad(s_uuid, run_id, seq, "value")))
            for seq, t, raw, val in rows
        ]
        with self.conn:
            self.conn.executemany(
                "INSERT INTO measurements (run_id, seq, t_s, created, raw_enc, value_enc) "
                "VALUES (?, ?, ?, ?, ?, ?)", payload)
            self.conn.execute(
                "UPDATE acquisition_runs SET n_samples = "
                "(SELECT COUNT(*) FROM measurements WHERE run_id = ?) WHERE id = ?", (run_id, run_id))
        return len(payload)

    def read_measurements(self, run_id):
        """Возвращает список (seq, t_s, raw, value) с расшифрованными значениями."""
        run = self.conn.execute("SELECT sensor_id FROM acquisition_runs WHERE id = ?", (run_id,)).fetchone()
        s_uuid = self.sensor_uuid(run["sensor_id"])
        out = []
        for r in self.conn.execute(
                "SELECT seq, t_s, raw_enc, value_enc FROM measurements WHERE run_id = ? ORDER BY seq", (run_id,)):
            out.append((r["seq"], r["t_s"],
                        self.cipher.decrypt_float(r["raw_enc"], crypto.make_aad(s_uuid, run_id, r["seq"], "raw")),
                        self.cipher.decrypt_float(r["value_enc"], crypto.make_aad(s_uuid, run_id, r["seq"], "value"))))
        return out

    def close(self):
        self.conn.close()
