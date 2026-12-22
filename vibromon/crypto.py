"""Блок защиты информации (ЛР № 4).

* Ключ 256 бит выводится из парольной фразы функцией scrypt; соль хранится
  в БД, сам ключ — нигде (ни в БД, ни в файле рядом с ней).
* Каждое значение шифруется AES-256-GCM со своим случайным 96-битным nonce.
  GCM — аутентифицированный режим: любое изменение шифртекста в БД
  обнаруживается при расшифровке.
* В качестве связанных данных (AAD) передаются uuid датчика, номер сессии,
  номер отсчёта и имя поля: шифртекст нельзя незаметно переставить
  в другую строку или столбец.
"""
import os
import struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

KDF_PARAMS = {"n": 2 ** 14, "r": 8, "p": 1}
NONCE_LEN = 12
KEY_CHECK_PLAINTEXT = b"vibromon-key-check"
MIN_PASSPHRASE_LEN = 8


def check_passphrase(passphrase: str) -> None:
    """Проверка парольной фразы, вводимой пользователем: не короче MIN_PASSPHRASE_LEN символов."""
    if len(passphrase) < MIN_PASSPHRASE_LEN:
        raise ValueError(f"парольная фраза должна быть не короче {MIN_PASSPHRASE_LEN} символов")


class DecryptionError(Exception):
    """Неверный ключ или данные в БД были изменены."""


def derive_key(passphrase: str, salt: bytes, n=KDF_PARAMS["n"], r=KDF_PARAMS["r"], p=KDF_PARAMS["p"]) -> bytes:
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase.encode("utf-8"))


def new_salt() -> bytes:
    return os.urandom(16)


class ValueCipher:
    """Шифрование чисел с плавающей точкой (float64) для записи в БД."""

    def __init__(self, key: bytes):
        if len(key) != 32:
            raise ValueError("Нужен 256-битный ключ")
        self._aead = AESGCM(key)

    def encrypt_bytes(self, data: bytes, aad: bytes = b"") -> bytes:
        nonce = os.urandom(NONCE_LEN)
        return nonce + self._aead.encrypt(nonce, data, aad)

    def decrypt_bytes(self, blob: bytes, aad: bytes = b"") -> bytes:
        try:
            return self._aead.decrypt(blob[:NONCE_LEN], blob[NONCE_LEN:], aad)
        except InvalidTag as exc:
            raise DecryptionError("Неверный ключ или повреждённые данные") from exc

    def encrypt_float(self, value: float, aad: bytes = b"") -> bytes:
        return self.encrypt_bytes(struct.pack("<d", float(value)), aad)

    def decrypt_float(self, blob: bytes, aad: bytes = b"") -> float:
        return struct.unpack("<d", self.decrypt_bytes(blob, aad))[0]


def make_aad(sensor_uuid: str, run_id: int, seq: int, field: str) -> bytes:
    return f"{sensor_uuid}|{run_id}|{seq}|{field}".encode()
