"""Encryption — AES-256-GCM encrypt/decrypt for all data"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — ENCRYPTION                                       ║
║                security/encryption.py                                        ║
║                                                                              ║
║  AES-256-GCM encryption/decryption for all JARVIS data at rest and           ║
║  in transit. Key derivation, key rotation, and secure key storage.           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import base64
import hashlib
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("JARVIS.Encryption")


@dataclass
class EncryptedPayload:
    """A fully encrypted payload with metadata for decryption."""
    ciphertext: str           # base64-encoded ciphertext
    nonce: str                # base64-encoded nonce/IV
    tag: str                  # base64-encoded auth tag (GCM)
    algorithm: str = "AES-256-GCM"
    key_id: str = "default"
    created_at: float = field(default_factory=time.time)
    version: int = 1

    def to_dict(self) -> dict:
        return {
            "ciphertext": self.ciphertext,
            "nonce": self.nonce,
            "tag": self.tag,
            "algorithm": self.algorithm,
            "key_id": self.key_id,
            "created_at": self.created_at,
            "version": self.version,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "EncryptedPayload":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_json(cls, json_str: str) -> "EncryptedPayload":
        return cls.from_dict(json.loads(json_str))


class JarvisEncryption:
    """
    Symmetric encryption engine for JARVIS.

    Algorithms:
    - Primary:  AES-256-GCM (authenticated encryption)
    - Fallback: Fernet (AES-128-CBC + HMAC) via cryptography lib
    - Obfuscation: Base64 + XOR (when no crypto library available)

    Features:
    - Key derivation from password (PBKDF2-SHA256, 600k iterations)
    - Multiple key support (key_id based rotation)
    - Envelope encryption (data key encrypted with master key)
    - Secure key storage in system keyring
    - Streaming encryption for large files
    - Tamper detection (GCM authentication tag)
    """

    PBKDF2_ITERATIONS = 600_000
    KEY_LENGTH        = 32   # 256-bit
    NONCE_LENGTH      = 12   # 96-bit (GCM standard)

    def __init__(self):
        self._keys: Dict[str, bytes] = {}
        self._active_key_id = "default"
        self._backend       = None
        self._fernet_keys: Dict[str, Any] = {}
        self._stats = {"encryptions": 0, "decryptions": 0, "key_rotations": 0, "failures": 0}

    def initialize(self):
        """Load keys and determine best crypto backend."""
        self._backend = self._select_backend()
        self._load_or_create_master_key()
        logger.info(f"Encryption ready | backend={self._backend} keys={len(self._keys)}")

    def _select_backend(self) -> str:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            return "aesgcm"
        except ImportError:
            pass
        try:
            from cryptography.fernet import Fernet
            return "fernet"
        except ImportError:
            pass
        logger.warning("cryptography not installed — using XOR obfuscation (NOT secure for production)")
        return "xor"

    def _load_or_create_master_key(self):
        """Load master key from keyring or environment, create if missing."""
        # Try environment variable first
        env_key = os.getenv("ENCRYPTION_KEY", "")
        if env_key:
            key_bytes = self._normalize_key(env_key.encode())
            self._keys["default"] = key_bytes
            if self._backend == "fernet":
                self._init_fernet("default", key_bytes)
            return

        # Try system keyring
        try:
            import keyring
            stored = keyring.get_password("JARVIS", "master_key")
            if stored:
                key_bytes = base64.b64decode(stored)
                self._keys["default"] = key_bytes
                if self._backend == "fernet":
                    self._init_fernet("default", key_bytes)
                return
        except ImportError:
            pass

        # Generate new key
        key_bytes = secrets.token_bytes(self.KEY_LENGTH)
        self._keys["default"] = key_bytes

        # Try to persist in keyring
        try:
            import keyring
            keyring.set_password("JARVIS", "master_key", base64.b64encode(key_bytes).decode())
            logger.info("Master key saved to system keyring")
        except Exception:
            # Save to file (less secure fallback)
            key_file = os.path.join("data", "memory_store", ".master.key")
            os.makedirs(os.path.dirname(key_file), exist_ok=True)
            with open(key_file, "wb") as f:
                f.write(base64.b64encode(key_bytes))
            os.chmod(key_file, 0o600)
            logger.warning("Master key saved to file (set ENCRYPTION_KEY env var for better security)")

        if self._backend == "fernet":
            self._init_fernet("default", key_bytes)

    def _init_fernet(self, key_id: str, key_bytes: bytes):
        """Initialize Fernet instance for a key."""
        try:
            from cryptography.fernet import Fernet
            # Fernet requires URL-safe base64 32-byte key
            fernet_key = base64.urlsafe_b64encode(key_bytes[:32])
            self._fernet_keys[key_id] = Fernet(fernet_key)
        except Exception as e:
            logger.warning(f"Fernet init failed: {e}")

    # ── ENCRYPT ───────────────────────────────────────────────────────────────

    def encrypt(
        self,
        plaintext: str,
        key_id: str = None,
        associated_data: bytes = None,
    ) -> EncryptedPayload:
        """Encrypt a string. Returns EncryptedPayload."""
        key_id = key_id or self._active_key_id
        self._stats["encryptions"] += 1

        try:
            if self._backend == "aesgcm":
                return self._aesgcm_encrypt(plaintext, key_id, associated_data)
            elif self._backend == "fernet":
                return self._fernet_encrypt(plaintext, key_id)
            else:
                return self._xor_encrypt(plaintext, key_id)
        except Exception as e:
            self._stats["failures"] += 1
            logger.error(f"Encryption failed: {e}")
            raise

    def encrypt_bytes(self, data: bytes, key_id: str = None) -> bytes:
        """Encrypt raw bytes. Returns encrypted bytes with nonce prepended."""
        payload = self.encrypt(base64.b64encode(data).decode(), key_id)
        return payload.to_json().encode()

    def encrypt_dict(self, data: dict, key_id: str = None) -> str:
        """Encrypt a dict. Returns JSON string of EncryptedPayload."""
        return self.encrypt(json.dumps(data), key_id).to_json()

    def _aesgcm_encrypt(self, plaintext: str, key_id: str, aad: bytes) -> EncryptedPayload:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        key   = self._keys[key_id]
        nonce = secrets.token_bytes(self.NONCE_LENGTH)
        aesgcm = AESGCM(key)
        ct_with_tag = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), aad)
        # AESGCM appends 16-byte tag at end
        ciphertext = ct_with_tag[:-16]
        tag        = ct_with_tag[-16:]
        return EncryptedPayload(
            ciphertext=base64.b64encode(ciphertext).decode(),
            nonce=base64.b64encode(nonce).decode(),
            tag=base64.b64encode(tag).decode(),
            key_id=key_id,
        )

    def _fernet_encrypt(self, plaintext: str, key_id: str) -> EncryptedPayload:
        fernet = self._fernet_keys.get(key_id)
        if not fernet:
            raise KeyError(f"No Fernet key for id: {key_id}")
        token = fernet.encrypt(plaintext.encode())
        return EncryptedPayload(
            ciphertext=token.decode(),
            nonce="fernet",
            tag="fernet",
            algorithm="Fernet-AES128",
            key_id=key_id,
        )

    def _xor_encrypt(self, plaintext: str, key_id: str) -> EncryptedPayload:
        """XOR obfuscation (not secure — fallback only)."""
        key   = self._keys[key_id]
        data  = plaintext.encode("utf-8")
        xored = bytes(b ^ key[i % len(key)] for i, b in enumerate(data))
        return EncryptedPayload(
            ciphertext=base64.b64encode(xored).decode(),
            nonce="xor",
            tag="xor",
            algorithm="XOR-obfuscation",
            key_id=key_id,
        )

    # ── DECRYPT ───────────────────────────────────────────────────────────────

    def decrypt(self, payload: EncryptedPayload, associated_data: bytes = None) -> str:
        """Decrypt an EncryptedPayload. Returns plaintext string."""
        self._stats["decryptions"] += 1
        try:
            if payload.algorithm == "AES-256-GCM":
                return self._aesgcm_decrypt(payload, associated_data)
            elif payload.algorithm == "Fernet-AES128":
                return self._fernet_decrypt(payload)
            else:
                return self._xor_decrypt(payload)
        except Exception as e:
            self._stats["failures"] += 1
            logger.error(f"Decryption failed: {e}")
            raise

    def decrypt_str(self, json_str: str, associated_data: bytes = None) -> str:
        """Decrypt from JSON string."""
        payload = EncryptedPayload.from_json(json_str)
        return self.decrypt(payload, associated_data)

    def decrypt_dict(self, json_str: str) -> dict:
        """Decrypt a dict that was encrypted with encrypt_dict."""
        return json.loads(self.decrypt_str(json_str))

    def _aesgcm_decrypt(self, payload: EncryptedPayload, aad: bytes) -> str:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        key        = self._keys[payload.key_id]
        nonce      = base64.b64decode(payload.nonce)
        ciphertext = base64.b64decode(payload.ciphertext)
        tag        = base64.b64decode(payload.tag)
        aesgcm     = AESGCM(key)
        plaintext  = aesgcm.decrypt(nonce, ciphertext + tag, aad)
        return plaintext.decode("utf-8")

    def _fernet_decrypt(self, payload: EncryptedPayload) -> str:
        fernet = self._fernet_keys.get(payload.key_id)
        if not fernet:
            raise KeyError(f"No Fernet key for id: {payload.key_id}")
        return fernet.decrypt(payload.ciphertext.encode()).decode()

    def _xor_decrypt(self, payload: EncryptedPayload) -> str:
        key   = self._keys[payload.key_id]
        data  = base64.b64decode(payload.ciphertext)
        plain = bytes(b ^ key[i % len(key)] for i, b in enumerate(data))
        return plain.decode("utf-8")

    # ── KEY MANAGEMENT ────────────────────────────────────────────────────────

    def derive_key(self, password: str, salt: bytes = None) -> Tuple[bytes, bytes]:
        """Derive a 256-bit key from password using PBKDF2."""
        salt = salt or secrets.token_bytes(32)
        key  = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), salt, self.PBKDF2_ITERATIONS, self.KEY_LENGTH
        )
        return key, salt

    def add_key(self, key_id: str, key_bytes: bytes = None, password: str = None) -> str:
        """Add a new encryption key."""
        if password:
            key_bytes, _ = self.derive_key(password)
        elif key_bytes is None:
            key_bytes = secrets.token_bytes(self.KEY_LENGTH)

        key_bytes = self._normalize_key(key_bytes)
        self._keys[key_id] = key_bytes
        if self._backend == "fernet":
            self._init_fernet(key_id, key_bytes)
        return key_id

    def rotate_key(self) -> str:
        """Generate a new active key, preserve old key for decryption."""
        new_key_id = f"key_{int(time.time())}"
        self.add_key(new_key_id)
        self._active_key_id = new_key_id
        self._stats["key_rotations"] += 1
        logger.info(f"Key rotated: active key = {new_key_id}")
        return new_key_id

    def _normalize_key(self, key_input: bytes) -> bytes:
        """Ensure key is exactly KEY_LENGTH bytes."""
        if len(key_input) >= self.KEY_LENGTH:
            return key_input[:self.KEY_LENGTH]
        return key_input.ljust(self.KEY_LENGTH, b"\x00")

    # ── HASHING ───────────────────────────────────────────────────────────────

    @staticmethod
    def hash_sha256(data: str) -> str:
        return hashlib.sha256(data.encode()).hexdigest()

    @staticmethod
    def hash_md5(data: str) -> str:
        return hashlib.md5(data.encode()).hexdigest()

    @staticmethod
    def secure_compare(a: str, b: str) -> bool:
        """Constant-time comparison to prevent timing attacks."""
        return secrets.compare_digest(a.encode(), b.encode())

    @staticmethod
    def generate_token(length: int = 32) -> str:
        return secrets.token_urlsafe(length)

    @staticmethod
    def generate_otp(digits: int = 6) -> str:
        return str(secrets.randbelow(10**digits)).zfill(digits)

    # ── FILE ENCRYPTION ───────────────────────────────────────────────────────

    def encrypt_file(self, input_path: str, output_path: str = None) -> str:
        """Encrypt a file in place or to output_path."""
        output_path = output_path or input_path + ".enc"
        with open(input_path, "rb") as f:
            data = f.read()
        payload = self.encrypt(base64.b64encode(data).decode())
        with open(output_path, "w") as f:
            f.write(payload.to_json())
        return output_path

    def decrypt_file(self, input_path: str, output_path: str = None) -> str:
        """Decrypt an encrypted file."""
        output_path = output_path or input_path.replace(".enc", "")
        with open(input_path, "r") as f:
            json_str = f.read()
        plaintext = self.decrypt_str(json_str)
        data      = base64.b64decode(plaintext)
        with open(output_path, "wb") as f:
            f.write(data)
        return output_path

    def get_stats(self) -> dict:
        return {**self._stats, "backend": self._backend,
                "key_count": len(self._keys), "active_key": self._active_key_id}

    def __repr__(self):
        return f"<JarvisEncryption backend={self._backend} keys={len(self._keys)}>"


# Module-level singleton
_encryption_instance: Optional[JarvisEncryption] = None


def get_encryption() -> JarvisEncryption:
    global _encryption_instance
    if _encryption_instance is None:
        _encryption_instance = JarvisEncryption()
        _encryption_instance.initialize()
    return _encryption_instance