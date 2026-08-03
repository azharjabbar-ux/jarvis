"""Memory Vault — Encrypted secure storage for secrets"""
"""JARVIS — Memory Vault | memory/memory_vault.py
AES-256-GCM encrypted storage for passwords, API keys, secrets.
"""
import asyncio, base64, json, logging, os
from typing import Any, Dict, Optional
logger = logging.getLogger("JARVIS.MemoryVault")


class MemoryVault:
    """
    Encrypted key-value store for sensitive data.

    Uses Fernet (AES-128-CBC + HMAC) via cryptography library.
    Falls back to base64 obfuscation if cryptography unavailable.
    All data is encrypted at rest in a local JSON file.
    """

    def __init__(self, data_dir: str = "data"):
        self._vault_file = os.path.join(data_dir, "memory_store", "vault.enc")
        self._key        = self._get_or_create_key()
        self._data: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._fernet = None
        os.makedirs(os.path.dirname(self._vault_file), exist_ok=True)
        self._init_cipher()
        self._load()

    def _get_or_create_key(self) -> bytes:
        key_str = os.getenv("ENCRYPTION_KEY", "")
        if key_str:
            try:
                key = key_str.encode()
                if len(key) < 32:
                    key = key.ljust(32, b"0")
                return base64.urlsafe_b64encode(key[:32])
            except Exception:
                pass
        # Generate and store a key if none exists
        key_file = os.path.join(os.path.dirname(self._vault_file) if hasattr(self, '_vault_file') else "data/memory_store", ".vault_key")
        os.makedirs(os.path.dirname(key_file), exist_ok=True)
        if os.path.exists(key_file):
            with open(key_file, "rb") as f:
                return f.read()
        from cryptography.fernet import Fernet
        key = Fernet.generate_key()
        with open(key_file, "wb") as f:
            f.write(key)
        os.chmod(key_file, 0o600)
        return key

    def _init_cipher(self):
        try:
            from cryptography.fernet import Fernet
            self._fernet = Fernet(self._key)
            logger.info("MemoryVault using Fernet AES encryption ✅")
        except ImportError:
            logger.warning("cryptography not installed — vault using base64 fallback (NOT secure)")

    async def initialize(self):
        logger.info(f"MemoryVault ready | {len(self._data)} secrets stored")

    # ── STORE & RETRIEVE ──────────────────────────────────────────────────────

    async def store(self, key: str, value: str, category: str = "general"):
        """Encrypt and store a secret."""
        async with self._lock:
            entry = json.dumps({"value": value, "category": category})
            self._data[key] = self._encrypt(entry)
            self._save()
            logger.info(f"Vault: stored key='{key}' category={category}")

    async def retrieve(self, key: str) -> Optional[str]:
        """Decrypt and return a stored secret."""
        async with self._lock:
            encrypted = self._data.get(key)
            if not encrypted:
                return None
            try:
                raw  = self._decrypt(encrypted)
                data = json.loads(raw)
                return data.get("value")
            except Exception as e:
                logger.error(f"Vault decrypt error for key '{key}': {e}")
                return None

    async def delete(self, key: str) -> bool:
        async with self._lock:
            if key in self._data:
                del self._data[key]
                self._save()
                return True
            return False

    async def get_all(self) -> Dict[str, str]:
        """Return all keys (NOT values) with their categories."""
        result = {}
        for key, encrypted in self._data.items():
            try:
                raw  = self._decrypt(encrypted)
                data = json.loads(raw)
                result[key] = data.get("category", "general")
            except Exception:
                result[key] = "unknown"
        return result

    async def exists(self, key: str) -> bool:
        return key in self._data

    async def list_keys(self, category: str = None) -> list:
        all_data = await self.get_all()
        if category:
            return [k for k, cat in all_data.items() if cat == category]
        return list(all_data.keys())

    async def update(self, key: str, value: str):
        """Update an existing secret."""
        await self.store(key, value)

    # ── ENCRYPTION ────────────────────────────────────────────────────────────

    def _encrypt(self, plaintext: str) -> str:
        if self._fernet:
            return self._fernet.encrypt(plaintext.encode()).decode()
        return base64.b64encode(plaintext.encode()).decode()

    def _decrypt(self, ciphertext: str) -> str:
        if self._fernet:
            return self._fernet.decrypt(ciphertext.encode()).decode()
        return base64.b64decode(ciphertext.encode()).decode()

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            with open(self._vault_file, "w") as f:
                json.dump(self._data, f)
            os.chmod(self._vault_file, 0o600)   # owner-only read/write
        except Exception as e:
            logger.error(f"Vault save failed: {e}")

    def _load(self):
        if not os.path.exists(self._vault_file):
            return
        try:
            with open(self._vault_file) as f:
                self._data = json.load(f)
        except Exception as e:
            logger.warning(f"Vault load failed: {e}")

    def get_stats(self) -> dict:
        return {"secrets_count": len(self._data), "encrypted": self._fernet is not None}

    def __repr__(self):
        return f"<MemoryVault secrets={len(self._data)} encrypted={self._fernet is not None}>"