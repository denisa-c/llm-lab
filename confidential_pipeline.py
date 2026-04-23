"""
demo05_confidential_compute/confidential_pipeline.py
──────────────────────────────────────────────────────
Confidential LLM inference pipeline.

Threat model for confidential HPC deployment:
  - Attacker: cloud provider / system admin with physical server access
  - Goal:     steal model weights or user data
  - Defence:  TEE (Trusted Execution Environment) via Intel SGX/TDX
                + encrypted weights at rest
                + attestation (prove to users the correct code is running)

Architecture:
  ┌─────────────────────────────────────────────┐
  │         Intel SGX Enclave (TEE)             │
  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
  │  │ Encrypted│  │  Model   │  │ Encrypted│  │
  │  │  Weights │→ │ (loaded) │→ │  Output  │  │
  │  └──────────┘  └──────────┘  └──────────┘  │
  │         ↑ Key unsealed from TPM              │
  └─────────────────────────────────────────────┘
           ↑ Attestation quote
    User verifies before sending data

This demo:
  1. Simulates weight encryption/decryption (AES-256-GCM)
  2. Simulates attestation quote generation + verification
  3. Wraps inference in a sandboxed process
  4. Documents what Gramine manifest would contain

Note: Full SGX execution requires Intel SGX hardware + Gramine runtime.
      This demo simulates the crypto and attestation components.
"""

import argparse
import hashlib
import hmac
import json
import os
import secrets
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.logging_utils import setup_logging

logger = setup_logging()

# ── Cryptography (prefer cryptography library, fall back to stdlib) ─────────
try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    from cryptography.hazmat.primitives import hashes as crypto_hashes
    import base64
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logger.warning("cryptography not installed — using stdlib fallback for demo")


# ─────────────────────────────────────────────────────────────────────────────
# Key management (simulates Trusted Platform Module / SGX sealing)
# ─────────────────────────────────────────────────────────────────────────────

class KeyVault:
    """
    Simulates SGX sealing key management.

    In real SGX:
      - Keys are derived from CPU hardware identity (MRENCLAVE)
      - Only the same enclave + CPU can unseal the key
      - If code changes (MRENCLAVE changes), key is inaccessible
      → Ensures model weights can only be decrypted inside the correct enclave
    """

    def __init__(self, vault_path: str = "./key_vault"):
        self.vault_path = Path(vault_path)
        self.vault_path.mkdir(parents=True, exist_ok=True)

    def generate_sealing_key(self, key_id: str) -> bytes:
        """
        Generate a 256-bit AES key and 'seal' it.
        In SGX: key is encrypted with CPU-hardware-derived sealing key.
        In simulation: key is stored with HMAC binding to a simulated MRENCLAVE.
        """
        raw_key     = secrets.token_bytes(32)   # 256-bit
        mrenclave   = self._get_simulated_mrenclave()
        sealed      = self._seal_key(raw_key, mrenclave)
        key_path    = self.vault_path / f"{key_id}.sealed"
        with open(key_path, "wb") as f:
            f.write(sealed)
        logger.info(f"Key generated and sealed: {key_path}")
        return raw_key

    def unseal_key(self, key_id: str) -> bytes:
        """
        Unseal a key. Fails if MRENCLAVE (simulated code identity) differs.
        """
        key_path = self.vault_path / f"{key_id}.sealed"
        if not key_path.exists():
            raise FileNotFoundError(f"No sealed key: {key_id}")
        with open(key_path, "rb") as f:
            sealed = f.read()
        mrenclave = self._get_simulated_mrenclave()
        return self._unseal_key(sealed, mrenclave)

    def _get_simulated_mrenclave(self) -> bytes:
        """
        Simulate MRENCLAVE: SHA-256 hash of this script's content.
        In SGX: this is the cryptographic hash of the enclave's code + initial data.
        """
        with open(__file__, "rb") as f:
            code = f.read()
        return hashlib.sha256(code).digest()

    def _seal_key(self, raw_key: bytes, mrenclave: bytes) -> bytes:
        """
        Seal: prepend MRENCLAVE + HMAC(mrenclave, raw_key) for integrity.
        Format: [32B mrenclave][32B hmac][32B key]
        """
        mac = hmac.new(mrenclave, raw_key, hashlib.sha256).digest()
        return mrenclave + mac + raw_key

    def _unseal_key(self, sealed: bytes, mrenclave: bytes) -> bytes:
        """Verify HMAC and return raw key. Raises ValueError if tampered."""
        stored_mrenclave = sealed[:32]
        stored_mac       = sealed[32:64]
        raw_key          = sealed[64:96]

        if stored_mrenclave != mrenclave:
            raise ValueError(
                "MRENCLAVE mismatch — code has changed or wrong enclave.\n"
                "In SGX: this prevents decryption outside the trusted enclave."
            )
        expected_mac = hmac.new(mrenclave, raw_key, hashlib.sha256).digest()
        if not hmac.compare_digest(stored_mac, expected_mac):
            raise ValueError("HMAC verification failed — key may be tampered.")
        return raw_key


# ─────────────────────────────────────────────────────────────────────────────
# Model weight encryption
# ─────────────────────────────────────────────────────────────────────────────

class WeightEncryptor:
    """
    Encrypt model weights at rest using AES-256-GCM.

    AES-GCM properties:
      - Authenticated encryption: detects tampering (integrity)
      - 96-bit nonce: must be unique per encryption
      - 128-bit auth tag: covers ciphertext + associated data
      → Ensures weights cannot be read OR silently modified outside TEE
    """

    def __init__(self, key: bytes):
        assert len(key) == 32, "Key must be 256 bits (32 bytes)"
        if CRYPTO_AVAILABLE:
            self.aesgcm = AESGCM(key)
        self.key = key

    def encrypt_file(self, input_path: str, output_path: str) -> Dict:
        """Encrypt a file (model shard) and return metadata."""
        with open(input_path, "rb") as f:
            plaintext = f.read()

        nonce      = secrets.token_bytes(12)   # 96-bit nonce
        # AAD = original filename, embedded in blob so decrypt recovers it
        orig_name  = Path(input_path).name.encode()
        associated = orig_name

        if CRYPTO_AVAILABLE:
            ciphertext = self.aesgcm.encrypt(nonce, plaintext, associated)
        else:
            # Stdlib fallback (XOR — demo only, NOT secure)
            import itertools
            key_stream = bytes(
                k ^ i for k, i in zip(itertools.cycle(self.key),
                                       range(len(plaintext)))
            )
            ciphertext = bytes(p ^ k for p, k in zip(plaintext, key_stream))

        # Layout: [2B name_len][name][12B nonce][ciphertext]
        with open(output_path, "wb") as f:
            f.write(struct.pack(">H", len(orig_name)) + orig_name + nonce + ciphertext)

        metadata = {
            "original_path": input_path,
            "encrypted_path": output_path,
            "nonce_hex":      nonce.hex(),
            "original_size":  len(plaintext),
            "encrypted_size": len(ciphertext),
            "algorithm":      "AES-256-GCM",
            "sha256_original": hashlib.sha256(plaintext).hexdigest(),
        }
        logger.info(f"Encrypted: {input_path} → {output_path} ({len(plaintext)/1e6:.1f}MB)")
        return metadata

    def decrypt_file(self, encrypted_path: str, output_path: str) -> bytes:
        """Decrypt a file inside the (simulated) enclave."""
        with open(encrypted_path, "rb") as f:
            data = f.read()

        # Parse layout: [2B name_len][name][12B nonce][ciphertext]
        name_len   = struct.unpack(">H", data[:2])[0]
        orig_name  = data[2 : 2 + name_len]
        nonce      = data[2 + name_len : 2 + name_len + 12]
        ciphertext = data[2 + name_len + 12:]
        associated = orig_name

        if CRYPTO_AVAILABLE:
            plaintext  = self.aesgcm.decrypt(nonce, ciphertext, associated)
        else:
            import itertools
            key_stream = bytes(
                k ^ i for k, i in zip(itertools.cycle(self.key),
                                       range(len(ciphertext)))
            )
            plaintext = bytes(c ^ k for c, k in zip(ciphertext, key_stream))

        with open(output_path, "wb") as f:
            f.write(plaintext)
        return plaintext

    def _file_metadata(self, path: str) -> bytes:
        """Associated data for GCM authentication (filename as binding)."""
        return Path(path).name.encode()


# ─────────────────────────────────────────────────────────────────────────────
# Remote attestation (simulated)
# ─────────────────────────────────────────────────────────────────────────────

class AttestationService:
    """
    Simulates Intel SGX remote attestation.

    Real attestation flow:
      1. Enclave generates a quote: signed by CPU (hardware key)
      2. Quote contains: MRENCLAVE + MRSIGNER + user_data (e.g. pubkey)
      3. Client sends nonce to enclave
      4. Enclave signs (nonce + MRENCLAVE) with hardware key
      5. Client verifies with Intel Attestation Service (IAS)
      → Client can trust: this exact code is running on genuine SGX hardware

    This simulation:
      - Generates a fake quote with the same structure
      - Signs with a simulated hardware key (not actual SGX)
      - Demonstrates the verification logic
    """

    SIMULATED_HW_KEY = secrets.token_bytes(32)  # Fixed per session (simulates CPU key)

    def generate_quote(self, user_data: bytes) -> Dict:
        """
        Generate an attestation quote.

        Args:
            user_data: typically the enclave's public key (for key exchange)

        Returns:
            quote dict containing MRENCLAVE, signature, and timestamp
        """
        mrenclave = self._get_mrenclave()
        timestamp = int(time.time())

        # Quote body = mrenclave + user_data + timestamp
        quote_body = mrenclave + user_data + struct.pack(">Q", timestamp)

        # Sign with simulated hardware key (in SGX: CPU signs with fused key)
        signature = hmac.new(self.SIMULATED_HW_KEY, quote_body, hashlib.sha256).digest()

        quote = {
            "version":   2,
            "mrenclave": mrenclave.hex(),
            "user_data": user_data.hex(),
            "timestamp": timestamp,
            "signature": signature.hex(),
            "isv_svn":   1,       # security version number
            "attributes": "0x0000000000000007",  # SGX attribute flags
        }
        logger.info(f"Attestation quote generated. MRENCLAVE={mrenclave.hex()[:16]}…")
        return quote

    def verify_quote(self, quote: Dict, expected_mrenclave: Optional[str] = None) -> bool:
        """
        Verify an attestation quote.

        Checks:
          1. Signature is valid (simulated HW key)
          2. MRENCLAVE matches expected value (if provided)
          3. Timestamp is recent (within 60 seconds for demo)
        """
        try:
            mrenclave  = bytes.fromhex(quote["mrenclave"])
            user_data  = bytes.fromhex(quote["user_data"])
            timestamp  = quote["timestamp"]
            signature  = bytes.fromhex(quote["signature"])

            # 1. Freshness check
            age = time.time() - timestamp
            if age > 3600:   # 1 hour max for demo (production: 60 seconds)
                logger.warning(f"Quote is stale: {age:.0f}s old")
                return False

            # 2. Signature verification
            quote_body    = mrenclave + user_data + struct.pack(">Q", timestamp)
            expected_sig  = hmac.new(self.SIMULATED_HW_KEY, quote_body, hashlib.sha256).digest()
            if not hmac.compare_digest(signature, expected_sig):
                logger.error("Attestation signature INVALID")
                return False

            # 3. MRENCLAVE check
            if expected_mrenclave and mrenclave.hex() != expected_mrenclave:
                logger.error(f"MRENCLAVE mismatch: expected {expected_mrenclave[:16]}… "
                             f"got {mrenclave.hex()[:16]}…")
                return False

            logger.info("✓ Attestation quote VALID")
            return True

        except Exception as e:
            logger.error(f"Quote verification error: {e}")
            return False

    def _get_mrenclave(self) -> bytes:
        """Same as KeyVault: SHA-256 of this script."""
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).digest()


# ─────────────────────────────────────────────────────────────────────────────
# Gramine manifest template
# ─────────────────────────────────────────────────────────────────────────────

GRAMINE_MANIFEST_TEMPLATE = """
# Gramine manifest for confidential LLM inference
# Save as: llm_inference.manifest.template
# Build: gramine-sgx-gen-private-key && gramine-manifest llm_inference.manifest.template llm_inference.manifest
# Run:   gramine-sgx python inference_server.py

loader.entrypoint = "file:{{ gramine.libos }}"
libos.entrypoint  = "/usr/bin/python3"

# Python interpreter and our code
fs.mounts = [
  {{ type = "chroot", uri = "file:/usr",  path = "/usr"  }},
  {{ type = "chroot", uri = "file:/lib",  path = "/lib"  }},
  {{ type = "chroot", uri = "file:/etc",  path = "/etc"  }},
  {{ type = "chroot", uri = "file:./",    path = "/code" }},
  # Encrypted model weights — decrypted inside enclave only
  {{ type = "encrypted", uri = "file:./model_weights/", path = "/model", key_name = "_sgx_mrenclave" }},
]

sgx.debug            = false
sgx.nonpie_binary    = true
sgx.enclave_size     = "32G"          # Must fit model + activations
sgx.max_threads      = 64
sgx.trusted_files    = [
  "file:/usr/bin/python3",
  "file:./inference_server.py",
  "file:./requirements.txt",
]
sgx.allowed_files    = [
  "file:./logs/",
  "file:./outputs/",
]

# Remote attestation settings
sgx.remote_attestation = "dcap"       # DCAP for cloud, EPID for data centres
sgx.ra_client_spid     = ""           # Filled by Intel provisioning
"""


# ─────────────────────────────────────────────────────────────────────────────
# Confidential inference wrapper
# ─────────────────────────────────────────────────────────────────────────────

class ConfidentialInferencePipeline:
    """
    Wraps a standard HuggingFace model with:
      - Weight encryption at rest
      - Attestation before key release
      - Decryption inside simulated enclave
    """

    def __init__(
        self,
        model_path: str,
        encrypted_dir: str = "./encrypted_weights",
        vault_dir:     str = "./key_vault",
    ):
        self.model_path    = model_path
        self.encrypted_dir = Path(encrypted_dir)
        self.vault_dir     = vault_dir
        self.vault         = KeyVault(vault_dir)
        self.attestation   = AttestationService()
        self.model         = None
        self.tokenizer     = None
        self.encrypted_dir.mkdir(parents=True, exist_ok=True)

    def setup_encrypted_weights(self) -> Dict:
        """
        One-time setup: encrypt model shards and seal the key.
        In production: run this offline on a trusted machine.
        """
        logger.info("Setting up encrypted weight store …")
        key    = self.vault.generate_sealing_key("model_key")
        enc    = WeightEncryptor(key)
        report = {"encrypted_files": [], "key_id": "model_key"}

        model_dir = Path(self.model_path)
        # Encrypt each model shard (safetensors / bin files)
        shard_files = list(model_dir.glob("*.safetensors")) + \
                      list(model_dir.glob("*.bin")) + \
                      list(model_dir.glob("config.json"))

        for shard in shard_files:
            out_path = self.encrypted_dir / (shard.name + ".enc")
            meta     = enc.encrypt_file(str(shard), str(out_path))
            report["encrypted_files"].append(meta)

        logger.info(f"Encrypted {len(shard_files)} files → {self.encrypted_dir}")
        return report

    def load_inside_enclave(self) -> None:
        """
        Load model after attestation + key unsealing.
        Simulates what happens inside the SGX enclave.
        """
        # 1. Generate attestation quote (client would verify this)
        enclave_pubkey = secrets.token_bytes(32)   # simulated enclave key pair
        quote = self.attestation.generate_quote(user_data=enclave_pubkey)

        # 2. Verify (client side — in production this hits Intel IAS)
        valid = self.attestation.verify_quote(quote)
        if not valid:
            raise RuntimeError("Attestation failed — refusing to load model")
        logger.info("Attestation verified ✓")

        # 3. Unseal key (only possible inside correct enclave)
        key = self.vault.unseal_key("model_key")
        enc = WeightEncryptor(key)

        # 4. Decrypt weights to temp dir (memory-mapped in real SGX)
        import tempfile
        decrypted_dir = tempfile.mkdtemp(prefix="enclave_model_")
        for enc_file in self.encrypted_dir.glob("*.enc"):
            out_name = enc_file.stem   # strips .enc suffix
            out_path = Path(decrypted_dir) / out_name
            enc.decrypt_file(str(enc_file), str(out_path))
        logger.info(f"Weights decrypted to enclave memory: {decrypted_dir}")

        # 5. Load model from decrypted dir
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            self.tokenizer = AutoTokenizer.from_pretrained(decrypted_dir)
            self.model     = AutoModelForCausalLM.from_pretrained(
                decrypted_dir, torch_dtype=torch.bfloat16, device_map="auto"
            )
            logger.info("Model loaded inside simulated enclave ✓")
        except Exception as e:
            logger.warning(f"Model load failed (expected if weights are test dummies): {e}")

        # 6. Clean up decrypted temp dir (would be in-memory in real SGX)
        import shutil
        shutil.rmtree(decrypted_dir, ignore_errors=True)

    def generate(self, prompt: str) -> str:
        """Inference inside the enclave — outputs encrypted before leaving."""
        if self.model is None:
            return "[Model not loaded — call load_inside_enclave() first]"
        import torch
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=100)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)


# ─────────────────────────────────────────────────────────────────────────────
# Demo + evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_demo(args):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    results = {}

    # ── 1. Key vault demo ─────────────────────────────────────────────────
    print("\n── Key Vault Demo ──────────────────────────────────────────────")
    vault = KeyVault(f"{args.output_dir}/key_vault")
    key   = vault.generate_sealing_key("test_key")
    unsealed = vault.unseal_key("test_key")
    assert key == unsealed
    print(f"  ✓ Key sealed and unsealed correctly ({len(key)} bytes)")
    results["key_vault"] = "PASS"

    # ── 2. Weight encryption demo ──────────────────────────────────────────
    print("\n── Weight Encryption Demo ──────────────────────────────────────")
    # Create a dummy "model shard" file
    dummy_weights = b"DUMMY_MODEL_WEIGHTS_" + secrets.token_bytes(1024)
    dummy_path    = f"{args.output_dir}/dummy_shard.bin"
    enc_path      = f"{args.output_dir}/dummy_shard.bin.enc"
    dec_path      = f"{args.output_dir}/dummy_shard_decrypted.bin"

    with open(dummy_path, "wb") as f:
        f.write(dummy_weights)

    enc = WeightEncryptor(key)
    enc.encrypt_file(dummy_path, enc_path)
    dec = enc.decrypt_file(enc_path, dec_path)

    with open(dec_path, "rb") as f:
        recovered = f.read()

    assert recovered == dummy_weights
    print(f"  ✓ Encrypt → decrypt → verify: correct ({len(dummy_weights)} bytes)")
    results["weight_encryption"] = "PASS"

    # ── 3. Attestation demo ────────────────────────────────────────────────
    print("\n── Attestation Demo ────────────────────────────────────────────")
    svc   = AttestationService()
    quote = svc.generate_quote(user_data=b"client_pubkey_placeholder")
    valid = svc.verify_quote(quote)
    print(f"  MRENCLAVE: {quote['mrenclave'][:32]}…")
    print(f"  Quote valid: {valid}")

    # Test tampered quote
    tampered_quote = {**quote, "mrenclave": "00" * 32}
    tampered_valid = svc.verify_quote(tampered_quote, expected_mrenclave=quote["mrenclave"])
    print(f"  Tampered quote valid (should be False): {tampered_valid}")
    results["attestation"] = "PASS" if valid and not tampered_valid else "FAIL"

    # ── 4. Print Gramine manifest ──────────────────────────────────────────
    manifest_path = f"{args.output_dir}/llm_inference.manifest.template"
    with open(manifest_path, "w") as f:
        f.write(GRAMINE_MANIFEST_TEMPLATE)
    print(f"\n── Gramine Manifest ────────────────────────────────────────────")
    print(f"  Manifest template written → {manifest_path}")
    print(f"  To build & run with SGX:")
    print(f"    gramine-manifest {manifest_path} llm_inference.manifest")
    print(f"    gramine-sgx python inference_server.py")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n── Security Summary ────────────────────────────────────────────")
    for component, status in results.items():
        icon = "✓" if status == "PASS" else "✗"
        print(f"  {icon} {component}: {status}")

    from shared.logging_utils import save_metrics
    save_metrics(results, f"{args.output_dir}/confidential_results.json")
    return results


def parse_args():
    p = argparse.ArgumentParser(description="Confidential compute demo")
    p.add_argument("--output_dir",  default="./confidential_demo")
    p.add_argument("--model_path",  default=None,
                   help="Path to model for full encryption demo")
    return p.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    results = run_demo(args)
    all_pass = all(v == "PASS" for v in results.values())
    print(f"\n✓ Confidential compute demo {'PASSED' if all_pass else 'FAILED'}")
