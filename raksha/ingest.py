"""Hardened file ingestion, encoding validation, format sniffing, depth-capped JSON, and encrypted quarantine."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

SUPPORTED_EXTS = {".csv", ".tsv", ".json", ".txt"}

_BINARY_MAGIC = (
    (b"%PDF", "unsupported_pdf"),
    (b"\xff\xd8\xff", "unsupported_jpeg"),
    (b"\x89PNG\r\n\x1a\n", "unsupported_png"),
    (b"GIF8", "unsupported_gif"),
    (b"PK\x03\x04", "unsupported_archive"),
    (b"\x1f\x8b", "unsupported_gzip"),
)

# Undefined bytes in Windows-1252 (must never appear in valid cp1252 text)
_CP1252_UNDEFINED = frozenset({0x81, 0x8D, 0x8F, 0x90, 0x9D})


@dataclass(frozen=True)
class IngestedFile:
    rel_path: str
    sha256: str
    ext: str
    kind: str  # "csv", "tsv", "json", "fhir", "text", or "quarantined"
    text: str | None = None
    data: Any = None
    rows: list[list[str]] | None = None
    delimiter: str = ","
    reason: str | None = None


class QuarantineVault:
    """Ephemeral-key AES-256-GCM vault for quarantined files (zero plaintext on disk)."""

    def __init__(self, vault_dir: Path | None) -> None:
        self._dir = vault_dir
        self._key = AESGCM.generate_key(bit_length=256)
        self._aes = AESGCM(self._key)

    def store(self, sha256: str, raw: bytes, reason: str) -> None:
        if self._dir is None:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        nonce = os.urandom(12)
        aad = f"{sha256}:{reason}".encode("ascii", errors="ignore")
        ct = self._aes.encrypt(nonce, raw, aad)
        dest = self._dir / f"{sha256[:16]}.qenc"
        dest.write_bytes(nonce + ct)


def _has_corrupt_bytes(raw: bytes) -> bool:
    """Detect mid-stream BOMs, NUL bytes in non-UTF-16, or corrupt high-byte runs."""
    if b"\x00" in raw:
        return True
    # UTF-16 BOM appearing mid-file is a classic corrupt-bytes signature
    if b"\xff\xfe" in raw[2:] or b"\xfe\xff" in raw[2:]:
        return True
    # Control chars outside whitespace (\t=9, \n=10, \r=13)
    for idx, b in enumerate(raw):
        if b < 0x20 and b not in (9, 10, 13):
            return True
        if b in _CP1252_UNDEFINED:
            return True
    # Check for runs of >=2 bytes >= 0xC0 that failed strict UTF-8 (sign of raw binary / mojibake)
    run = 0
    for b in raw:
        if b >= 0xC0:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def decode_bytes_strict(raw: bytes) -> tuple[str | None, str | None]:
    """Decode raw bytes safely. Returns (text, error_reason)."""
    if not raw or not raw.strip():
        return None, "empty_file"
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            txt = raw[3:].decode("utf-8", errors="strict")
            if "\x00" in txt:
                return None, "corrupt_nul"
            return txt, None
        except UnicodeDecodeError:
            return None, "invalid_utf8_bom"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            txt = raw.decode("utf-16", errors="strict")
            if "\x00" in txt:
                return None, "corrupt_utf16"
            return txt, None
        except UnicodeDecodeError:
            return None, "invalid_utf16"
    try:
        txt = raw.decode("utf-8", errors="strict")
        if "\x00" in txt or any(ord(c) < 0x20 and c not in "\t\r\n" for c in txt):
            return None, "corrupt_control_chars"
        return txt, None
    except UnicodeDecodeError:
        pass
    # Only accept cp1252 when bytes pass corruption heuristics (e.g., legacy hospital CSVs with ° or –)
    if _has_corrupt_bytes(raw):
        return None, "corrupt_bytes"
    try:
        return raw.decode("cp1252", errors="strict"), None
    except UnicodeDecodeError:
        return None, "undecodable_text"


def json_max_depth(obj: Any, limit: int) -> int:
    """Iterative depth check that never risks Python RecursionError."""
    stack: list[tuple[Any, int]] = [(obj, 1)]
    max_d = 1
    while stack:
        cur, depth = stack.pop()
        if depth > max_d:
            max_d = depth
        if max_d > limit:
            return max_d
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
    return max_d


def _estimate_json_bracket_depth(text: str, limit: int) -> bool:
    """Fast pre-parse bracket depth check so 1500-level JSON fails before json.loads recurses."""
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                depth += 1
                if depth > limit:
                    return False
            elif ch in "}]":
                depth = max(0, depth - 1)
    return True


def ingest_file(
    rel_path: str,
    raw: bytes,
    max_json_depth: int = 128,
    vault: QuarantineVault | None = None,
) -> IngestedFile:
    sha = hashlib.sha256(raw).hexdigest()
    ext = Path(rel_path).suffix.lower()

    def quarantine(reason: str) -> IngestedFile:
        if vault is not None:
            vault.store(sha, raw, reason)
        return IngestedFile(rel_path=rel_path, sha256=sha, ext=ext, kind="quarantined", reason=reason)

    if not raw or not raw.strip():
        return quarantine("empty_file")

    for magic, reason in _BINARY_MAGIC:
        if raw.lstrip().startswith(magic):
            return quarantine(reason)

    if ext not in SUPPORTED_EXTS:
        return quarantine("unsupported_format")

    text, dec_err = decode_bytes_strict(raw)
    if dec_err is not None or text is None:
        return quarantine(dec_err or "undecodable_text")

    stripped = text.lstrip()
    if stripped.startswith("<?xml") or stripped.startswith("<ClinicalDocument"):
        return quarantine("unsupported_xml")

    if ext in (".csv", ".tsv"):
        if stripped.startswith("{") or stripped.startswith("[") or stripped.startswith("<"):
            return quarantine("mislabeled_format")
        delim = "\t" if ext == ".tsv" else ","
        try:
            rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delim))
        except csv.Error:
            return quarantine("malformed_csv")
        if not rows or not rows[0]:
            return quarantine("empty_csv")
        return IngestedFile(
            rel_path=rel_path,
            sha256=sha,
            ext=ext,
            kind="tsv" if ext == ".tsv" else "csv",
            text=text,
            rows=rows,
            delimiter=delim,
        )

    if ext == ".json":
        if not _estimate_json_bracket_depth(text, max_json_depth):
            return quarantine("excessive_nesting")
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            return quarantine("malformed_json")
        if json_max_depth(data, max_json_depth) > max_json_depth:
            return quarantine("excessive_nesting")
        kind = "fhir" if isinstance(data, dict) and data.get("resourceType") == "Bundle" else "json"
        return IngestedFile(rel_path=rel_path, sha256=sha, ext=ext, kind=kind, text=text, data=data)

    # .txt
    return IngestedFile(rel_path=rel_path, sha256=sha, ext=ext, kind="text", text=text)
