"""Offline byte-integrity check for the reproduction archive. Does not import study or plot code."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
seen=set()
for line in manifest:
    want, rel = line.split('  ', 1)
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or rel in seen:
        raise ValueError('Invalid or duplicate entry: '+rel)
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise ValueError('Checksum mismatch: '+rel)
    seen.add(rel)
print(f'All {len(seen)} listed files match their SHA-256 values.')
