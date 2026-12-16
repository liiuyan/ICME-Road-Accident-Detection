"""Durable artifacts and deterministic identities shared by every model."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                   allow_nan=False).encode()).hexdigest()


def code_identity():
    root = Path(__file__).parent
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*.py'))}


def verify_files(root, rows):
    root = Path(root).resolve()
    if not rows: raise ValueError('Evidence artifact list is empty')
    for row in rows:
        p = (root/row['path']).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise ValueError('Missing or escaping artifact: '+row['path'])
        if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Artifact mismatch: '+row['path'])
    return True


def file_receipts(root, paths):
    root = Path(root).resolve()
    return [dict(path=str(Path(p).resolve().relative_to(root)),
                 bytes=Path(p).stat().st_size, sha256=sha(p)) for p in paths]
