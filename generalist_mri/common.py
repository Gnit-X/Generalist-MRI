from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import importlib.metadata
import tempfile
import errno
import subprocess
import warnings
from datetime import datetime, timezone


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def sync_directory(path):
    """Local durability; WSL DrvFS does not implement directory fsync reliably."""
    directory = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(directory)
        except OSError as exc:
            kind = subprocess.check_output(['stat','-f','-c','%T',str(path)],text=True).strip()
            if kind not in ('v9fs','9p') or exc.errno not in (errno.EIO,errno.EINVAL,errno.ENOTSUP):
                raise
            warnings.warn('WSL shared mount lacks directory fsync; file fsync and archive hash verification remain required',RuntimeWarning)
    finally:
        os.close(directory)


def write_json(path, value, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    fd, temporary = tempfile.mkstemp(prefix="."+path.name+"-",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            os.fchmod(f.fileno(), mode)
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temporary,path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def safe_file(root, name, must_exist=True):
    """Untrusted worker names never authorize host access outside this root."""
    root = Path(root).resolve()
    name = str(name)
    if name.startswith("/workspace/"):
        name = name[len("/workspace/"):]
    p = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Path traversal/absolute host path forbidden")
    for ancestor in [p, *p.parents]:
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise ValueError("Symlinks forbidden")
    if not p.resolve().is_relative_to(root):
        raise ValueError("Outside current run")
    if must_exist and not p.is_file():
        raise ValueError("Expected existing regular file")
    if p.exists() and (not p.is_file() or p.stat().st_nlink != 1):
        raise ValueError("Special files/hard links forbidden")
    return p


def environment():
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class Audit:
    def __init__(self, root, secrets=(), resume=False):
        self.root = Path(root)
        self.secrets = [s for s in secrets if s]
        self.count = 0
        self.previous = "0"*64
        if resume and (self.root/"events.jsonl").exists():
            for line in (self.root/"events.jsonl").read_text().splitlines():
                event = json.loads(line)
                digest = event.pop("sha256")
                encoded = json.dumps(event,sort_keys=True,ensure_ascii=False)
                if event["previous_sha256"] != self.previous or hashlib.sha256(encoded.encode()).hexdigest() != digest:
                    raise ValueError("Audit hash chain invalid; refusing to append")
                self.previous = digest
                self.count = event["sequence"]

    def redact(self, value):
        text = json.dumps(value, ensure_ascii=False, default=str)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return json.loads(text)

    def event(self, kind, payload):
        self.count += 1
        event = {"sequence": self.count, "time": timestamp(), "kind": kind,
                 "previous_sha256": self.previous, "payload": self.redact(payload)}
        encoded = json.dumps(event, sort_keys=True, ensure_ascii=False)
        self.previous = hashlib.sha256(encoded.encode()).hexdigest()
        event["sha256"] = self.previous
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False)+"\n")
            f.flush(); os.fsync(f.fileno())
        if getattr(self, 'observer', None):
            self.observer(event)
        return event


def seal_run(root):
    """Hash manifest outside worker. Tamper evident, NOT immutable against host owner."""
    root = Path(root)
    files = {}
    # Never follow worker-created links or special files during sealing.
    for base in ["control", "inputs", "snapshots", "final", "scripts", "views", "intermediate_masks"]:
        folder = root / base
        if folder.exists():
            for p in sorted(folder.rglob("*")):
                if p.is_symlink():
                    raise ValueError("Symlink in trusted archive")
                if p.is_file():
                    files[str(p.relative_to(root))] = sha256(p)
    for name in ('manifest.json','task_prompt.txt','context_audit.json','trace.jsonl',
                 'reasoning_summary.jsonl','token_usage.json','seg.nii.gz','process_report.md'):
        if (root/name).exists(): files[name]=sha256(safe_file(root,name))
    manifest = {"version": 1, "sealed_at": timestamp(), "files": files}
    write_json(root / "seal.json", manifest)
    return sha256(root / "seal.json")


def verify_seal(root, expected=None):
    root = Path(root)
    if expected and sha256(root / "seal.json") != expected:
        raise ValueError("Seal changed since batch closure")
    seal = json.loads((root / "seal.json").read_text())
    if not seal["files"]:
        raise ValueError("Empty seal")
    for name, digest in seal["files"].items():
        if sha256(safe_file(root, name)) != digest:
            raise ValueError(f"Sealed file changed: {name}")
    return seal
