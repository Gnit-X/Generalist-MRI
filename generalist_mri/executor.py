"""Docker execution adapter for isolated MRI tools."""
from pathlib import Path
import json
import math
import os
import subprocess
import tempfile
import time
import uuid
from .common import safe_file


class IsolationUnavailable(RuntimeError):
    pass


class DockerExecutor:
    isolated = True
    worker_label = "generalist-mri.worker"
    run_label = "generalist-mri.run_id"
    deadline_label = "generalist-mri.deadline"
    # The daemon may need a short grace to start/stop the container. The absolute
    # deadline is also enforced inside it, independently of this controller.
    deadline_grace_seconds = 2.0

    def __init__(self, image="generalist-mri-worker:local", limits=None):
        from .config import Limits
        self.image = image
        self.limits = limits or Limits()
        self.identity = None

    def reap_expired(self, audit=None, now=None):
        """Remove only our explicitly labelled, expired workers; preserve evidence.

        A missing/invalid deadline never authorizes removal. Inspect again after
        filtering, so an unrelated container is never removed on a loose match.
        Failure to access Docker is recorded, not an isolation fallback.
        """
        checked_at = time.time() if now is None else now
        events = []
        def record(kind, payload):
            events.append({"kind": kind, "payload": payload})
            if audit is not None:
                audit.event(kind, payload)
        try:
            selected = subprocess.run(["docker", "ps", "-aq", "--no-trunc", "--filter",
                                       f"label={self.worker_label}=1"],
                                      capture_output=True, text=True, timeout=15)
            if selected.returncode:
                raise IsolationUnavailable(selected.stderr.strip() or "Docker worker listing failed")
            ids = selected.stdout.split()
            if not ids:
                return events
            inspected = subprocess.run(["docker", "inspect", *ids],
                                       capture_output=True, text=True, timeout=15)
            if inspected.returncode:
                raise IsolationUnavailable(inspected.stderr.strip() or "Docker worker inspection failed")
            for info in json.loads(inspected.stdout):
                labels = info.get("Config", {}).get("Labels") or {}
                if labels.get(self.worker_label) != "1" or not labels.get(self.run_label):
                    continue
                try:
                    deadline = float(labels[self.deadline_label])
                except (KeyError, ValueError, TypeError):
                    continue
                if not math.isfinite(deadline) or deadline > checked_at:
                    continue
                container_id = info.get("Id")
                if not container_id or container_id not in ids:
                    continue
                removed = subprocess.run(["docker", "rm", "-f", container_id],
                                         capture_output=True, text=True, timeout=15)
                record("docker_reap", {"container_id": container_id,
                       "container_name": info.get("Name"), "run_id": labels[self.run_label],
                       "deadline": deadline, "checked_at": checked_at,
                       "status": "removed" if removed.returncode == 0 else "failed",
                       "returncode": removed.returncode, "error": removed.stderr.strip() or None})
        except (OSError, subprocess.TimeoutExpired, ValueError, IsolationUnavailable) as exc:
            record("docker_reap_unavailable", {"checked_at": checked_at,
                   "error_type": type(exc).__name__, "error": str(exc)})
        return events

    def preflight(self):
        try:
            p = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True, text=True, timeout=15)
            if p.returncode or not p.stdout.strip() or "permission denied" in p.stderr.lower():
                raise IsolationUnavailable(p.stderr.strip())
            images = json.loads(p.stdout)
            if not images:
                raise IsolationUnavailable("Requested worker image unavailable")
            info = images[0]
            self.identity = info["Id"]
            return {"backend": "docker", "image_id": self.identity, "repo_digests": info.get("RepoDigests", [])}
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise IsolationUnavailable(str(exc)) from exc

    def invoke(self, name, args, input_dir, workspace, timeout=None):
        if os.getuid() == 0:
            raise IsolationUnavailable('Worker must run as a non-root user')
        for folder in (input_dir, workspace):
            kind = subprocess.check_output(['stat', '-f', '-c', '%T', str(Path(folder).resolve())], text=True).strip()
            if kind not in ('ext2/ext3', 'ext4', 'xfs', 'btrfs', 'tmpfs'):
                raise IsolationUnavailable('Docker mounts require per-case local Linux staging; choose a local output directory')
        if not self.identity:
            self.preflight()
        timeout = min(timeout or self.limits.tool_timeout_seconds, self.limits.tool_timeout_seconds)
        deadline = time.time()+timeout+self.deadline_grace_seconds
        run_id = getattr(self, '_memory_free_run_id', Path(workspace).resolve().parent.name)
        tag = "generalist-mri-"+uuid.uuid4().hex
        reply = ".reply-"+uuid.uuid4().hex+".json"
        request = {"name": name, "args": args, "reply": reply}
        # Only two per-case mounts; no home, sockets, credentials, host /tmp or evaluation code.
        cmd = ["docker", "run", "--rm", "--name", tag, "--pull=never", "--network=none", "--read-only",
               "--label", f"{self.worker_label}=1", "--label", f"{self.run_label}={run_id}",
               "--label", f"{self.deadline_label}={deadline:.6f}",
               "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit", str(self.limits.pids),
               "--cpus", str(self.limits.cpus), "--memory", f"{self.limits.memory_mb}m",
               "--memory-swap", f"{self.limits.memory_mb}m", "--ulimit", f"fsize={self.limits.max_file_mb*1024*1024}",
               "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,noexec,nosuid,size=128m",
               "--mount", f"type=bind,src={Path(input_dir).resolve()},dst=/inputs,readonly",
               "--mount", f"type=bind,src={Path(workspace).resolve()},dst=/workspace",
               "--workdir", "/workspace", "-i", self.identity, "python", "-c",
               # Trusted supervisor code, executed inside Docker. Use the same
               # absolute deadline as the label, including daemon startup time.
               "import os,subprocess,sys,time\n"
               "remaining=float(sys.argv[1])-time.time()\n"
               "if remaining<=0: os._exit(124)\n"
               "worker=subprocess.Popen([sys.executable,'-m','generalist_mri.worker'])\n"
               "try:\n"
               "    os._exit(worker.wait(timeout=remaining))\n"
               "except subprocess.TimeoutExpired:\n"
               # Exit container PID 1: kernel teardown kills all namespace
               # children, even where peer-to-peer signals are restricted.
               "    os._exit(124)\n",
               f"{deadline:.6f}"]
        start = time.monotonic()
        reason = None
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log,
                                    env={k:v for k,v in os.environ.items() if k in ("PATH","DOCKER_HOST","XDG_RUNTIME_DIR","GENERALIST_MRI_DOCKER_LOG")})
            try:
                proc.stdin.write(json.dumps(request).encode())
                proc.stdin.close()
                while proc.poll() is None:
                    if time.monotonic()-start > timeout:
                        reason = "tool_timeout"
                        break
                    if os.fstat(log.fileno()).st_size > self.limits.max_response_bytes:
                        reason = "tool_output_limit"
                        break
                    time.sleep(.05)
            finally:
                # Explicitly kill container, including children, even if docker client timed out.
                if proc.poll() is None:
                    try:
                        subprocess.run(["docker", "rm", "-f", tag], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                    finally:
                        proc.kill()
                proc.wait(timeout=15)
            log.seek(0)
            stdout = log.read(self.limits.max_response_bytes).decode(errors="replace")
        if reason:
            return {"ok": False, "error": reason, "stdout": stdout}
        if proc.returncode:
            return {"ok": False, "error": f"Container exited {proc.returncode}", "stdout": stdout}
        p = safe_file(workspace, reply)
        if p.stat().st_size > self.limits.max_response_bytes:
            raise RuntimeError("Tool response too large")
        result = json.loads(p.read_text())
        p.unlink()
        result["stdout"] = stdout
        result["elapsed_seconds"] = time.monotonic()-start
        return result
