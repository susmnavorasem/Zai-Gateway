"""Gateway process lifecycle management.

Responsibilities:
    * start / stop / restart the gateway as a child subprocess
    * discover an *externally* started gateway by probing the admin port
    * report runtime status (state, pid, uptime)
    * persist the launched PID so status survives GUI restarts

The start command defaults to ``[sys.executable, "main.py"]`` (run with the repo
root as cwd) and is overridable via ``Config.start_command`` / ``ZAI_START_CMD``.
If it is somehow empty, ``start()`` returns a clear, actionable error instead of
guessing.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass

from .models import Config, GatewayState, GatewayStatus


# psutil is optional. If available it gives accurate process-tree termination
# and uptime; if missing we degrade gracefully to port-probe + Windows
# tasklist/netstat/taskkill (or POSIX os.kill). A missing dependency must never
# hard-crash the GUI, so the import is guarded.
try:
    import psutil as _psutil
except Exception:  # pragma: no cover - environment dependent
    _psutil = None


# When the GUI runs under pythonw.exe (no console attached), launching a console
# utility (tasklist/netstat/taskkill) makes Windows briefly flash a conhost
# window. CREATE_NO_WINDOW suppresses it; 0 on non-Windows (no-op, portable).
# These fallbacks normally never run while psutil is present, but the flag is
# cheap defense-in-depth for any machine where psutil is missing.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


@dataclass
class ProcessActionResult:
    ok: bool
    message: str


class GatewayProcess:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._proc: subprocess.Popen | None = None
        self._pid_file = config.gui_dir / ".gateway.pid"
        self._start_monotonic: float | None = None
        self._log_handle = None
        self._adopt_existing_pid()

    # ------------------------------------------------------------------ #
    # PID persistence (so a relaunched GUI still tracks a running gateway)
    # ------------------------------------------------------------------ #
    def _adopt_existing_pid(self) -> None:
        if not self._pid_file.is_file():
            return
        try:
            data = json.loads(self._pid_file.read_text(encoding="utf-8"))
            pid = int(data.get("pid"))
            started = float(data.get("started_at", 0)) or None
        except (OSError, ValueError, json.JSONDecodeError, TypeError):
            return
        if self._pid_alive(pid):
            self._tracked_pid = pid
            self._start_epoch = started
        else:
            self._clear_pid_file()

    _tracked_pid: int | None = None
    _start_epoch: float | None = None

    def _write_pid_file(self, pid: int) -> None:
        try:
            self._pid_file.write_text(
                json.dumps({"pid": pid, "started_at": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _clear_pid_file(self) -> None:
        try:
            self._pid_file.unlink(missing_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    # Liveness primitives
    # ------------------------------------------------------------------ #
    @staticmethod
    def _pid_alive(pid: int | None) -> bool:
        if not pid:
            return False
        if _psutil is not None:
            try:
                return _psutil.pid_exists(pid) and _psutil.Process(pid).is_running()
            except Exception:
                return False
        # stdlib fallback
        if os.name == "nt":
            try:
                out = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                    capture_output=True, text=True, timeout=5,
                    creationflags=_NO_WINDOW,
                )
                return str(pid) in out.stdout
            except Exception:
                return False
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ProcessLookupError):
            return False

    def _port_open(self) -> bool:
        host = self._config.host if self._config.host not in ("localhost",) else "127.0.0.1"
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.6)
            try:
                return sock.connect_ex((host, self._config.port)) == 0
            except OSError:
                return False

    def _find_pid_on_port(self) -> int | None:
        """Best-effort: which PID owns the admin port (for adopted/external)."""
        if _psutil is not None:
            try:
                for conn in _psutil.net_connections(kind="inet"):
                    if (
                        conn.laddr
                        and conn.laddr.port == self._config.port
                        and conn.status == _psutil.CONN_LISTEN
                        and conn.pid
                    ):
                        return conn.pid
            except Exception:
                pass
        if os.name == "nt":
            try:
                out = subprocess.run(
                    ["netstat", "-ano", "-p", "TCP"],
                    capture_output=True, text=True, timeout=6,
                    creationflags=_NO_WINDOW,
                )
                for line in out.stdout.splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and parts[0].upper() == "TCP":
                        local = parts[1]
                        if local.endswith(f":{self._config.port}") and parts[3].upper() == "LISTENING":
                            try:
                                return int(parts[4])
                            except ValueError:
                                continue
            except Exception:
                pass
        return None

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    def status(self) -> GatewayStatus:
        port_up = self._port_open()

        pid: int | None = None
        start_epoch: float | None = None
        if self._proc is not None and self._proc.poll() is None:
            pid = self._proc.pid
            start_epoch = self._start_epoch
        elif self._tracked_pid and self._pid_alive(self._tracked_pid):
            pid = self._tracked_pid
            start_epoch = self._start_epoch
        elif port_up:
            pid = self._find_pid_on_port()

        if port_up:
            state = GatewayState.RUNNING
        elif pid:
            state = GatewayState.STARTING  # process up, port not yet bound
        else:
            state = GatewayState.STOPPED

        uptime = 0.0
        if start_epoch:
            uptime = max(0.0, time.time() - start_epoch)
        elif pid and _psutil is not None:
            try:
                uptime = max(0.0, time.time() - _psutil.Process(pid).create_time())
            except Exception:
                uptime = 0.0

        return GatewayStatus(
            state=state,
            pid=pid,
            uptime_seconds=uptime,
            port=self._config.port,
            healthy=port_up,
        )

    def is_running(self) -> bool:
        return self._port_open() or (
            self._proc is not None and self._proc.poll() is None
        )

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> ProcessActionResult:
        if self.is_running():
            return ProcessActionResult(True, "Gateway already running.")

        cmd = self._config.start_command
        if not cmd:
            return ProcessActionResult(
                False,
                "No start command configured. Set ZAI_START_CMD in the gateway "
                ".env or 'start_command' in gui/gui_config.json "
                "(default is [\"python\", \"main.py\"]).",
            )

        cwd = str(self._config.gateway_root)
        log_target = self._open_log_sink()
        creationflags = 0
        if os.name == "nt":
            # detach from console so closing the GUI does not kill the gateway,
            # and so no console window pops up.
            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=log_target or subprocess.DEVNULL,
                stderr=subprocess.STDOUT if log_target else subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
                close_fds=True,
            )
        except FileNotFoundError:
            return ProcessActionResult(
                False, f"Executable not found: {cmd[0]!r}. Check ZAI_START_CMD."
            )
        except OSError as exc:
            return ProcessActionResult(False, f"Failed to start gateway: {exc}")

        self._start_epoch = time.time()
        self._tracked_pid = self._proc.pid
        self._write_pid_file(self._proc.pid)

        # brief wait so the caller sees STARTING -> RUNNING quickly
        for _ in range(20):
            if self._proc.poll() is not None:
                return ProcessActionResult(
                    False,
                    f"Gateway exited immediately (code {self._proc.returncode}). "
                    "Check logs.",
                )
            if self._port_open():
                return ProcessActionResult(True, f"Gateway started (PID {self._proc.pid}).")
            time.sleep(0.25)
        return ProcessActionResult(
            True, f"Gateway launching (PID {self._proc.pid}); waiting for port {self._config.port}."
        )

    def stop(self, timeout: float = 10.0) -> ProcessActionResult:
        target_pid: int | None = None
        if self._proc is not None and self._proc.poll() is None:
            target_pid = self._proc.pid
        elif self._tracked_pid and self._pid_alive(self._tracked_pid):
            target_pid = self._tracked_pid
        elif self._port_open():
            target_pid = self._find_pid_on_port()

        if not target_pid:
            self._cleanup_after_stop()
            return ProcessActionResult(True, "Gateway is not running.")

        ok, msg = self._terminate_tree(target_pid, timeout)
        self._cleanup_after_stop()
        return ProcessActionResult(ok, msg)

    def restart(self) -> ProcessActionResult:
        stop_result = self.stop()
        if not stop_result.ok:
            return stop_result
        # ensure the port is actually free before relaunch
        for _ in range(20):
            if not self._port_open():
                break
            time.sleep(0.25)
        return self.start()

    # ------------------------------------------------------------------ #
    # Termination helpers
    # ------------------------------------------------------------------ #
    def _terminate_tree(self, pid: int, timeout: float) -> tuple[bool, str]:
        if _psutil is not None:
            try:
                parent = _psutil.Process(pid)
                children = parent.children(recursive=True)
                for child in children:
                    self._safe_terminate(child)
                self._safe_terminate(parent)
                gone, alive = _psutil.wait_procs([parent, *children], timeout=timeout)
                for proc in alive:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                return True, f"Gateway stopped (PID {pid})."
            except _psutil.NoSuchProcess:
                return True, "Gateway already stopped."
            except Exception as exc:  # fall through to OS-level kill
                last_err = str(exc)
            else:
                last_err = ""
        else:
            last_err = ""

        # stdlib / OS fallback
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True, text=True, timeout=timeout,
                    creationflags=_NO_WINDOW,
                )
                return True, f"Gateway stopped (PID {pid})."
            except Exception as exc:
                return False, f"taskkill failed: {exc}. {last_err}".strip()
        try:
            os.kill(pid, 15)
            time.sleep(min(timeout, 3))
            if self._pid_alive(pid):
                os.kill(pid, 9)
            return True, f"Gateway stopped (PID {pid})."
        except (OSError, ProcessLookupError) as exc:
            return False, f"Failed to stop PID {pid}: {exc}"

    @staticmethod
    def _safe_terminate(proc) -> None:
        try:
            proc.terminate()
        except Exception:
            pass

    def _cleanup_after_stop(self) -> None:
        self._proc = None
        self._tracked_pid = None
        self._start_epoch = None
        self._clear_pid_file()
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    # ------------------------------------------------------------------ #
    # Logging sink (used only when we launch the process ourselves)
    # ------------------------------------------------------------------ #
    def _open_log_sink(self):
        log_path = self._config.log_file
        if log_path is None:
            # default to a gui-managed log so [Open Logs] has something to show
            log_path = self._config.gui_dir / "gateway.out.log"
            self._config.log_file = log_path
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
            self._log_handle.write(
                f"\n----- gateway launched {time.strftime('%Y-%m-%d %H:%M:%S')} -----\n"
            )
            return self._log_handle
        except OSError:
            self._log_handle = None
            return None

    def shutdown_owned(self) -> None:
        """Stop the gateway only if *we* launched it (used on GUI Exit)."""
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
