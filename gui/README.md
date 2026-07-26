# ZAI Gateway Manager (Desktop GUI)

A standalone desktop app to manage the ZAI Gateway: start/stop/restart the
process, watch account quotas, and keep everything one click away from the
system tray. Built with **PySide6** (single Qt event loop for window + tray).

## Features

- **Header dashboard** — gateway state (Running / Stopped / Starting), PID,
  uptime, port, and the current account.
- **Accounts panel** — every account from `accounts.json` with masked API key,
  priority, status (🟢 ACTIVE / 🟡 STANDBY / 🔴 CIRCUIT_OPEN / ⚪ DISABLED),
  5h / weekly token quotas, web-search usage, last-used time, and a ★ badge on
  the active account. Single- vs multi-account mode is shown as a badge.
- **Controls** — Start, Stop, Restart, Refresh Quotas, Open Dashboard,
  Open Config, Open Logs.
- **Logs panel** — tails the last 100 lines, auto-refreshing.
- **System tray** — status-colored icon (green/red/yellow), informative
  tooltip, and a full action menu. Closing the window hides to tray; the app
  keeps running. **Exit** offers to stop a gateway it launched.
- **Single instance** — a second launch just surfaces the existing tray icon.

## Requirements

- Python 3.11+ (tested on 3.14)
- Dependencies in `requirements.txt`:
  ```
  pip install -r gui/requirements.txt
  ```
  `PySide6` and `requests` are required. `Pillow` is only for regenerating
  icons. `psutil` and `pywin32` are optional (the app degrades gracefully).

## Run

```bash
# from the repo root
python gui/main.py            # window + tray
python gui/main.py --hidden   # start minimized to tray
pythonw gui/main.py           # Windows, no console window
python -m gui                 # module form
```

## Desktop shortcut

```bash
python gui/create_shortcut.py
```

Creates **`ZAI Gateway Manager.lnk`** on your Desktop (OneDrive-redirected
desktops, including `Рабочий стол`, are detected automatically). The shortcut
targets `pythonw.exe gui/main.py` with the custom icon, launched minimized.

## Configuration

Settings are resolved in this order (later wins):

1. Built-in defaults
2. Gateway `../.env`
3. `gui/gui_config.json`  (copy from `gui_config.sample.json`)
4. OS environment variables

Recognized keys (env names, first match wins):

| Setting        | Env vars (in order)                                          | Default               |
|----------------|--------------------------------------------------------------|-----------------------|
| Proxy API key  | `PROXY_API_KEY`, `ZAI_PROXY_API_KEY`                         | _(prompted)_          |
| Host           | `ZAI_HOST`, `GATEWAY_HOST`, `SERVER_HOST`, `HOST`           | `localhost`           |
| Port           | `ZAI_PORT`, `GATEWAY_PORT`, `SERVER_PORT`, `PORT`          | `12006`               |
| Accounts file  | `ZAI_ACCOUNTS_FILE`, `ACCOUNTS_CONFIG_FILE`, `ACCOUNTS_FILE`| `accounts.json`       |
| State file     | `ZAI_ACCOUNTS_STATE_FILE`, `ACCOUNTS_STATE_FILE`           | `accounts_state.json` |
| Start command  | `ZAI_START_CMD`, `GATEWAY_START_CMD`                       | `python main.py`      |
| Log file       | `ZAI_LOG_FILE`, `LOG_FILE`, `GATEWAY_LOG_FILE`            | _(gui-managed)_       |

`SERVER_HOST=0.0.0.0` is automatically mapped to `localhost` so the admin API
stays reachable from the GUI.

### Authentication (required)

The gateway admin API requires `Authorization: Bearer <PROXY_API_KEY>` on every
call (see `routes/admin.py`). The GUI reads `PROXY_API_KEY` from `../.env` or
`gui_config.json`. If it is missing, the GUI prompts for it on launch (and again
if a request comes back `401`), then saves it to `gui/gui_config.json`.

### Starting the gateway from the GUI

The **Start** button launches the configured command with the **repo root** as
working directory, detached from any console, with stdout/stderr captured to
`gui/gateway.out.log` (used by the Logs panel when no `ZAI_LOG_FILE` is set).

By default it runs `python main.py` (using the GUI own interpreter). Override
via `.env` `ZAI_START_CMD` or `gui/gui_config.json` `start_command`
(e.g. `["python", "main.py"]`). Stop/Restart/Refresh also work against an
externally started gateway because the app detects it by probing the port.

## Backend API contract

The client talks to the gateway admin API (all admin calls send the Bearer key):

| Method | Path                      | Purpose                              |
|--------|---------------------------|--------------------------------------|
| GET    | `/admin/accounts`         | account list + quotas + current id   |
| POST   | `/admin/accounts/refresh` | force quota refresh                  |
| GET    | `/health` (fallbacks tried)| liveness probe                      |
| -      | `/dashboard`              | opened in browser                    |

`/admin/accounts` returns
`{ "current_account_id": ..., "count": N, "accounts": [ ... ] }`. Each account
carries `id`, masked `api_key`, `priority`, `enabled`, `is_current`,
`circuit_state` (`closed`/`open`/`half-open`), `quota_exhausted`, and a `quota`
object with `session` (5h), `weekly` (7d), and `time_limit` (web/tool calls)
windows - each `{used, limit, remaining, percentage}`. The GUI maps these to the
**5h Session / Weekly / Web Tools** columns. Parsing stays defensive (alternate
key spellings are accepted) so minor backend drift will not break the UI.


## File layout

```
gui/
├── main.py              # entry point + single-instance guard
├── app.py               # controller: wires window/tray/workers
├── window.py            # main window UI (PySide6)
├── tray.py              # system tray (QSystemTrayIcon)
├── gateway.py           # process start/stop/restart + status
├── api.py               # gateway admin API client
├── workers.py           # Qt worker threads (poll/log/actions)
├── models.py            # data models + config resolution
├── create_shortcut.py   # desktop .lnk creator
├── gui_config.sample.json
├── requirements.txt
└── assets/
    ├── make_icons.py    # regenerate the icons
    ├── icon.ico         # window/brand icon
    ├── icon_running.ico # tray: running (green)
    ├── icon_stopped.ico # tray: stopped (red)
    └── icon_starting.ico# tray: starting (yellow)
```

## Notes / limitations

- The gateway is launched/managed by this app (default `python main.py`) or detected if already running.
- `psutil` improves process-tree termination and uptime accuracy. Without it,
  the app uses `tasklist`/`netstat`/`taskkill` on Windows.
- Tested on Windows; the controller uses cross-platform fallbacks for
  open-file/open-folder and process control.
