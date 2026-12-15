"""Wait for Z.O.E (and AVTR-1) to be ready, then open exactly one UI window.

The brain/TTS warm-up takes ~30 seconds, so opening the browser too early used
to show a "site can't be reached" page that never retried. This helper:

  1. polls http://127.0.0.1:5001/status until the server answers,
  2. waits for the AVTR-1 streamer on 7860 (best effort, the UI retries),
  3. closes any previous Z.O.E app window it opened and starts a fresh one.

The UI is opened as an Edge/Chrome *app window* with its own profile, so
relaunching the desktop shortcut reuses/closes that window instead of piling up
tabs. Extra Zoe tabs would otherwise fight over AVTR-1's single WebRTC session.

Usage: python wait_for_server.py
Optional: set ZOE_WAIT_TIMEOUT (seconds for the brain, default 240).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser

STATUS_URL = "http://127.0.0.1:5001/status"
PAGE_URL = "http://127.0.0.1:5001/"
AVTR_HEALTH_URL = "http://127.0.0.1:7860/ice-servers"
AVTR_RENDERER_URL = "http://127.0.0.1:8000/health"
POLL_SECONDS = 1.5

LOCALAPPDATA = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
_DEFAULT_PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "ui-profile")
PROFILE_DIR = os.environ.get("ZOE_PROFILE_DIR") or _DEFAULT_PROFILE_DIR
try:
    os.makedirs(PROFILE_DIR, exist_ok=True)
except Exception:
    PROFILE_DIR = os.path.join(LOCALAPPDATA, "Zoe", "ui-profile")


def read_status(timeout: float = 3.0) -> dict | None:
    """Return the parsed /status payload, or None while the server is not up."""
    try:
        with urllib.request.urlopen(STATUS_URL, timeout=timeout) as response:
            if response.status != 200:
                return None
            body = response.read().decode("utf-8", "replace")
            return json.loads(body) if body else {}
    except Exception:
        return None


def url_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def wait_until(predicate, timeout: float, label: str) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(POLL_SECONDS)
    print(f"[Z.O.E] Timed out after {timeout:.0f}s waiting for {label}.")
    return False


def _browser_candidates() -> list[str]:
    pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    return [
        os.path.join(pf86, r"Microsoft\Edge\Application\msedge.exe"),
        os.path.join(pf, r"Microsoft\Edge\Application\msedge.exe"),
        os.path.join(pf, r"Google\Chrome\Application\chrome.exe"),
        os.path.join(pf86, r"Google\Chrome\Application\chrome.exe"),
    ]


def find_browser() -> str | None:
    for candidate in _browser_candidates():
        if os.path.isfile(candidate):
            return candidate
    return None


def close_previous_app_window() -> None:
    """Stop only the browser processes that use our dedicated UI profile.

    This is deliberately scoped to PROFILE_DIR: it never touches the user's
    normal browser windows or their open tabs.
    """
    if os.name != "nt":
        return
    profile = PROFILE_DIR.replace("'", "''")
    script = (
        f"$dir = '{profile}'; "
        "$procs = @(Get-CimInstance Win32_Process -Filter \"Name='msedge.exe' or Name='chrome.exe'\" | "
        "Where-Object { $_.CommandLine -and $_.CommandLine.Contains($dir) }); "
        "if ($procs.Count -gt 0) { "
        "$procs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; "
        "Start-Sleep -Milliseconds 1500 "
        "}"
    )
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            timeout=25,
            check=False,
        )
    except Exception:
        pass


def open_ui() -> None:
    close_previous_app_window()
    browser = find_browser()
    if browser:
        try:
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(
                [
                    browser,
                    f"--app={PAGE_URL}",
                    f"--user-data-dir={PROFILE_DIR}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--hide-crash-restore-bubble",
                    "--autoplay-policy=no-user-gesture-required",
                    "--window-size=1500,950",
                    # Localhost-only diagnostics hook (used to inspect the real
                    # app window while it holds the single avatar session).
                    "--remote-debugging-address=127.0.0.1",
                    "--remote-debugging-port=9222",
                ],
                close_fds=True,
                creationflags=flags,
            )
            print(f"[Z.O.E] Opened Z.O.E app window via {os.path.basename(browser)}.")
            return
        except Exception as exc:
            print(f"[Z.O.E] Could not start app window ({exc}); using default browser.")
    webbrowser.open(PAGE_URL)


def main() -> int:
    try:
        timeout = float(os.environ.get("ZOE_WAIT_TIMEOUT", "240"))
    except ValueError:
        timeout = 240.0

    print("[Z.O.E] Waiting for the neural brain server on port 5001...")
    if not wait_until(lambda: read_status() is not None, timeout, "the Z.O.E server"):
        print(f"[Z.O.E] Open {PAGE_URL} manually once the server window stops loading.")
        return 1

    status = read_status() or {}
    if status.get("trained_model_active") is False:
        print(
            "[Z.O.E] Warning: the server is running but the neural brain did not "
            "load. Check the server window for import errors (for example: "
            "No module named 'torch')."
        )

    print("[Z.O.E] Waiting for the AVTR-1 avatar renderer (8000) & streamer (7860)...")
    if not wait_until(lambda: url_ok(AVTR_HEALTH_URL) and url_ok(AVTR_RENDERER_URL), 180, "the AVTR-1 streamer"):
        print(
            "[Z.O.E] Warning: AVTR-1 is not answering yet - opening the UI anyway; "
            "the avatar will keep retrying in the background."
        )

    print(f"[Z.O.E] Server ready - opening {PAGE_URL}")
    open_ui()
    return 0


if __name__ == "__main__":
    sys.exit(main())
