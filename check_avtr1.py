"""Exit 0 when both the AVTR-1 renderer (8000) and streamer (7860) are healthy.

Usage:
    python check_avtr1.py              # one-shot check
    python check_avtr1.py --wait 180   # wait up to 180s for it to come up
"""

import sys
import time
import urllib.request

RENDERER_HEALTH_URL = "http://127.0.0.1:8000/health"
STREAMER_HEALTH_URL = "http://127.0.0.1:7860/ice-servers"
POLL_SECONDS = 2


def _url_ok(url: str, timeout: float) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def healthy(timeout: float = 2.0) -> bool:
    return _url_ok(RENDERER_HEALTH_URL, timeout) and _url_ok(STREAMER_HEALTH_URL, timeout)


def main() -> int:
    args = sys.argv[1:]
    if "--wait" in args:
        try:
            seconds = float(args[args.index("--wait") + 1])
        except (IndexError, ValueError):
            seconds = 120.0
        deadline = time.time() + seconds
        while time.time() < deadline:
            if healthy():
                return 0
            time.sleep(POLL_SECONDS)
        return 1
    return 0 if healthy() else 1


if __name__ == "__main__":
    sys.exit(main())
