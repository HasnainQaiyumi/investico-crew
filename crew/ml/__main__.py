"""python -m crew.ml fetch | forecast

  fetch     download the pinned Chronos-Bolt snapshot into the Hugging Face cache and check its files (no store, no secrets)
  forecast  the spending forecaster: exam, forecast, write crew/forecast/latest.json, under the crew's lease   [--local DIR]

The store is Turso when INVESTICO_TURSO_URL and INVESTICO_TURSO_TOKEN are set, or a folder of JSON files with --local DIR. Without
either `forecast` says so in one line and exits 0. Needs the packages in crew/ml/requirements.txt and requirements-torch.txt (the main tick does not).
"""
import argparse
import sys

from ..runtime import safe_code, say
from ..store import StoreError, from_env


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m crew.ml")
    ap.add_argument("cmd", choices=["fetch", "forecast"])
    ap.add_argument("--local", default=None, help="a folder of JSON files instead of Turso")
    ap.add_argument("--wait", type=int, default=None, help="seconds to wait for the lease (default 120)")
    args = ap.parse_args(argv)
    from . import forecast as fc
    try:
        if args.cmd == "fetch":
            fc.model_dir(download=True)
            say("ml", "fetch", "ok", "params=%d" % fc.PARAMETERS)
            return 0
        st = from_env(args.local)
        if st is None:
            say("ml", "no_store", "set INVESTICO_TURSO_URL and INVESTICO_TURSO_TOKEN, or pass --local DIR; nothing to do")
            return 0
        model, err = None, None
        try:
            model = fc.load_model()
        except Exception as e:  # noqa: BLE001 (recorded as a failed run; the tick's own forecast stays in place)
            err = type(e).__name__
        code = fc.job(st, model, model_error=err, wait_s=fc.LEASE_WAIT_S if args.wait is None else max(0, args.wait))
        return 0 if code in ("ok", "no_data", "busy") else 1
    except StoreError:
        say("ml", "store_error")
        return 1
    except Exception as e:  # noqa: BLE001 (no traceback: the log is public)
        say("ml", "error", safe_code(type(e).__name__))
        return 1


if __name__ == "__main__":
    sys.exit(main())
