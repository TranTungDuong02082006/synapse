#!/usr/bin/env python3
"""Synapse v1 HTTP stub: a static web dir and a read-only API on one origin.

Dev/test only. It serves the v1 API contract from a fixture JSON file so the
deploy pipeline (make demo, smoke tests, health checks) can be built before
the real backend and Relate store exist. Python standard library only.

Endpoints:
  GET /healthz                                        200 when the fixture is loaded, else 503
  GET /api/v1/cases                                   [{case_id, title, correct}]
  GET /api/v1/cases/{case_id}                         full case
  GET /api/v1/cases/{case_id}/features/{fid}/related  [{case_id, title, correct}]
  GET /<anything else>                                static file from --web-dir

Errors are {"code", "message"}: 400 for a malformed ID, 404 for an unknown ID,
503 when the store is not ready.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Draft ID formats, to be confirmed when the v1 contract is locked.
CASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
FEATURE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}:\d{1,3}:\d{1,7}$")

ROUTE_CASES = re.compile(r"^/api/v1/cases/?$")
ROUTE_CASE = re.compile(r"^/api/v1/cases/(?P<cid>[^/]+)/?$")
ROUTE_RELATED = re.compile(r"^/api/v1/cases/(?P<cid>[^/]+)/features/(?P<fid>[^/]+)/related/?$")


class Store:
    """In-memory view of the fixture. `ready` is False if loading failed."""

    def __init__(self, fixture: Path) -> None:
        self.ready = False
        self.error = ""
        self.dataset_id = None
        self.cases: dict[str, dict] = {}
        try:
            data = json.loads(fixture.read_text(encoding="utf-8"))
            if data.get("schema_version") != 1:
                raise ValueError(f"unsupported schema_version {data.get('schema_version')!r}")
            for case in data["cases"]:
                self.cases[case["case_id"]] = case
            self.dataset_id = data.get("dataset_id")
            self.ready = True
        except FileNotFoundError:
            self.error = f"fixture not found: {fixture}"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.error = f"fixture invalid: {exc}"

    @staticmethod
    def summary(case: dict) -> dict:
        return {"case_id": case["case_id"], "title": case["title"], "correct": case["correct"]}

    @staticmethod
    def path_features(case: dict) -> set[str]:
        return {
            node["feature_id"]
            for path in case.get("paths", [])
            for node in path.get("nodes", [])
            if node.get("kind") == "feature" and node.get("feature_id")
        }

    def list_cases(self) -> list[dict]:
        return [self.summary(c) for c in self.cases.values()]

    def related(self, case_id: str, feature_id: str) -> list[dict]:
        # Other cases with this feature on a published path, each listed once.
        return [
            self.summary(c)
            for cid, c in self.cases.items()
            if cid != case_id and feature_id in self.path_features(c)
        ]


def make_handler(store: Store, web_dir: Path, build_info: dict | None):
    web_root = web_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "synapse-stub/0"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, payload) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _error(self, status: int, code: str, message: str) -> None:
            self._json(status, {"code": code, "message": message})

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/healthz":
                return self._healthz()
            if path == "/api" or path.startswith("/api/"):
                return self._api(path)
            return self._static(path)

        def _method_not_allowed(self) -> None:
            self._error(HTTPStatus.METHOD_NOT_ALLOWED, "method_not_allowed", "read-only API: GET only")

        do_POST = do_PUT = do_PATCH = do_DELETE = _method_not_allowed

        def _healthz(self) -> None:
            if not store.ready:
                return self._json(503, {"status": "unavailable", "code": "store_unavailable", "message": store.error})
            self._json(200, {"status": "ok", "dataset_id": store.dataset_id, "build": build_info})

        def _api(self, path: str) -> None:
            if not store.ready:
                return self._error(503, "store_unavailable", store.error)

            if ROUTE_CASES.match(path):
                return self._json(200, store.list_cases())

            m = ROUTE_RELATED.match(path) or ROUTE_CASE.match(path)
            if not m:
                return self._error(404, "not_found", f"no such endpoint: {path}")

            case_id = unquote(m.group("cid"))
            if not CASE_ID_RE.match(case_id):
                return self._error(400, "invalid_case_id", f"malformed case_id: {case_id!r}")
            if case_id not in store.cases:
                return self._error(404, "case_not_found", f"unknown case_id: {case_id}")

            if "fid" not in m.groupdict():
                return self._json(200, store.cases[case_id])

            feature_id = unquote(m.group("fid"))
            if not FEATURE_ID_RE.match(feature_id):
                return self._error(400, "invalid_feature_id", f"malformed feature_id: {feature_id!r}")
            if feature_id not in store.path_features(store.cases[case_id]):
                return self._error(404, "feature_not_found", f"feature {feature_id} is not on a path of {case_id}")
            return self._json(200, store.related(case_id, feature_id))

        def _static(self, path: str) -> None:
            rel = unquote(path).lstrip("/") or "index.html"
            target = (web_root / rel).resolve()
            if not target.is_relative_to(web_root):
                return self._error(404, "not_found", "not found")
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                # Single-page-app fallback: unknown non-file routes get index.html.
                target = web_root / "index.html"
                if "." in Path(rel).name or not target.is_file():
                    return self._error(404, "not_found", f"not found: {path}")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[stub] {self.address_string()} {fmt % args}\n")

    return Handler


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fixture", type=Path, default=here / "fixtures" / "v1.json")
    ap.add_argument("--web-dir", type=Path, default=here.parent / "web-placeholder")
    ap.add_argument("--build-info", type=Path, default=here.parent / "build" / "build-info.json")
    args = ap.parse_args()

    store = Store(args.fixture)
    build_info = None
    if args.build_info.is_file():
        build_info = json.loads(args.build_info.read_text(encoding="utf-8"))

    if store.ready:
        print(f"[stub] loaded {len(store.cases)} cases from {args.fixture} (dataset {store.dataset_id})", file=sys.stderr)
    else:
        print(f"[stub] WARNING store not ready, /healthz will return 503: {store.error}", file=sys.stderr)

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(store, args.web_dir, build_info))
    print(f"[stub] serving http://{args.host}:{args.port}  (web: {args.web_dir})", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
