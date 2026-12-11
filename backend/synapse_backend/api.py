import logging
import os
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from importlib import import_module
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .analysis import install_analysis_routes
from .circuit import CircuitDensity
from .contracts import CaseDetail, CaseSummary, Health

LOGGER = logging.getLogger(__name__)
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")


class ReadStore(Protocol):
    def dataset_id(self) -> str: ...
    def list_cases(self) -> list[dict]: ...
    def get_case(self, case_id: str) -> dict | None: ...
    def related_cases(self, case_id: str, feature_id: str) -> list[dict] | None: ...


OpenStore = Callable[[], AbstractContextManager[ReadStore]]


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def open_relate_store() -> AbstractContextManager[ReadStore]:
    path = os.environ.get("SYNAPSE_STORE_PATH")
    if not path:
        raise RuntimeError("SYNAPSE_STORE_PATH is missing")
    open_store = getattr(import_module("graph"), "open_read_store", None)
    if open_store is None:
        raise RuntimeError("The graph adapter is missing")
    return open_store(Path(path))


def validate_id(value: str) -> None:
    if not ID_PATTERN.fullmatch(value):
        raise ApiError(400, "invalid_id", "The supplied ID is invalid.")


class RevalidatingFiles(StaticFiles):
    """Static files that the browser must revalidate on every load (a cheap 304 when unchanged).

    Without this the browser may keep serving an old script or stylesheet for hours next to a newer page.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    open_store: OpenStore = open_relate_store, expected_dataset_id: str | None = None, *,
    analysis_worker=None, landing_page: str | None = None,
) -> FastAPI:
    app = FastAPI(title="Synapse API", version="1")

    @app.exception_handler(ApiError)
    async def handle_error(_request: Request, error: ApiError):
        return JSONResponse(
            {"code": error.code, "message": error.message}, status_code=error.status
        )

    def query(operation):
        # Open and close in the same worker thread as the query.
        try:
            expected = expected_dataset_id or os.environ.get("SYNAPSE_DATASET_ID")
            if not expected:
                raise RuntimeError("SYNAPSE_DATASET_ID is missing")
            with open_store() as store:
                actual = store.dataset_id()
                if actual != expected:
                    raise RuntimeError("Store dataset does not match the release")
                return operation(store, actual)
        except (OSError, ImportError, RuntimeError):
            LOGGER.warning("Synapse store unavailable", exc_info=True)
            raise ApiError(503, "store_unavailable", "The dataset is not ready.") from None

    @app.get("/healthz", response_model=Health)
    def health():
        return query(lambda _store, dataset_id: {"status": "ready", "dataset_id": dataset_id})

    @app.get("/api/v1/cases", response_model=list[CaseSummary])
    def cases():
        return query(lambda store, _dataset_id: store.list_cases())

    @app.get("/api/v1/cases/{case_id}", response_model=CaseDetail)
    def case(case_id: str):
        validate_id(case_id)
        result = query(lambda store, _dataset_id: store.get_case(case_id))
        if result is None:
            raise ApiError(404, "case_not_found", "The case does not exist.")
        return result

    @app.get("/api/v1/cases/{case_id}/features/{feature_id}/related", response_model=list[CaseSummary])
    def related(case_id: str, feature_id: str):
        validate_id(case_id)
        validate_id(feature_id)
        result = query(lambda store, _dataset_id: store.related_cases(case_id, feature_id))
        if result is None:
            raise ApiError(404, "case_or_feature_not_found", "The case or feature does not exist.")
        return result

    @app.get("/api/v1/cases/{case_id}/circuit")
    def circuit(case_id: str, focus: str | None = None, density: CircuitDensity = "standard"):
        from graph.circuit_reads import read_circuit

        validate_id(case_id)
        if focus is not None:
            validate_id(focus)
        result = query(lambda store, _dataset_id: read_circuit(store, case_id, focus, density))
        if result is None:
            raise ApiError(404, "circuit_not_found", "The case or connected node does not exist.")
        return result

    install_analysis_routes(app, analysis_worker)
    from .ctx_api import install_ctx_routes

    install_ctx_routes(app)
    if landing_page is not None:
        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        async def open_landing_page():
            return RedirectResponse(landing_page)

    web = Path(__file__).resolve().parents[2] / "web"
    if web.is_dir():
        app.mount("/", RevalidatingFiles(directory=web, html=True), name="timeline")
    return app
