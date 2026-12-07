from fastapi import FastAPI
from fastapi.testclient import TestClient

from synapse_backend.api import RevalidatingFiles


def test_static_files_are_revalidated_not_served_stale(tmp_path):
    (tmp_path / "app.js").write_text("console.log(1)")
    app = FastAPI()
    app.mount("/", RevalidatingFiles(directory=tmp_path, html=True))
    client = TestClient(app)
    first = client.get("/app.js")
    assert first.status_code == 200 and first.headers["cache-control"] == "no-cache"
    again = client.get("/app.js", headers={"if-none-match": first.headers["etag"]})
    assert again.status_code == 304  # unchanged files stay cheap to revalidate
    (tmp_path / "app.js").write_text("console.log(2)")
    changed = client.get("/app.js", headers={"if-none-match": first.headers["etag"]})
    assert changed.status_code == 200 and changed.text == "console.log(2)"
