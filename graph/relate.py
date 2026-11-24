"""Run Cypher with the Relate CLI."""

import json
import os
import subprocess


def literal(value):
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{literal(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(literal, value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def run(path, statement, *, read_only, params=None):
    command = [
        os.environ.get("RELATE", "relate"), "query", "--database", str(path),
        "--mode", "envelope", "--max-rows", "10000",
    ]
    if read_only:
        command.append("--read-only")
    for key, value in (params or {}).items():
        command.extend(("--param", f"{key}={literal(value)}"))
    try:
        process = subprocess.run(command, input=statement, text=True, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Relate operation exceeded 120 seconds") from error
    if process.returncode:
        raise RuntimeError(f"Relate exited {process.returncode}: {process.stderr.strip()[-1000:]}")
    return process.stdout


def query(path, statement, **params):
    output = json.loads(run(path, statement, read_only=True, params=params))
    if output.get("truncated") or output.get("error"):
        raise RuntimeError("Incomplete Relate query result")
    return [[row[column] for column in output["columns"]] for row in output["rows"]]
