"""Read the DB-2 release, with an explicit adapter for older CLI stores."""

import os


def open_read_store(path):
    store_format = os.environ.get("SYNAPSE_STORE_FORMAT", "db2")
    if store_format == "db2":
        from .store import open_read_store as open_store
    elif store_format == "legacy":
        from .legacy_store import open_read_store as open_store
    else:
        raise RuntimeError(f"Unsupported Synapse store format: {store_format}")
    return open_store(path)


__all__ = ["open_read_store"]
