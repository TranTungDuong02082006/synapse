"""Private same-filesystem staging and single-writer coordination for DB-1."""
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


def canonical(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())


def _reject_conflict(releases, bundle):
    pointer = releases / 'CURRENT'
    if pointer.is_symlink() or (pointer.exists() and not pointer.is_file()):
        raise ValueError('CURRENT must be a regular file')
    if pointer.exists():
        name = pointer.read_text(encoding='utf-8').strip()
        if not name or name.startswith('.') or Path(name).name != name:
            raise ValueError('CURRENT must name one release directory')
        active = releases / name
        if active.is_symlink() or not (active / 'manifest.json').is_file():
            raise ValueError('CURRENT references an invalid release')

    for path in releases.iterdir():
        if path.name.startswith('.') or not path.is_dir():
            continue
        if path.is_symlink():
            raise ValueError('published release directory must not be a symlink')
        manifest_path = path / 'manifest.json'
        if manifest_path.is_symlink():
            raise ValueError('published manifest must not be a symlink')
        if not manifest_path.exists():
            continue
        if not manifest_path.is_file():
            raise ValueError('published manifest must be a regular file')
        manifest = json.loads(manifest_path.read_bytes())
        if manifest['dataset_id'] == bundle.dataset.dataset_id:
            if manifest['dataset_sha256'] != bundle.dataset_sha256 or manifest['file_hashes'] != bundle.file_hashes:
                raise ValueError(f'dataset conflict with existing release {path.name}')


@contextmanager
def private_stage(releases, bundle):
    releases = Path(releases)
    releases.mkdir(parents=True, exist_ok=True)
    lock_flags = os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR
    with os.fdopen(os.open(releases / '.builder.lock', lock_flags, 0o600), 'r+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another builder holds the releases lock') from exc
        _reject_conflict(releases, bundle)
        parent = releases / '.staging'
        parent.mkdir(mode=0o700, exist_ok=True)
        if parent.is_symlink() or parent.stat().st_dev != releases.stat().st_dev:
            raise ValueError('staging must be a local directory on the releases filesystem')
        path = Path(tempfile.mkdtemp(dir=parent, prefix='db1-'))
        try:
            yield path
        except BaseException:
            shutil.rmtree(path)
            raise


def save_sources(stage, bundle):
    root = stage / 'source'
    root.mkdir()
    for name, raw in bundle.files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (root / 'SHA256SUMS').write_bytes(bundle.manifest_bytes)
