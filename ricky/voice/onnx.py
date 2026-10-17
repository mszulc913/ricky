import urllib.request
from functools import cache
from pathlib import Path

import onnxruntime

from ricky.logging import get_logger

logger = get_logger()

onnxruntime.set_default_logger_severity(3)

_MODEL_CACHE = Path.home() / ".cache" / "ricky"


class ModelDownloadError(Exception): ...


@cache
def load_session(path: Path) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"], sess_options=options
    )


def download_model(url: str) -> Path:
    path = _MODEL_CACHE / _cache_name(url)
    if path.exists():
        return path

    logger.info("downloading model", url=url, dest=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    download = path.with_suffix(".download")
    try:
        download.write_bytes(_fetch(url))
    except OSError as e:
        raise ModelDownloadError(f"could not download {url}: {e}") from e
    download.replace(path)  # an interrupted download must not poison the cache
    return path


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        content = response.read()
        content_type = response.headers.get_content_type()
    if not content or "html" in content_type or content_type.startswith("text/"):
        raise ModelDownloadError(f"{url} did not return a model")
    return content


def _cache_name(url: str) -> str:
    return url.removeprefix("https://").removeprefix("http://").replace("/", "_")
