import hashlib
import ipaddress
import os
import socket
import ssl
import tempfile
import threading
import urllib.error
import urllib.request
from typing import Optional
from urllib.parse import urljoin, urlparse

ALLOWED_MODEL_HOSTS = {
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "dl.fbaipublicfiles.com",
    "storage.googleapis.com",
}

ALLOWED_REDIRECT_HOST_SUFFIXES = (
    ".huggingface.co",
    ".hf.co",
    ".githubusercontent.com",
    ".cloudfront.net",
    ".amazonaws.com",
    ".googleapis.com",
    ".fbaipublicfiles.com",
)

_MAX_REDIRECTS = 5
_SOCKET_TIMEOUT_SECONDS = 60
_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[str, threading.Lock] = {}


def _get_file_lock(path: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(path)
        if lock is None:
            if len(_FILE_LOCKS) > 512:
                _FILE_LOCKS.clear()
            lock = threading.Lock()
            _FILE_LOCKS[path] = lock
        return lock


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve_hf_mirror() -> tuple[str, Optional[str]]:
    raw_mirror = os.environ.get("HF_MIRROR", "").strip()
    if not raw_mirror:
        return "https://huggingface.co", None
    domain = raw_mirror.rstrip('/')
    parsed = urlparse(domain)
    if parsed.scheme != 'https' or not parsed.hostname:
        raise ValueError(f'HF_MIRROR must be a valid https:// URL, got: {raw_mirror!r}')
    return domain, parsed.hostname.lower()


def _apply_hf_mirror(url: str, mirror_domain: str) -> str:
    if url == "https://huggingface.co":
        return mirror_domain
    if url.startswith("https://huggingface.co/"):
        return mirror_domain + url[len("https://huggingface.co"):]
    return url


def is_allowed_model_url(url: str) -> bool:
    if not isinstance(url, str) or not url:
        return False
    try:
        mirror_domain, mirror_host = _resolve_hf_mirror()
    except ValueError:
        return False
    rewritten = _apply_hf_mirror(url, mirror_domain)
    parsed = urlparse(rewritten)
    if parsed.scheme != 'https' or not parsed.hostname:
        return False
    allowed_hosts = set(ALLOWED_MODEL_HOSTS)
    if mirror_host:
        allowed_hosts.add(mirror_host)
    return parsed.hostname.lower() in allowed_hosts


def _is_allowed_redirect_host(hostname: str, mirror_host: Optional[str]) -> bool:
    host = hostname.lower()
    if host in ALLOWED_MODEL_HOSTS:
        return True
    if mirror_host and host == mirror_host:
        return True
    return any(host.endswith(suffix) for suffix in ALLOWED_REDIRECT_HOST_SUFFIXES)


def _validate_host_public_ips(hostname: str, *, allow_private: bool = False) -> None:
    try:
        infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f'Failed to resolve model host {hostname!r}: {exc}') from exc

    if not infos:
        raise ValueError(f'No DNS records returned for model host {hostname!r}')

    for info in infos:
        ip_str = info[4][0].split('%', 1)[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not allow_private and not ip_obj.is_global:
            raise ValueError(f'Blocked non-public IP address {ip_str} for model host {hostname!r}')


class _SafeHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, mirror_host: Optional[str] = None):
        super().__init__()
        self.mirror_host = mirror_host
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirect_count += 1
        if self.redirect_count > _MAX_REDIRECTS:
            raise urllib.error.HTTPError(req.full_url, code, "Too many redirects", headers, fp)

        resolved_url = urljoin(req.full_url, newurl)
        parsed = urlparse(resolved_url)
        if parsed.scheme != 'https':
            raise ValueError(f'Blocked insecure redirect scheme during model download: {parsed.scheme!r}')
        host = (parsed.hostname or '').lower()
        if not host or not _is_allowed_redirect_host(host, self.mirror_host):
            raise ValueError(f'Blocked redirect to untrusted host during model download: {host!r}')
        _validate_host_public_ips(
            host,
            allow_private=bool(self.mirror_host and host == self.mirror_host),
        )
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def _download_stream_to_file(
    url: str,
    dst_file: str,
    *,
    progress: bool,
    mirror_host: Optional[str],
) -> None:
    ssl_ctx = ssl.create_default_context()
    redirect_handler = _SafeHTTPSRedirectHandler(mirror_host=mirror_host)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl_ctx),
        redirect_handler,
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Fooocus/3.1"})
    with opener.open(req, timeout=_SOCKET_TIMEOUT_SECONDS) as resp:
        total_header = resp.headers.get("Content-Length")
        total = int(total_header) if total_header and total_header.isdigit() else None

        pbar = None
        if progress:
            try:
                from tqdm import tqdm
                pbar = tqdm(total=total, unit='B', unit_scale=True, unit_divisor=1024)
            except Exception:
                pbar = None

        try:
            with open(dst_file, 'wb') as out_fp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fp.write(chunk)
                    if pbar is not None:
                        pbar.update(len(chunk))
        finally:
            if pbar is not None:
                pbar.close()


def load_file_from_url(
        url: str,
        *,
        model_dir: str,
        progress: bool = True,
        file_name: Optional[str] = None,
        expected_sha256: Optional[str] = None,
) -> str:
    """Download a file from `url` into `model_dir` atomically, verifying host/redirect allowlists and optional SHA-256."""
    if not isinstance(url, str) or not url:
        raise ValueError('Model download URL must be a non-empty string')

    mirror_domain, mirror_host = _resolve_hf_mirror()
    url = _apply_hf_mirror(url, mirror_domain)
    parsed_url = urlparse(url)

    allowed_hosts = set(ALLOWED_MODEL_HOSTS)
    if mirror_host:
        allowed_hosts.add(mirror_host)

    if parsed_url.scheme != 'https':
        raise ValueError(f'Unsupported URL scheme for model download (HTTPS required): {parsed_url.scheme}')
    if not parsed_url.hostname or parsed_url.hostname.lower() not in allowed_hosts:
        raise ValueError(f'Blocked model download from untrusted host: {parsed_url.hostname}')

    os.makedirs(model_dir, exist_ok=True)
    if not file_name:
        file_name = os.path.basename(parsed_url.path)
    if not file_name or file_name in ('.', '..'):
        raise ValueError(f'Invalid model file name: {file_name!r}')

    model_dir_abs = os.path.abspath(os.path.realpath(model_dir))
    candidate_path = os.path.join(model_dir_abs, file_name)
    if os.path.islink(candidate_path):
        raise ValueError(f'Refusing to write model to symlink path: {file_name}')
    cached_file = os.path.abspath(os.path.realpath(candidate_path))
    if os.path.commonpath([model_dir_abs, cached_file]) != model_dir_abs or cached_file == model_dir_abs:
        raise ValueError(f'Path traversal detected in model file name: {file_name}')

    if os.path.isfile(cached_file):
        return cached_file

    file_lock = _get_file_lock(cached_file)
    with file_lock:
        if os.path.isfile(cached_file):
            return cached_file

        host_lower = parsed_url.hostname.lower()
        _validate_host_public_ips(
            host_lower,
            allow_private=bool(mirror_host and host_lower == mirror_host),
        )

        os.makedirs(os.path.dirname(cached_file), exist_ok=True)
        fd, tmp_file = tempfile.mkstemp(
            dir=os.path.dirname(cached_file),
            prefix=f'.{os.path.basename(cached_file)}.',
            suffix='.part',
        )
        os.close(fd)

        print(f'Downloading: "{url}" to {cached_file}\n')
        try:
            _download_stream_to_file(url, tmp_file, progress=progress, mirror_host=mirror_host)
            if expected_sha256:
                actual_sha256 = _file_sha256(tmp_file)
                if actual_sha256.lower() != expected_sha256.lower():
                    raise ValueError(
                        f'SHA-256 mismatch for {file_name}: expected {expected_sha256}, got {actual_sha256}'
                    )
            os.chmod(tmp_file, 0o644)
            os.replace(tmp_file, cached_file)
        except Exception:
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
            raise

    return cached_file
