import hashlib
import hmac
import json
import os
import threading
import time
from os.path import exists

import modules.constants as constants

_DUMMY_HASH = '0' * 64
_DUMMY_SALT = b'fooocus_dummy_auth_salt_v3_1_0__'
_MIN_PBKDF2_ITERATIONS = 100_000
_DEFAULT_PBKDF2_ITERATIONS = 600_000
_MAX_PBKDF2_ITERATIONS = 5_000_000
_MAX_USERNAME_LENGTH = 128
_MAX_PASSWORD_LENGTH = 1024

_AUTH_LOCK = threading.Lock()
# Unknown usernames (bounded map to prevent memory exhaustion)
_FAILED_ATTEMPTS: dict[str, list[float]] = {}
# Known configured usernames (never evicted by unknown username floods)
_KNOWN_FAILED_ATTEMPTS: dict[str, list[float]] = {}
_MAX_FAILED_ATTEMPTS = 10
_RATE_WINDOW_SECONDS = 60.0
_MAX_TRACKED_USERS = 1024


def get_auth_candidate_paths() -> list[str]:
    candidates: list[str] = []
    env_path = os.environ.get('AUTH_PATH', '').strip()
    if env_path:
        candidates.append(env_path)
    datadir = os.environ.get('DATADIR', '').strip()
    if datadir:
        candidates.append(os.path.join(datadir, constants.AUTH_FILENAME))
    candidates.append(constants.AUTH_FILENAME)
    deduped: list[str] = []
    for p in candidates:
        if p not in deduped:
            deduped.append(p)
    return deduped


def _prune_failed_attempts(now: float) -> None:
    expired = [u for u, ts in _FAILED_ATTEMPTS.items() if not ts or (now - ts[-1]) >= _RATE_WINDOW_SECONDS]
    for u in expired:
        _FAILED_ATTEMPTS.pop(u, None)
    while len(_FAILED_ATTEMPTS) >= _MAX_TRACKED_USERS:
        _FAILED_ATTEMPTS.pop(next(iter(_FAILED_ATTEMPTS)), None)


def _dummy_verify(password: str) -> None:
    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), _DUMMY_SALT, _MIN_PBKDF2_ITERATIONS)
    hmac.compare_digest(dk.hex(), _DUMMY_HASH)


def _verify_password(password: str, stored: str) -> bool:
    """Verify password against pbkdf2_sha256$<iters>$<salt_hex>$<hash_hex> or legacy SHA-256 hex."""
    if stored.startswith('pbkdf2_sha256$'):
        try:
            _, iter_str, salt_hex, hash_hex = stored.split('$', 3)
            iterations = int(iter_str)
            if not (_MIN_PBKDF2_ITERATIONS <= iterations <= _MAX_PBKDF2_ITERATIONS):
                _dummy_verify(password)
                return False
            salt = bytes.fromhex(salt_hex)
            if len(salt) < 8 or len(salt) > 128:
                _dummy_verify(password)
                return False
            dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, iterations)
            return hmac.compare_digest(dk.hex(), hash_hex.lower())
        except Exception:
            return False
    provided_hash = hashlib.sha256(password.encode('utf-8')).hexdigest()
    return hmac.compare_digest(provided_hash, stored.lower())


def auth_list_to_dict(auth_list):
    parsed_dict = {}
    for auth_data in auth_list:
        if not isinstance(auth_data, dict) or 'user' not in auth_data:
            continue
        user = str(auth_data['user'])
        if 'hash' in auth_data:
            h = str(auth_data['hash'])
            if not h.startswith('pbkdf2_sha256$'):
                print(
                    f"[Security Warning] Legacy unsalted SHA-256 hash detected for user '{user}'. "
                    f"Migrate to 'pbkdf2_sha256${_DEFAULT_PBKDF2_ITERATIONS}$<salt_hex>$<dk_hex>'."
                )
            parsed_dict[user] = h
        elif 'pass' in auth_data:
            salt = os.urandom(16)
            dk = hashlib.pbkdf2_hmac(
                'sha256',
                str(auth_data['pass']).encode('utf-8'),
                salt,
                _DEFAULT_PBKDF2_ITERATIONS,
            )
            print(
                f"[Security Warning] Plaintext password detected in {constants.AUTH_FILENAME} for user '{user}'. "
                f"Upgraded to PBKDF2-HMAC-SHA256 in memory; replace plaintext on disk with a pbkdf2_sha256 hash."
            )
            parsed_dict[user] = f'pbkdf2_sha256${_DEFAULT_PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}'
    return parsed_dict


def load_auth_data(filename=None):
    paths_to_check = [filename] if filename is not None else get_auth_candidate_paths()
    for candidate in paths_to_check:
        if candidate and exists(candidate):
            try:
                st = os.stat(candidate)
                if os.name != 'nt' and (st.st_mode & 0o077) != 0:
                    print(
                        f"[Security Warning] {candidate} has permissive file mode ({oct(st.st_mode & 0o777)}); "
                        f"recommended chmod 600."
                    )
            except OSError:
                pass
            try:
                with open(candidate, encoding='utf-8') as auth_file:
                    auth_obj = json.load(auth_file)
                    if isinstance(auth_obj, list) and len(auth_obj) > 0:
                        loaded = auth_list_to_dict(auth_obj)
                        if loaded:
                            return loaded
            except Exception as e:
                print('load_auth_data, e: ' + str(e))
    return None


auth_dict = load_auth_data()
auth_enabled = auth_dict is not None


def check_auth(user, password):
    if not auth_dict or not isinstance(user, str) or not isinstance(password, str):
        return False
    if not user or len(user) > _MAX_USERNAME_LENGTH or len(password) > _MAX_PASSWORD_LENGTH:
        return False

    is_known_user = user in auth_dict
    now = time.monotonic()

    with _AUTH_LOCK:
        bucket_map = _KNOWN_FAILED_ATTEMPTS if is_known_user else _FAILED_ATTEMPTS
        attempts = [t for t in bucket_map.get(user, []) if now - t < _RATE_WINDOW_SECONDS]
        if len(attempts) >= _MAX_FAILED_ATTEMPTS:
            bucket_map[user] = attempts
            return False

    expected_hash = auth_dict.get(user)
    if expected_hash is None:
        _dummy_verify(password)
        ok = False
    else:
        ok = _verify_password(password, expected_hash)

    with _AUTH_LOCK:
        if is_known_user:
            if ok:
                _KNOWN_FAILED_ATTEMPTS.pop(user, None)
            else:
                attempts = [t for t in _KNOWN_FAILED_ATTEMPTS.get(user, []) if now - t < _RATE_WINDOW_SECONDS]
                attempts.append(now)
                _KNOWN_FAILED_ATTEMPTS[user] = attempts
        else:
            if user not in _FAILED_ATTEMPTS and len(_FAILED_ATTEMPTS) >= _MAX_TRACKED_USERS:
                _prune_failed_attempts(now)
            attempts = [t for t in _FAILED_ATTEMPTS.get(user, []) if now - t < _RATE_WINDOW_SECONDS]
            attempts.append(now)
            _FAILED_ATTEMPTS[user] = attempts

    return ok
