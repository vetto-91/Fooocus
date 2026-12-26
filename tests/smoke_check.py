"""Lightweight smoke checks for Fooocus (runs without GPU or downloaded models)."""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_model_loader_security():
    from modules.model_loader import load_file_from_url

    with tempfile.TemporaryDirectory() as tmp:
        # Block non-HTTPS schemes
        try:
            load_file_from_url("http://huggingface.co/test.bin", model_dir=tmp, file_name="test.bin")
            raise AssertionError("Expected ValueError for HTTP URL")
        except ValueError:
            pass

        # Block untrusted LAN / SSRF hosts
        try:
            load_file_from_url("https://127.0.0.1/secret.bin", model_dir=tmp, file_name="secret.bin")
            raise AssertionError("Expected ValueError for untrusted host")
        except ValueError:
            pass

        # Block path traversal in file_name
        try:
            load_file_from_url("https://huggingface.co/lllyasviel/misc/resolve/main/x.bin", model_dir=tmp, file_name="../escape.bin")
            raise AssertionError("Expected ValueError for path traversal")
        except ValueError:
            pass


def test_path_traversal_guard():
    try:
        from modules.util import get_file_from_folder_list
    except ModuleNotFoundError as exc:
        print(f"Skipping test_path_traversal_guard (optional dep not installed locally: {exc.name})")
        return

    with tempfile.TemporaryDirectory() as tmp:
        try:
            get_file_from_folder_list("../../etc/passwd", [tmp])
            raise AssertionError("Expected ValueError for path traversal")
        except ValueError:
            pass

        ok_path = get_file_from_folder_list("model.safetensors", [tmp])
        assert os.path.commonpath([os.path.realpath(tmp), ok_path]) == os.path.realpath(tmp)


def test_html_escaping():
    from modules.html import make_progress_html

    rendered = make_progress_html(50, "<script>alert(1)</script>")
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_checkpoint_pickle_allowlist():
    import pickle
    import io
    from ldm_patched.modules.checkpoint_pickle import Unpickler

    # Builtin os.system must be rejected
    class Bad:
        def __reduce__(self):
            return (os.system, ("echo blocked",))

    payload = pickle.dumps(Bad())
    try:
        Unpickler(io.BytesIO(payload)).load()
        raise AssertionError("Expected UnpicklingError for os.system")
    except pickle.UnpicklingError:
        pass


def test_auth_pbkdf2_and_bounded_ratelimit():
    import hashlib
    import modules.auth as auth

    salt = b"0123456789abcdef"
    iters = 100_000
    dk = hashlib.pbkdf2_hmac("sha256", b"StrongPass!", salt, iters).hex()
    auth.auth_dict = {"admin": f"pbkdf2_sha256${iters}${salt.hex()}${dk}"}
    auth._FAILED_ATTEMPTS.clear()

    assert auth.check_auth("admin", "StrongPass!") is True
    assert auth.check_auth("admin", "wrong") is False

    # Flood with > _MAX_TRACKED_USERS random usernames; memory map must stay bounded
    for i in range(auth._MAX_TRACKED_USERS + 200):
        auth.check_auth(f"ghost_{i}", "bad")
    assert len(auth._FAILED_ATTEMPTS) <= auth._MAX_TRACKED_USERS


def test_symlink_escape_blocked_in_folder_scan():
    from modules.extra_utils import get_files_from_folder

    with tempfile.TemporaryDirectory() as allowed_dir, tempfile.TemporaryDirectory() as outside_dir:
        secret = os.path.join(outside_dir, "secret.txt")
        with open(secret, "w", encoding="utf-8") as f:
            f.write("top-secret")
        inside = os.path.join(allowed_dir, "legit.txt")
        with open(inside, "w", encoding="utf-8") as f:
            f.write("ok")
        os.symlink(secret, os.path.join(allowed_dir, "escape.txt"))

        found = get_files_from_folder(allowed_dir, extensions=[".txt"])
        assert found == ["legit.txt"], f"Symlink escape was not filtered: {found}"


def test_protected_dir_deletion_guard():
    from modules.launch_util import delete_folder_content, script_path

    assert delete_folder_content("/") is False
    assert delete_folder_content(script_path) is False


def test_dynamic_import_namespace_guard():
    try:
        from ldm_patched.ldm.util import get_obj_from_str
    except ModuleNotFoundError as exc:
        print(f"Skipping test_dynamic_import_namespace_guard (optional dep missing locally: {exc.name})")
        return

    try:
        get_obj_from_str("os.system")
        raise AssertionError("Expected ValueError for disallowed dynamic import os.system")
    except ValueError:
        pass


if __name__ == "__main__":
    test_model_loader_security()
    test_path_traversal_guard()
    test_html_escaping()
    test_checkpoint_pickle_allowlist()
    test_auth_pbkdf2_and_bounded_ratelimit()
    test_symlink_escape_blocked_in_folder_scan()
    test_protected_dir_deletion_guard()
    test_dynamic_import_namespace_guard()
    print("ALL SMOKE CHECKS PASSED")
