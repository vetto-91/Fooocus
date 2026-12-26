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


def test_model_manager_storage_and_redownload():
    with tempfile.TemporaryDirectory() as tmp_cfg, tempfile.TemporaryDirectory() as tmp_models, tempfile.TemporaryDirectory() as outside_dir:
        os.environ.setdefault("config_path", os.path.join(tmp_cfg, "config.txt"))
        os.environ.setdefault("config_example_path", os.path.join(tmp_cfg, "config_tutorial.txt"))

        import modules.config as cfg
        import modules.model_manager as mm

        orig_ckpts = cfg.paths_checkpoints
        orig_loras = cfg.paths_loras
        ckpt_dir = os.path.join(tmp_models, "checkpoints")
        lora_dir = os.path.join(tmp_models, "loras")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(lora_dir, exist_ok=True)

        try:
            cfg.paths_checkpoints = [ckpt_dir]
            cfg.paths_loras = [lora_dir]

            # 1. Verify known preset & built-in download URLs (both new and legacy models)
            known = mm.get_known_download_urls()
            for expected_ckpt in (
                "Juggernaut-XI-byRunDiffusion.safetensors",
                "RealVisXL_V5.0_fp16.safetensors",
                "animagine-xl-4.0.safetensors",
                "juggernautXL_v8Rundiffusion.safetensors",
            ):
                assert expected_ckpt in known["checkpoint"], f"Missing preset URL for {expected_ckpt}"
                assert mm.is_known_downloadable(expected_ckpt, "checkpoint") is True

            assert mm.is_known_downloadable("sdxl_lightning_4step_lora.safetensors", "lora") is True
            assert mm.is_known_downloadable("custom_private_model.safetensors", "checkpoint") is False

            # 2. Create fake models + symlink escape attempt
            big_ckpt = os.path.join(ckpt_dir, "Juggernaut-XI-byRunDiffusion.safetensors")
            small_lora = os.path.join(lora_dir, "custom_lora.safetensors")
            outside_file = os.path.join(outside_dir, "outside.safetensors")
            with open(big_ckpt, "wb") as f:
                f.write(b"A" * 4096)
            with open(small_lora, "wb") as f:
                f.write(b"B" * 1024)
            with open(outside_file, "wb") as f:
                f.write(b"S" * 2048)
            os.symlink(outside_file, os.path.join(ckpt_dir, "escape_link.safetensors"))

            items = mm.list_installed_models()
            listed_names = [os.path.basename(i["real_path"]) for i in items]
            assert "Juggernaut-XI-byRunDiffusion.safetensors" in listed_names
            assert "custom_lora.safetensors" in listed_names
            assert "escape_link.safetensors" not in listed_names
            assert "outside.safetensors" not in listed_names
            # Sorted largest-first
            ckpt_idx = listed_names.index("Juggernaut-XI-byRunDiffusion.safetensors")
            lora_idx = listed_names.index("custom_lora.safetensors")
            assert ckpt_idx < lora_idx

            # 3. Block deletion while generating or without confirmation
            ckpt_key = next(i["key"] for i in items if i["rel_path"] == "Juggernaut-XI-byRunDiffusion.safetensors")
            ok, _msg, freed = mm.delete_selected_models([ckpt_key], confirmed=True, is_generating=True)
            assert ok is False and freed == 0 and os.path.isfile(big_ckpt)

            ok, _msg, freed = mm.delete_selected_models([ckpt_key], confirmed=False, is_generating=False)
            assert ok is False and freed == 0 and os.path.isfile(big_ckpt)

            # 4. Block path traversal & symlink keys
            ok, _msg, freed = mm.delete_selected_models(
                ["checkpoint::0::../../outside.safetensors", "checkpoint::0::escape_link.safetensors"],
                confirmed=True,
                is_generating=False,
            )
            assert ok is False and freed == 0 and os.path.isfile(outside_file)

            # 5. Valid deletion frees exact bytes
            ok, _msg, freed = mm.delete_selected_models([ckpt_key], confirmed=True, is_generating=False)
            assert ok is True and freed == 4096 and not os.path.exists(big_ckpt)

            # 6. On-demand auto-redownload invokes loader with matching preset URL when missing
            redownload_calls = []

            def _fake_downloader(url, model_dir, file_name=None, **kwargs):
                redownload_calls.append((url, model_dir, file_name))
                restored = os.path.join(model_dir, file_name)
                with open(restored, "wb") as fp:
                    fp.write(b"R" * 512)
                return restored

            orig_loader = mm.load_file_from_url
            mm.load_file_from_url = _fake_downloader
            try:
                restored_path = mm.ensure_model_available("Juggernaut-XI-byRunDiffusion.safetensors", "checkpoint")
                assert restored_path == big_ckpt and os.path.isfile(big_ckpt)
                assert len(redownload_calls) == 1
                assert "Juggernaut-XI-byRunDiffusion.safetensors" in redownload_calls[0][0]
            finally:
                mm.load_file_from_url = orig_loader
        finally:
            cfg.paths_checkpoints = orig_ckpts
            cfg.paths_loras = orig_loras


if __name__ == "__main__":
    test_model_loader_security()
    test_path_traversal_guard()
    test_html_escaping()
    test_checkpoint_pickle_allowlist()
    test_auth_pbkdf2_and_bounded_ratelimit()
    test_symlink_escape_blocked_in_folder_scan()
    test_protected_dir_deletion_guard()
    test_dynamic_import_namespace_guard()
    test_model_manager_storage_and_redownload()
    print("ALL SMOKE CHECKS PASSED")
