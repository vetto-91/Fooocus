"""Lightweight smoke checks for Fooocus (runs without GPU or downloaded models)."""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_model_loader_security():
    from modules.model_loader import load_file_from_url, _SafeHTTPSRedirectHandler, _apply_hf_mirror, is_allowed_model_url
    import urllib.request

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

        # Block lookalike prefix rewrite bug (https://huggingface.co.evil.tld)
        assert _apply_hf_mirror("https://huggingface.co.evil.tld/a.bin", "https://mirror.example.com") == "https://huggingface.co.evil.tld/a.bin"
        assert is_allowed_model_url("https://huggingface.co.evil.tld/a.bin") is False

        # Block HTTP downgrade & internal LAN SSRF on 302 redirects
        handler = _SafeHTTPSRedirectHandler()
        orig_req = urllib.request.Request("https://huggingface.co/model.bin")
        for bad_redirect in ("http://huggingface.co/model.bin", "https://127.0.0.1/admin", "https://192.168.1.1/secret"):
            try:
                handler.redirect_request(orig_req, None, 302, "Found", {}, bad_redirect)
                raise AssertionError(f"Expected redirect block for {bad_redirect}")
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
    import ldm_patched.modules.checkpoint_pickle as cp

    # Builtin os.system must be rejected via both Unpickler AND checkpoint_pickle.load / loads
    class Bad:
        def __reduce__(self):
            return (os.system, ("echo blocked",))

    payload = pickle.dumps(Bad())
    for loader_fn in (
        lambda b: cp.Unpickler(io.BytesIO(b)).load(),
        lambda b: cp.load(io.BytesIO(b)),
        lambda b: cp.loads(b),
    ):
        try:
            loader_fn(payload)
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
    auth._KNOWN_FAILED_ATTEMPTS.clear()

    assert auth.check_auth("admin", "StrongPass!") is True
    assert auth.check_auth("admin", "wrong") is False
    # Reject oversized password DoS
    assert auth.check_auth("admin", "A" * 5000) is False

    # Record 9 failed attempts for 'admin', then flood > _MAX_TRACKED_USERS fake usernames:
    # 'admin' rate-limit counter MUST NOT be evicted by fake username floods!
    auth._KNOWN_FAILED_ATTEMPTS.clear()
    for _ in range(auth._MAX_FAILED_ATTEMPTS):
        assert auth.check_auth("admin", "wrong") is False

    orig_max_tracked = auth._MAX_TRACKED_USERS
    try:
        auth._MAX_TRACKED_USERS = 16
        for i in range(auth._MAX_TRACKED_USERS + 10):
            auth.check_auth(f"ghost_{i}", "bad")
        assert len(auth._FAILED_ATTEMPTS) <= auth._MAX_TRACKED_USERS
        # Admin must still be rate-limited despite fake user flood exceeding _MAX_TRACKED_USERS
        assert auth.check_auth("admin", "StrongPass!") is False
    finally:
        auth._MAX_TRACKED_USERS = orig_max_tracked
    auth._KNOWN_FAILED_ATTEMPTS.clear()
    assert auth.check_auth("admin", "StrongPass!") is True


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

            # 3. Block deletion while generating (session flag OR active worker inference_session) or without confirmation
            ckpt_key = next(i["key"] for i in items if i["rel_path"] == "Juggernaut-XI-byRunDiffusion.safetensors")
            ok, _msg, freed = mm.delete_selected_models([ckpt_key], confirmed=True, is_generating=True)
            assert ok is False and freed == 0 and os.path.isfile(big_ckpt)

            with mm.inference_session():
                ok, _msg, freed = mm.delete_selected_models([ckpt_key], confirmed=True, is_generating=False)
                assert ok is False and freed == 0 and os.path.isfile(big_ckpt)

            ok, _msg, freed = mm.delete_selected_models([ckpt_key], confirmed=False, is_generating=False)
            assert ok is False and freed == 0 and os.path.isfile(big_ckpt)

            # 3b. Markdown injection characters in model filenames must be escaped in status output
            weird_lora = os.path.join(lora_dir, "bad`![x](evil.png)`name.safetensors")
            with open(weird_lora, "wb") as f:
                f.write(b"W" * 128)
            weird_key = next(i["key"] for i in mm.list_installed_models() if "evil.png" in i["rel_path"])
            ok, status_md, _ = mm.delete_selected_models([weird_key], confirmed=True, is_generating=False)
            assert ok is True and "![x](" not in status_md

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


def test_prompt_arrays_and_redos_guards():
    import re
    import time
    from modules.sdxl_styles import apply_arrays

    # 2,000 [[a,b]] tokens must neither hit RecursionError nor float OverflowError
    heavy_prompt = " ".join("[[red,blue]]" for _ in range(2000))
    out = apply_arrays(heavy_prompt, 42)
    assert out.startswith(("red ", "blue "))

    # Linear-time parameter regex check on 32 KB uncolonized word line
    re_param = re.compile(r'(?:^|,)\s*(\w[\w \-/]{0,63}):\s*("(?:\\.|[^\\"])*"|[^,]*)')
    t0 = time.perf_counter()
    assert re_param.findall("a " * 16000) == []
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"re_param took too long ({elapsed:.2f}s)"
    sample = 'Steps: 30, Sampler: Euler a, Lora hashes: "foo: 1234, bar: 5678", Size: 1152x896'
    parsed = dict(re_param.findall(sample))
    assert parsed["Steps"] == "30" and parsed["Size"] == "1152x896"


def test_transformers5_clip_compat_ast():
    import ast

    src = open(ROOT / "modules" / "patch_clip.py", encoding="utf-8").read()
    tree = ast.parse(src)
    wrapper_cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_CLIPTextModelCompatWrapper"),
        None,
    )
    assert wrapper_cls is not None, "Missing _CLIPTextModelCompatWrapper in modules/patch_clip.py"
    methods = {n.name for n in wrapper_cls.body if isinstance(n, ast.FunctionDef)}
    for required in ("__init__", "get_input_embeddings", "set_input_embeddings", "forward"):
        assert required in methods, f"Missing {required} on _CLIPTextModelCompatWrapper"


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
    test_prompt_arrays_and_redos_guards()
    test_transformers5_clip_compat_ast()
    print("ALL SMOKE CHECKS PASSED")
