import contextlib
import gc
import html
import json
import os
import shutil
import sys
import threading

import args_manager
import modules.config
import modules.flags
from modules.model_loader import is_allowed_model_url, load_file_from_url

_DELETE_LOCK = threading.Lock()
_INFERENCE_COND = threading.Condition(threading.Lock())
_ACTIVE_INFERENCE_JOBS = 0
_EXCLUSIVE_DELETE_ACTIVE = False
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROTECTED_PREFIXES = ('/content/app/models.org',)

MODEL_EXTENSIONS = (
    '.safetensors',
    '.ckpt',
    '.pth',
    '.pt',
    '.bin',
    '.onnx',
    '.fooocus.patch',
    '.corrupted',
)

_BUILTIN_KNOWN_URLS: dict[str, dict[str, str]] = {
    'checkpoint': {},
    'lora': {
        'sdxl_lcm_lora.safetensors': 'https://huggingface.co/lllyasviel/misc/resolve/main/sdxl_lcm_lora.safetensors',
        'sdxl_lightning_4step_lora.safetensors': 'https://huggingface.co/mashb1t/misc/resolve/main/sdxl_lightning_4step_lora.safetensors',
        'sdxl_hyper_sd_4step_lora.safetensors': 'https://huggingface.co/mashb1t/misc/resolve/main/sdxl_hyper_sd_4step_lora.safetensors',
    },
    'vae': {},
    'embeddings': {},
    'inpaint': {
        'fooocus_inpaint_head.pth': 'https://huggingface.co/lllyasviel/fooocus_inpaint/resolve/main/fooocus_inpaint_head.pth',
        'inpaint.fooocus.patch': 'https://huggingface.co/lllyasviel/fooocus_inpaint/resolve/main/inpaint.fooocus.patch',
        'inpaint_v25.fooocus.patch': 'https://huggingface.co/lllyasviel/fooocus_inpaint/resolve/main/inpaint_v25.fooocus.patch',
        'inpaint_v26.fooocus.patch': 'https://huggingface.co/lllyasviel/fooocus_inpaint/resolve/main/inpaint_v26.fooocus.patch',
        'groundingdino_swint_ogc.pth': 'https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth',
    },
    'controlnet': {
        'control-lora-canny-rank128.safetensors': 'https://huggingface.co/lllyasviel/misc/resolve/main/control-lora-canny-rank128.safetensors',
        'fooocus_xl_cpds_128.safetensors': 'https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_xl_cpds_128.safetensors',
        'fooocus_ip_negative.safetensors': 'https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_ip_negative.safetensors',
        'ip-adapter-plus_sdxl_vit-h.bin': 'https://huggingface.co/lllyasviel/misc/resolve/main/ip-adapter-plus_sdxl_vit-h.bin',
        'ip-adapter-plus-face_sdxl_vit-h.bin': 'https://huggingface.co/lllyasviel/misc/resolve/main/ip-adapter-plus-face_sdxl_vit-h.bin',
        'detection_Resnet50_Final.pth': 'https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth',
        'detection_mobilenet0.25_Final.pth': 'https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_mobilenet0.25_Final.pth',
        'parsing_parsenet.pth': 'https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth',
        'parsing_bisenet.pth': 'https://github.com/xinntao/facexlib/releases/download/v0.2.0/parsing_bisenet.pth',
    },
    'clip_vision': {
        'clip_vision_vit_h.safetensors': 'https://huggingface.co/lllyasviel/misc/resolve/main/clip_vision_vit_h.safetensors',
        'model_base_caption_capfilt_large.pth': 'https://huggingface.co/lllyasviel/misc/resolve/main/model_base_caption_capfilt_large.pth',
        'wd-v1-4-moat-tagger-v2.onnx': 'https://huggingface.co/lllyasviel/misc/resolve/main/wd-v1-4-moat-tagger-v2.onnx',
    },
    'sam': {
        'sam_vit_b_01ec64.pth': 'https://huggingface.co/mashb1t/misc/resolve/main/sam_vit_b_01ec64.pth',
        'sam_vit_l_0b3195.pth': 'https://huggingface.co/mashb1t/misc/resolve/main/sam_vit_l_0b3195.pth',
        'sam_vit_h_4b8939.pth': 'https://huggingface.co/mashb1t/misc/resolve/main/sam_vit_h_4b8939.pth',
    },
    'upscale': {
        'fooocus_upscaler_s409985e5.bin': 'https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_upscaler_s409985e5.bin',
    },
    'safety_checker': {
        'stable-diffusion-safety-checker.bin': 'https://huggingface.co/mashb1t/misc/resolve/main/stable-diffusion-safety-checker.bin',
    },
}

_REMBG_AUTO_FILENAMES = {
    'u2net.onnx',
    'u2netp.onnx',
    'u2net_human_seg.onnx',
    'u2net_cloth_seg.onnx',
    'silueta.onnx',
    'isnet-general-use.onnx',
    'isnet-anime.onnx',
    'birefnet-general.onnx',
    'birefnet-general-lite.onnx',
    'birefnet-portrait.onnx',
}


@contextlib.contextmanager
def inference_session():
    """Shared reader lock held while worker or auxiliary GPU/CPU model tasks run."""
    global _ACTIVE_INFERENCE_JOBS
    with _INFERENCE_COND:
        while _EXCLUSIVE_DELETE_ACTIVE:
            _INFERENCE_COND.wait()
        _ACTIVE_INFERENCE_JOBS += 1
    try:
        yield
    finally:
        with _INFERENCE_COND:
            _ACTIVE_INFERENCE_JOBS = max(0, _ACTIVE_INFERENCE_JOBS - 1)
            _INFERENCE_COND.notify_all()


@contextlib.contextmanager
def _try_exclusive_delete_lock():
    """Non-blocking exclusive writer lock for safe model eviction + file deletion."""
    global _EXCLUSIVE_DELETE_ACTIVE
    worker_mod = sys.modules.get('modules.async_worker')
    acquired = False
    with _INFERENCE_COND:
        queued = len(getattr(worker_mod, 'async_tasks', [])) if worker_mod is not None else 0
        if not _EXCLUSIVE_DELETE_ACTIVE and _ACTIVE_INFERENCE_JOBS == 0 and queued == 0:
            _EXCLUSIVE_DELETE_ACTIVE = True
            acquired = True
    try:
        yield acquired
    finally:
        if acquired:
            with _INFERENCE_COND:
                _EXCLUSIVE_DELETE_ACTIVE = False
                _INFERENCE_COND.notify_all()


def _escape_md_inline(text: str) -> str:
    escaped = html.escape(str(text), quote=True)
    for ch in ('`', '[', ']', '(', ')', '*', '_', '!', '|', '\\'):
        escaped = escaped.replace(ch, f'&#{ord(ch)};')
    return escaped


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f'{num_bytes / (1024 ** 3):.2f} GB'
    if num_bytes >= 1024 ** 2:
        return f'{num_bytes / (1024 ** 2):.1f} MB'
    if num_bytes >= 1024:
        return f'{num_bytes / 1024:.1f} KB'
    return f'{num_bytes} B'


def get_managed_categories() -> dict[str, tuple[str, list[str]]]:
    def _as_list(val) -> list[str]:
        if isinstance(val, list):
            return list(val)
        return [val] if isinstance(val, str) else []

    return {
        'checkpoint': ('Checkpoint', _as_list(modules.config.paths_checkpoints)),
        'lora': ('LoRA', _as_list(modules.config.paths_loras)),
        'vae': ('VAE', _as_list(modules.config.path_vae)),
        'inpaint': ('Inpaint / Mask', _as_list(modules.config.path_inpaint)),
        'controlnet': ('ControlNet / IP-Adapter', _as_list(modules.config.path_controlnet)),
        'clip_vision': ('CLIP Vision / Tagger', _as_list(modules.config.path_clip_vision)),
        'sam': ('SAM', _as_list(modules.config.path_sam)),
        'upscale': ('Upscaler', _as_list(modules.config.path_upscale_models)),
        'safety_checker': ('Safety Checker', _as_list(modules.config.path_safety_checker)),
        'embeddings': ('Embedding', _as_list(modules.config.path_embeddings)),
    }


def get_known_download_urls() -> dict[str, dict[str, str]]:
    registry: dict[str, dict[str, str]] = {
        cat: dict(urls) for cat, urls in _BUILTIN_KNOWN_URLS.items()
    }

    def _register_mapping(cat: str, mapping: object):
        if not isinstance(mapping, dict):
            return
        bucket = registry.setdefault(cat, {})
        for fname, url in mapping.items():
            if isinstance(fname, str) and isinstance(url, str) and is_allowed_model_url(url):
                bucket.setdefault(fname, url)
                bucket.setdefault(os.path.basename(fname), url)

    _register_mapping('checkpoint', getattr(modules.config, 'checkpoint_downloads', {}))
    _register_mapping('lora', getattr(modules.config, 'lora_downloads', {}))
    _register_mapping('vae', getattr(modules.config, 'vae_downloads', {}))
    _register_mapping('embeddings', getattr(modules.config, 'embeddings_downloads', {}))

    presets_dir = os.path.join(_REPO_ROOT, 'presets')
    if os.path.isdir(presets_dir):
        for entry in sorted(os.listdir(presets_dir)):
            if not entry.endswith('.json'):
                continue
            preset_path = os.path.join(presets_dir, entry)
            try:
                with open(preset_path, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            _register_mapping('checkpoint', data.get('checkpoint_downloads'))
            _register_mapping('lora', data.get('lora_downloads'))
            _register_mapping('vae', data.get('vae_downloads'))
            _register_mapping('embeddings', data.get('embeddings_downloads'))

    return registry


def is_known_downloadable(filename: str | None, category: str) -> bool:
    if not filename or filename == 'None':
        return False
    base = os.path.basename(filename)
    if category == 'inpaint' and base in _REMBG_AUTO_FILENAMES:
        return True
    known = get_known_download_urls().get(category, {})
    return filename in known or base in known


def _resolve_file_in_folders(name: str, folders: list[str] | str) -> str:
    if not isinstance(folders, list):
        folders = [folders]
    if not isinstance(name, str) or name == '':
        raise ValueError(f'Invalid filename: {name}')

    for folder in folders:
        folder_abs = os.path.abspath(os.path.realpath(folder))
        filename = os.path.abspath(os.path.realpath(os.path.join(folder_abs, name)))
        if os.path.commonpath([folder_abs, filename]) != folder_abs:
            raise ValueError(f'Path traversal detected: {name}')
        if os.path.isfile(filename):
            return filename

    default_folder_abs = os.path.abspath(os.path.realpath(folders[0]))
    default_filename = os.path.abspath(os.path.realpath(os.path.join(default_folder_abs, name)))
    if os.path.commonpath([default_folder_abs, default_filename]) != default_folder_abs:
        raise ValueError(f'Path traversal detected: {name}')
    return default_filename


def ensure_model_available(filename: str | None, category: str) -> str | None:
    if not filename or filename == 'None':
        return None
    if category == 'vae' and filename == modules.flags.default_vae:
        return None

    categories = get_managed_categories()
    if category not in categories:
        return None
    target_dirs = categories[category][1]
    if not target_dirs:
        return None

    filepath = _resolve_file_in_folders(filename, target_dirs)
    if os.path.isfile(filepath):
        return filepath

    if getattr(args_manager.args, 'disable_preset_download', False):
        return filepath

    known = get_known_download_urls().get(category, {})
    url = known.get(filename) or known.get(os.path.basename(filename))
    if not url:
        return filepath

    model_dir = os.path.dirname(filepath)
    os.makedirs(model_dir, exist_ok=True)
    print(f'[ModelManager] Missing {category} [{filename}] on disk; re-downloading automatically...')
    downloaded = load_file_from_url(
        url=url,
        model_dir=model_dir,
        file_name=os.path.basename(filepath),
    )
    modules.config.update_files()
    return downloaded


def _is_protected_path(real_path: str) -> bool:
    return any(
        real_path == prefix or real_path.startswith(prefix + os.sep)
        for prefix in _PROTECTED_PREFIXES
    )


def list_installed_models() -> list[dict]:
    known = get_known_download_urls()
    seen_realpaths: set[str] = set()
    items: list[dict] = []

    for category, (cat_label, folders) in get_managed_categories().items():
        cat_known = known.get(category, {})
        for root_idx, folder in enumerate(folders):
            if not folder or not os.path.isdir(folder):
                continue
            root_real = os.path.abspath(os.path.realpath(folder))
            if _is_protected_path(root_real):
                continue

            for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
                # Do not traverse symlinked subdirectories
                dirnames[:] = [
                    d for d in dirnames
                    if not os.path.islink(os.path.join(dirpath, d))
                ]
                for fname in filenames:
                    if not fname.lower().endswith(MODEL_EXTENSIONS):
                        continue
                    candidate = os.path.join(dirpath, fname)
                    if os.path.islink(candidate) or not os.path.isfile(candidate):
                        continue
                    real_file = os.path.abspath(os.path.realpath(candidate))
                    if _is_protected_path(real_file):
                        continue
                    if os.path.commonpath([root_real, real_file]) != root_real:
                        continue
                    if real_file in seen_realpaths:
                        continue
                    try:
                        size_bytes = os.path.getsize(real_file)
                    except OSError:
                        continue

                    seen_realpaths.add(real_file)
                    rel_path = os.path.relpath(real_file, root_real)
                    auto_dl = (
                        rel_path in cat_known
                        or fname in cat_known
                        or (category == 'inpaint' and fname in _REMBG_AUTO_FILENAMES)
                    )
                    items.append({
                        'key': f'{category}::{root_idx}::{rel_path}',
                        'category': category,
                        'category_label': cat_label,
                        'rel_path': rel_path,
                        'real_path': real_file,
                        'size_bytes': size_bytes,
                        'auto_redownload': auto_dl,
                    })

    items.sort(key=lambda x: (-x['size_bytes'], x['category_label'], x['rel_path'].lower()))
    return items


def get_model_choices_and_summary() -> tuple[str, list[tuple[str, str]]]:
    items = list_installed_models()
    total_models_bytes = sum(i['size_bytes'] for i in items)

    disk_line = ''
    probe_dirs = modules.config.paths_checkpoints or ['.']
    probe_dir = probe_dirs[0] if os.path.exists(probe_dirs[0]) else '.'
    try:
        usage = shutil.disk_usage(probe_dir)
        disk_line = (
            f' | Spazio libero sul volume: **{format_bytes(usage.free)}** '
            f'su **{format_bytes(usage.total)}**'
        )
    except OSError:
        pass

    summary_md = (
        f'**Modelli installati:** {len(items)} (**{format_bytes(total_models_bytes)}** occupati)'
        f'{disk_line}\n\n'
        f'*I modelli contrassegnati con `🔄 Auto-redownload` vengono riscaricati in automatico '
        f'da Fooocus se richiesti di nuovo da un Preset o da una generazione.*'
    )

    choices: list[tuple[str, str]] = []
    for item in items:
        if item['rel_path'].lower().endswith('.corrupted'):
            badge = '⚠️ File corrotto / backup'
        elif item['auto_redownload']:
            badge = '🔄 Auto-redownload'
        else:
            badge = '⚠️ Locale / manuale'
        label = (
            f"[{item['category_label']}] {item['rel_path']} — "
            f"{format_bytes(item['size_bytes'])} ({badge})"
        )
        choices.append((label, item['key']))

    return summary_md, choices


def _evict_loaded_models(deleted_realpaths: set[str], deleted_categories: set[str]) -> bool:
    evicted = False
    deleted_basenames = {os.path.basename(p) for p in deleted_realpaths}

    dp = sys.modules.get('modules.default_pipeline')
    core = sys.modules.get('modules.core')
    if dp is not None and core is not None:
        base_file = getattr(getattr(dp, 'model_base', None), 'filename', None)
        base_vae = getattr(getattr(dp, 'model_base', None), 'vae_filename', None)
        base_real = os.path.abspath(os.path.realpath(base_file)) if isinstance(base_file, str) and base_file else None
        base_vae_real = os.path.abspath(os.path.realpath(base_vae)) if isinstance(base_vae, str) and base_vae else None

        ref_file = getattr(getattr(dp, 'model_refiner', None), 'filename', None)
        ref_real = os.path.abspath(os.path.realpath(ref_file)) if isinstance(ref_file, str) and ref_file else None

        if base_real in deleted_realpaths or base_vae_real in deleted_realpaths:
            dp.model_base = core.StableDiffusionModel()
            dp.final_unet = None
            dp.final_clip = None
            dp.final_vae = None
            evicted = True

        if ref_real in deleted_realpaths or base_real in deleted_realpaths:
            dp.model_refiner = core.StableDiffusionModel()
            dp.final_refiner_unet = None
            dp.final_refiner_vae = None
            evicted = True

        if 'lora' in deleted_categories:
            if getattr(dp, 'model_base', None) is not None:
                dp.model_base.visited_loras = ''
            if getattr(dp, 'model_refiner', None) is not None:
                dp.model_refiner.visited_loras = ''

        loaded_cn = getattr(dp, 'loaded_ControlNets', None)
        if isinstance(loaded_cn, dict):
            for k in list(loaded_cn.keys()):
                if isinstance(k, str) and os.path.abspath(os.path.realpath(k)) in deleted_realpaths:
                    loaded_cn.pop(k, None)
                    evicted = True

    iw = sys.modules.get('modules.inpaint_worker')
    if iw is not None:
        if 'fooocus_inpaint_head.pth' in deleted_basenames:
            iw.inpaint_head_model = None
            evicted = True
        if any(name.endswith('.fooocus.patch') for name in deleted_basenames):
            iw.current_task = None
            evicted = True

    ipa = sys.modules.get('extras.ip_adapter')
    if ipa is not None:
        adapters = getattr(ipa, 'ip_adapters', None)
        if isinstance(adapters, dict):
            for k in list(adapters.keys()):
                if isinstance(k, str) and os.path.abspath(os.path.realpath(k)) in deleted_realpaths:
                    adapters.pop(k, None)
                    evicted = True
        if 'clip_vision_vit_h.safetensors' in deleted_basenames:
            ipa.clip_vision = None
            evicted = True
        if 'fooocus_ip_negative.safetensors' in deleted_basenames:
            ipa.ip_negative = None
            evicted = True

    up = sys.modules.get('modules.upscaler')
    if up is not None and 'fooocus_upscaler_s409985e5.bin' in deleted_basenames:
        up.model = None
        evicted = True

    interrogate_mod = sys.modules.get('extras.interrogate')
    if interrogate_mod is not None and 'model_base_caption_capfilt_large.pth' in deleted_basenames:
        fn = getattr(interrogate_mod, 'default_interrogator', None)
        inst = getattr(fn, '__self__', None)
        if inst is not None and hasattr(inst, 'blip_model'):
            inst.blip_model = None
            evicted = True

    wd_mod = sys.modules.get('extras.wd14tagger')
    if wd_mod is not None and 'wd-v1-4-moat-tagger-v2.onnx' in deleted_basenames:
        wd_mod.global_model = None
        evicted = True

    dino_mod = sys.modules.get('extras.GroundingDINO.util.inference')
    if dino_mod is not None and 'groundingdino_swint_ogc.pth' in deleted_basenames:
        fn = getattr(dino_mod, 'default_groundingdino', None)
        inst = getattr(fn, '__self__', None)
        if inst is not None and hasattr(inst, 'model'):
            inst.model = None
            evicted = True

    fc_mod = sys.modules.get('extras.face_crop')
    if fc_mod is not None and any(
        b.startswith(('detection_', 'parsing_')) for b in deleted_basenames
    ):
        fc_mod.faceRestoreHelper = None
        evicted = True

    censor_mod = sys.modules.get('extras.censor')
    if censor_mod is not None and 'stable-diffusion-safety-checker.bin' in deleted_basenames:
        fn = getattr(censor_mod, 'default_censor', None)
        inst = getattr(fn, '__self__', None)
        if inst is not None:
            if hasattr(inst, 'safety_checker_model'):
                inst.safety_checker_model = None
            if hasattr(inst, 'clip_image_processor'):
                inst.clip_image_processor = None
            evicted = True

    if evicted:
        mm = sys.modules.get('ldm_patched.modules.model_management')
        if mm is not None:
            try:
                mm.unload_all_models()
                mm.soft_empty_cache()
            except Exception as exc:
                print(f'[ModelManager] Warning while unloading models from memory: {exc}')
        gc.collect()

    return evicted


def _resolve_validated_key(key: str, categories: dict[str, tuple[str, list[str]]]) -> tuple[str, str]:
    if not isinstance(key, str) or key.count('::') != 2:
        raise ValueError(f'Invalid model selection key: {key!r}')
    category, idx_str, rel_path = key.split('::', 2)
    if category not in categories:
        raise ValueError(f'Unknown model category: {category!r}')
    try:
        root_idx = int(idx_str)
    except ValueError as exc:
        raise ValueError(f'Invalid root index in key: {key!r}') from exc

    folders = categories[category][1]
    if root_idx < 0 or root_idx >= len(folders):
        raise ValueError(f'Out-of-range root index in key: {key!r}')

    if not rel_path or os.path.isabs(rel_path):
        raise ValueError(f'Invalid relative path in key: {key!r}')

    norm_rel = os.path.normpath(rel_path)
    if norm_rel in ('.', '..') or norm_rel.startswith('..' + os.sep):
        raise ValueError(f'Path traversal blocked in key: {key!r}')

    root_real = os.path.abspath(os.path.realpath(folders[root_idx]))
    if _is_protected_path(root_real):
        raise ValueError('Protected directory cannot be modified')

    candidate = os.path.join(root_real, norm_rel)
    if os.path.islink(candidate):
        raise ValueError(f'Refusing to delete symlink: {norm_rel}')

    target_real = os.path.abspath(os.path.realpath(candidate))
    if _is_protected_path(target_real):
        raise ValueError('Protected model path cannot be modified')
    if os.path.commonpath([root_real, target_real]) != root_real or target_real == root_real:
        raise ValueError(f'Path escapes allowed model directory: {norm_rel}')
    if not target_real.lower().endswith(MODEL_EXTENSIONS):
        raise ValueError(f'Disallowed file extension for deletion: {norm_rel}')

    return category, target_real


def delete_selected_models(
    selected_keys: list[str] | None,
    confirmed: bool,
    is_generating: bool = False,
) -> tuple[bool, str, int]:
    if is_generating:
        return (
            False,
            '⚠️ **Eliminazione bloccata:** attendi il termine della generazione in corso (oppure premi *Stop*).',
            0,
        )

    if not selected_keys:
        return False, 'ℹ️ Seleziona almeno un modello dalla lista.', 0

    if not confirmed:
        return (
            False,
            '⚠️ **Conferma richiesta:** spunta la casella di conferma prima di procedere con l\'eliminazione.',
            0,
        )

    with _DELETE_LOCK:
        with _try_exclusive_delete_lock() as can_proceed:
            if not can_proceed:
                return (
                    False,
                    '⚠️ **Eliminazione bloccata:** un\'operazione o generazione è attualmente in esecuzione sul server. Attendi il completamento.',
                    0,
                )

            categories = get_managed_categories()
            targets: list[tuple[str, str]] = []
            errors: list[str] = []

            for key in selected_keys:
                try:
                    cat, target_real = _resolve_validated_key(key, categories)
                    if os.path.isfile(target_real):
                        targets.append((cat, target_real))
                    else:
                        errors.append(f'`{_escape_md_inline(os.path.basename(target_real))}` (già rimosso)')
                except ValueError as exc:
                    print(f'[ModelManager] Blocked invalid delete request: {exc}')
                    errors.append('chiave non valida bloccata')

            if not targets:
                msg = 'ℹ️ Nessun file eliminabile trovato.'
                if errors:
                    msg += ' Dettagli: ' + ', '.join(errors)
                return False, msg, 0

            target_realpaths = {t[1] for t in targets}
            target_categories = {t[0] for t in targets}
            _evict_loaded_models(target_realpaths, target_categories)

            freed_bytes = 0
            deleted_names: list[str] = []
            cache_dirty = False
            hc_mod = sys.modules.get('modules.hash_cache')

            for _cat, target_real in targets:
                try:
                    fsize = os.path.getsize(target_real)
                    os.remove(target_real)
                    freed_bytes += fsize
                    deleted_names.append(_escape_md_inline(os.path.basename(target_real)))
                    print(f'[ModelManager] Deleted model file: {target_real} ({format_bytes(fsize)})')
                    if hc_mod is not None:
                        with hc_mod.hash_cache_lock:
                            for cached_path in list(hc_mod.hash_cache.keys()):
                                if os.path.abspath(os.path.realpath(cached_path)) == target_real or cached_path == target_real:
                                    hc_mod.hash_cache.pop(cached_path, None)
                                    cache_dirty = True
                except OSError as exc:
                    print(f'[ModelManager] Failed to delete {target_real}: {exc}')
                    safe_err = _escape_md_inline(exc.strerror or str(exc))
                    errors.append(f'`{_escape_md_inline(os.path.basename(target_real))}` ({safe_err})')

            if cache_dirty and hc_mod is not None:
                with hc_mod.hash_cache_lock:
                    hc_mod.save_cache_to_file()

            modules.config.update_files()

            if not deleted_names:
                return False, '❌ Impossibile eliminare i file selezionati: ' + ', '.join(errors), 0

            names_preview = ', '.join(f'`{n}`' for n in deleted_names[:6])
            if len(deleted_names) > 6:
                names_preview += f' e altri {len(deleted_names) - 6}'

            status = (
                f'✅ **Eliminati {len(deleted_names)} modelli** — liberati **{format_bytes(freed_bytes)}** '
                f'({names_preview}).'
            )
            if errors:
                status += ' Avvisi: ' + ', '.join(errors)
            return True, status, freed_bytes
