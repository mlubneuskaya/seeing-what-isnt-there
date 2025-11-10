r"""
Recontextualization utility (batch-oriented)

This script processes groups of input images described by a JSON manifest. Each
manifest entry must provide an `id`, a `background` path, and a list of `objects`.
Use `src.scripts.create_random_sets` to generate a manifest that matches the expected
schema.

For each set/group the script does the following:
    1) Asks Gemini to craft a concise, high-quality recontextualization prompt from the
         group's reference images.
    2) Saves the prompt text to disk for reproducibility.
    3) Uses the prompt (and the same reference images for composition/style) to
         generate one or more images via Gemini.

Usage notes:
    - The `--sets-json` argument is required and must point to a valid JSON manifest.
    - Outputs for a group `ID` are written into `<outdir>/ID/` (default: `data_generation/outputs`).
    - The script preserves a copy of the background as `<ID>cropped.png` (center-cropped
        to the nearest supported aspect ratio when necessary).

Requirements:
    - google-genai (Unified Google GenAI SDK)
    - Pillow
    - python-dotenv (optional, for loading a local .env with GOOGLE_API_KEY)

Authentication:
    - Set the environment variable `GOOGLE_API_KEY` with your Gemini API key. You can
        create a `.env` file containing `GOOGLE_API_KEY=your_key_here` for local testing.

Supported aspect ratios (targeted for generation):
    Landscape: 21:9, 16:9, 4:3, 3:2
    Square:    1:1
    Portrait:  9:16, 3:4, 2:3
    Flexible:  5:4, 4:5

Example (PowerShell):
    python -m src.scripts.generate_furniture --sets-json data/sets.json --outdir outputs --max-workers 4 --use-batch

"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

try:
    # Optional: load GOOGLE_API_KEY from a local .env if present
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass

# Google GenAI SDK (unified)
try:
    from google import genai
    from google.genai import types
except Exception as e:  # pragma: no cover - dependency missing at authoring time
    raise SystemExit(
        "Missing dependency. Install with: pip install google-genai Pillow python-dotenv"
    ) from e

FITS_THRESHOLD = 0.01  # Threshold for considering an image "close enough" to a supported aspect ratio.


SUPPORTED_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

# Supported aspect ratios for Gemini Flash Image generation.
# Keep strings exactly as the API expects and map to float for comparisons.
SUPPORTED_ASPECT_RATIOS = {
    # Landscape
    "21:9": 21 / 9,
    "16:9": 16 / 9,
    "4:3": 4 / 3,
    "3:2": 3 / 2,
    # Square
    "1:1": 1.0,
    # Portrait
    "9:16": 9 / 16,
    "3:4": 3 / 4,
    "2:3": 2 / 3,
    # Flexible
    "5:4": 5 / 4,
    "4:5": 4 / 5,
}


# Default system prompt template. Users can override via --system-prompt or --system-prompt-file.
DEFAULT_SYSTEM_PROMPT_TEMPLATE = (
    "You are a creative image prompt engineer. You are given reference images for group {group_id}: "
    "one BACKGROUND scene and up to {num_objs} OBJECT image(s). "
    "Write ONE concise, self-contained prompt for Gemini image generation that describes the final scene in natural language (no lists). "
    "Use the BACKGROUND as the scene and integrate the OBJECT(S) realistically, matching perspective, scale, shadows, lighting, and color harmony. "
    "Preserve critical identity details of each reference. Where appropriate, explicitly REPLACE a specific background element with an OBJECT (e.g., replace the existing chair with OBJECT1) while keeping the rest of the scene unchanged; otherwise, PLACE the OBJECT(S) with clear contact points. "
    "Challenge the model with explicit spatial relations and depth: specify left/right/center placement, foreground/midground/background, occlusion, and shadow direction consistent with the lighting. "
    "Include style guidance only when helpful (e.g., photorealistic, lens/shot, lighting) as part of the description. "
    "The same reference images will also be passed to the image generation model as guidance; rely on them for composition and style fidelity. "
    "Add semantic negatives: no added text, no watermarks, no borders or frames, and no unrelated objects."
    "{aspect_clause} Return only the prompt text as one short paragraph."
)


def _load_image(path: Path) -> Image.Image:
    img = Image.open(path)
    # Ensure image is in a standard mode (RGB) for safety
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img


def _ensure_outdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _image_part_from_pil(img: Image.Image, ext_hint: Optional[str] = None):
    """Return a genai 'image part' from a PIL image.

    The new SDK can accept PIL Image directly in 'contents'. If needed, we encode
    into bytes with a mime_type the API supports.
    """
    if ext_hint is None:
        ext_hint = ".png"
    mime = SUPPORTED_IMAGE_MIME.get(ext_hint.lower(), "image/png")

    buf = BytesIO()
    # Prefer PNG for lossless transfer
    img.save(buf, format="PNG" if mime == "image/png" else "JPEG")
    data = buf.getvalue()
    return types.Part.from_bytes(data=data, mime_type=mime)


def _downscale_for_generation(img: Image.Image, max_side: int = 1280) -> Image.Image:
    """Return a copy downscaled so the longest side is at most max_side.

    Keeps aspect ratio; does not upscale.
    """
    w, h = img.size
    long_side = max(w, h)
    if long_side <= max_side:
        return img
    scale = max_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.LANCZOS)


def _nearest_supported_aspect(width: int, height: int) -> tuple[str, float, float]:
    """Return (label, value, diff) for the nearest supported aspect ratio.

    diff is the absolute difference between the image aspect (w/h) and the target value.
    """
    aspect = width / height
    best_label = None
    best_val = None
    best_diff = float("inf")
    for label, val in SUPPORTED_ASPECT_RATIOS.items():
        d = abs(aspect - val)
        if d < best_diff:
            best_diff = d
            best_label = label
            best_val = val
    assert best_label is not None and best_val is not None
    return best_label, float(best_val), float(best_diff)


def _center_crop_to_aspect(img: Image.Image, target_aspect: float) -> Image.Image:
    """Center-crop the image to the given target aspect ratio without resizing.

    - If current aspect > target, crop width.
    - If current aspect < target, crop height.
    """
    w, h = img.size
    current = w / h
    if abs(current - target_aspect) < 1e-6:
        return img

    if current > target_aspect:
        # too wide -> crop width
        new_w = int(round(h * target_aspect))
        left = (w - new_w) // 2
        right = left + new_w
        box = (left, 0, right, h)
        return img.crop(box)
    else:
        # too tall -> crop height
        new_h = int(round(w / target_aspect))
        top = (h - new_h) // 2
        bottom = top + new_h
        box = (0, top, w, bottom)
        return img.crop(box)


IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


_FILENAME_RE = re.compile(
    r"^(?P<id>[A-Za-z0-9]+?)[-_]?(?P<role>bg|obj(?P<objnum>\d+))\b",
    re.IGNORECASE,
)


def _collect_batches(input_dir: Path, max_objects: Optional[int] = None) -> List[Tuple[str, Path, List[Path]]]:
    # Group images by ID based on filename patterns like 0001bg, 0001obj1, 0001obj2.
    # Returns a list of (group_id, background_path, object_paths[]) with at most two
    # object images per group.
    groups: Dict[str, Dict[str, object]] = {}
    for p in sorted(input_dir.iterdir()):
        if not _is_image_file(p):
            continue
        m = _FILENAME_RE.match(p.stem)
        if not m:
            continue
        gid = m.group("id")
        role = m.group("role").lower()
        grp = groups.setdefault(gid, {"bg": None, "objs": []})
        if role == "bg":
            if grp["bg"] is None:
                grp["bg"] = p
        else:
            objs: List[Path] = grp["objs"]  # type: ignore[assignment]
            objs.append(p)

            def obj_key(path: Path) -> Tuple[int, str]:
                mm = re.search(r"obj(\d+)", path.stem, re.IGNORECASE)
                return (int(mm.group(1)) if mm else 9999, path.name.lower())

            objs.sort(key=obj_key)
            grp["objs"] = objs

    batches: List[Tuple[str, Path, List[Path]]] = []
    for gid, d in sorted(groups.items(), key=lambda kv: kv[0]):
        bg = d.get("bg")
        objs_list: List[Path] = d.get("objs", [])  # type: ignore[assignment]
        if not isinstance(bg, Path):
            continue
        if isinstance(max_objects, int) and max_objects >= 0:
            objs_list = objs_list[: max(0, max_objects)]
        batches.append((gid, bg, objs_list))
    return batches


def _read_existing_prompt(outdir: Path, gid: str) -> Optional[str]:
    """Return existing prompt text for group id if present, else None."""
    p = outdir / gid / f"{gid}prompt.txt"
    try:
        if p.exists() and p.is_file():
            txt = p.read_text(encoding="utf-8").strip()
            return txt or None
    except Exception:
        return None
    return None


def _load_sets_manifest(manifest_path: Path, max_objects: Optional[int] = None) -> List[Tuple[str, Path, List[Path]]]:
    """Load sets from a JSON manifest and return (group_id, background_path, object_paths).

    Expected schema:
    {
      "version": 1,
      "sets": [
        {"id": "0001", "background": "path/to/bg.png", "objects": ["path/to/obj1.png", "path/to/obj2.png"]},
        ...
      ]
    }
    """
    try:
        raw = manifest_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as e:
        raise SystemExit(f"Failed to read sets manifest: {manifest_path}: {e}")

    sets = []
    items = data.get("sets", []) if isinstance(data, dict) else []
    for item in items:
        try:
            gid = str(item.get("id"))
            bg = Path(str(item.get("background"))).resolve()
            objs_raw = item.get("objects", [])
            obj_paths = [Path(str(p)).resolve() for p in objs_raw]
            if isinstance(max_objects, int) and max_objects >= 0:
                obj_paths = obj_paths[: max(0, max_objects)]
            if not gid or not bg.exists() or len(obj_paths) < 1:
                continue
            # Ensure only existing object paths are used
            obj_paths = [p for p in obj_paths if p.exists()]
            if not obj_paths:
                continue
            sets.append((gid, bg, obj_paths))
        except Exception:
            continue
    return sets


def _derive_group_id_from_path(p: Path) -> Optional[str]:
    # Deprecated: single-job mode removed. Keeping stub for backward compatibility if imported elsewhere.
    return None


def _upload_for_batch(client: genai.Client, paths: List[Path]) -> Dict[str, str]:
    """Upload local files via Files API for use in Batch contents.

    Returns a mapping of local basename -> uploaded file URI.
    """
    by_name: Dict[str, str] = {}
    for p in paths:
        f = client.files.upload(file=str(p))
        uri = getattr(f, "uri", None)
        # Some SDK variants may nest the uri differently; try a couple fallbacks.
        if not uri:
            file_attr = getattr(f, "file", None)
            uri = getattr(file_attr, "uri", None) if file_attr is not None else None
        if not uri or not isinstance(uri, str):
            raise RuntimeError(f"Uploaded file did not provide a usable URI for {p}")
        by_name[p.name] = uri
    return by_name


def _build_batch_src_for_group(
    group_id: str,
    bg_path: Path,
    obj_paths: List[Path],
    aspect_label: Optional[str],
    uploaded_files: Dict[str, str],
    max_objects: Optional[int] = None,
    system_template: Optional[str] = None,
) -> dict:
    """Build one inline batch request item for prompt generation.

    We construct JSON matching the REST shape: contents -> parts, using text parts
    and file_data parts that reference uploaded file URIs.
    """

    def uri_for(p: Path) -> str:
        uri = uploaded_files.get(p.name)
        if not uri:
            raise RuntimeError(f"No uploaded URI found for {p.name}")
        return uri

    parts: List[dict] = []

    aspect_clause = (
        f" The output aspect ratio is {aspect_label}; keep composition consistent with that framing."
        if aspect_label
        else ""
    )
    num_objs = len(obj_paths if max_objects is None else obj_paths[: max(0, max_objects)])

    # Render the system template with safe defaults
    system_tmpl = system_template or DEFAULT_SYSTEM_PROMPT_TEMPLATE
    class _D(dict):
        def __missing__(self, key):
            return ""

    system = system_tmpl.format_map(_D(group_id=group_id, num_objs=max(1, num_objs), aspect_clause=aspect_clause))
    parts.append({"text": system})

    # Label references and attach file_data parts
    parts.append({"text": "Reference 1: BACKGROUND image follows."})
    parts.append(
        {
            "file_data": {
                "file_uri": uri_for(bg_path),
                "mime_type": SUPPORTED_IMAGE_MIME.get(
                    bg_path.suffix.lower(), "image/png"
                ),
            }
        }
    )
    use_objs = obj_paths if max_objects is None else obj_paths[: max(0, max_objects)]
    for i, p in enumerate(use_objs, start=1):
        parts.append({"text": f"Reference {i+1}: OBJECT image follows."})
        parts.append(
            {
                "file_data": {
                    "file_uri": uri_for(p),
                    "mime_type": SUPPORTED_IMAGE_MIME.get(
                        p.suffix.lower(), "image/png"
                    ),
                }
            }
        )

    parts.append(
        {
            "text": "Craft the single best recontextualization prompt following the guidance above."
        }
    )

    return {
        "contents": [
            {
                "role": "user",
                "parts": parts,
            }
        ],
        "config": {"response_modalities": ["TEXT"]},
    }


def _run_batch_prompts(
    client: genai.Client,
    items: List[dict],
    gids: List[str],
) -> Dict[str, str]:
    """Submit a Batch job for prompt generation and return {group_id: prompt_text}.

    Falls back to empty dict on unexpected result structure; caller can handle.
    """
    # Create batch job with inlined requests; some SDK versions do not support inline destinations
    job = client.batches.create(model="gemini-2.5-flash", src=items)

    # Poll until completion
    try:
        import time

        completed = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_PAUSED",
        }
        while getattr(job, "state", "") not in completed:
            time.sleep(5)
            job = client.batches.get(name=job.name)
    except Exception:
        pass

    results: Dict[str, str] = {}

    # Prefer official dest.inlined_responses
    dest = getattr(job, "dest", None)
    if not dest and isinstance(job, dict):
        dest = job.get("dest")
    if dest is not None:
        inlined = getattr(dest, "inlined_responses", None) or (
            dest.get("inlined_responses") if isinstance(dest, dict) else None
        )
        if inlined:
            for idx, inline_resp in enumerate(inlined):
                key = gids[idx] if idx < len(gids) else str(idx)
                resp_obj = getattr(inline_resp, "response", None) or (
                    inline_resp.get("response")
                    if isinstance(inline_resp, dict)
                    else None
                )
                text = None
                if resp_obj is not None:
                    # Direct convenience text
                    text = getattr(resp_obj, "text", None) or (
                        resp_obj.get("text") if isinstance(resp_obj, dict) else None
                    )
                    if not text:
                        # Fallback to candidates->content->parts->text
                        cands = getattr(resp_obj, "candidates", None) or (
                            resp_obj.get("candidates")
                            if isinstance(resp_obj, dict)
                            else None
                        )
                        if cands:
                            for cand in cands:
                                cand_content = getattr(cand, "content", None) or (
                                    cand.get("content")
                                    if isinstance(cand, dict)
                                    else None
                                )
                                cand_parts = (
                                    getattr(cand_content, "parts", None)
                                    if cand_content is not None
                                    else None
                                )
                                if not cand_parts and isinstance(cand_content, dict):
                                    cand_parts = cand_content.get("parts")
                                if cand_parts:
                                    for part in cand_parts:
                                        ptxt = getattr(part, "text", None) or (
                                            part.get("text")
                                            if isinstance(part, dict)
                                            else None
                                        )
                                        if ptxt:
                                            text = ptxt
                                            break
                                if text:
                                    break
                if key and text:
                    results[str(key)] = str(text).strip()
            if results:
                return results

        # If results are written to a file destination, download and parse JSONL
        file_name = getattr(dest, "file_name", None) or (
            dest.get("file_name") if isinstance(dest, dict) else None
        )
        if file_name:
            try:
                content_bytes = client.files.download(file=file_name)
                text_data = (
                    content_bytes.decode("utf-8")
                    if isinstance(content_bytes, (bytes, bytearray))
                    else str(content_bytes)
                )
                idx = 0
                for line in text_data.splitlines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    key = gids[idx] if idx < len(gids) else str(idx)
                    idx += 1
                    # Entry might be a response or a status/error
                    resp_obj = obj.get("response") if isinstance(obj, dict) else None
                    if (
                        resp_obj is None
                        and isinstance(obj, dict)
                        and "candidates" in obj
                    ):
                        resp_obj = obj
                    text = None
                    if resp_obj is not None:
                        text = resp_obj.get("text")
                        if not text:
                            cands = resp_obj.get("candidates")
                            if cands:
                                for cand in cands:
                                    cand_content = (
                                        cand.get("content")
                                        if isinstance(cand, dict)
                                        else None
                                    )
                                    cand_parts = (
                                        cand_content.get("parts")
                                        if isinstance(cand_content, dict)
                                        else None
                                    )
                                    if cand_parts:
                                        for part in cand_parts:
                                            if (
                                                isinstance(part, dict)
                                                and "text" in part
                                            ):
                                                text = part["text"]
                                                break
                                    if text:
                                        break
                    if key and text:
                        results[str(key)] = str(text).strip()
                if results:
                    return results
            except Exception:
                pass
    # Try to extract responses; attempt common fields
    candidate_fields = [
        "inlined_results",
        "inlined_responses",
        "results",
        "responses",
        "response",
        "outputs",
        "task_results",
        "items",
    ]
    payload = job.__dict__ if hasattr(job, "__dict__") else job
    for field in candidate_fields:
        data = (
            getattr(job, field, None)
            if hasattr(job, field)
            else payload.get(field) if isinstance(payload, dict) else None
        )
        if not data:
            continue
        # data might be a list of result items with keys
        try:
            for idx, item in enumerate(data):
                # Map by index order to original gids
                key = gids[idx] if idx < len(gids) else str(idx)
                # The text might be nested similar to generate_content
                text = None
                # Direct text
                text = getattr(item, "text", None) or (
                    item.get("text") if isinstance(item, dict) else None
                )
                if not text:
                    # Look into parts
                    parts = getattr(item, "parts", None) or (
                        item.get("parts") if isinstance(item, dict) else None
                    )
                    if parts:
                        for part in parts:
                            if isinstance(part, dict) and "text" in part:
                                text = part["text"]
                                break
                if not text:
                    # Nested 'response' object like normal generate_content
                    resp_obj = getattr(item, "response", None) or (
                        item.get("response") if isinstance(item, dict) else None
                    )
                    if resp_obj:
                        cands = getattr(resp_obj, "candidates", None) or (
                            resp_obj.get("candidates")
                            if isinstance(resp_obj, dict)
                            else None
                        )
                        if cands:
                            for cand in cands:
                                cand_content = getattr(cand, "content", None) or (
                                    cand.get("content")
                                    if isinstance(cand, dict)
                                    else None
                                )
                                cand_parts = (
                                    getattr(cand_content, "parts", None)
                                    if cand_content is not None
                                    else None
                                )
                                if not cand_parts and isinstance(cand_content, dict):
                                    cand_parts = cand_content.get("parts")
                                if cand_parts:
                                    for part in cand_parts:
                                        ptxt = getattr(part, "text", None) or (
                                            part.get("text")
                                            if isinstance(part, dict)
                                            else None
                                        )
                                        if ptxt:
                                            text = ptxt
                                            break
                                if text:
                                    break
                if key and text:
                    results[str(key)] = str(text).strip()
        except Exception:
            continue
    if not results:
        try:
            keys = (
                list(payload.keys())
                if isinstance(payload, dict)
                else [k for k in dir(job) if not k.startswith("_")]
            )
            print(
                f"Batch prompt job returned no parseable prompts. Available job fields: {keys}"
            )
        except Exception:
            pass
    return results


def build_recontextualization_prompt(
    images: List[Image.Image],
    client: genai.Client,
    background_index: int,
    aspect_label: Optional[str] = None,
    system_template: Optional[str] = None,
) -> str:
    """Ask a text-capable Gemini model to propose a recontextualization prompt.

    Explicitly distinguishes BACKGROUND vs OBJECT images and optionally reminds
    about the target aspect ratio framing.
    """
    bg_1_based = background_index + 1
    aspect_clause = (
        f" The output aspect ratio is {aspect_label}; keep composition consistent with that framing."
        if aspect_label
        else ""
    )

    num_objs = max(0, len(images) - 1)
    system_tmpl = system_template or DEFAULT_SYSTEM_PROMPT_TEMPLATE
    class _D(dict):
        def __missing__(self, key):
            return ""

    system = system_tmpl.format_map(_D(group_id=str(bg_1_based), num_objs=max(1, num_objs), aspect_clause=aspect_clause))

    parts = [system]

    # Provide labeled references to help the model understand roles
    for idx, img in enumerate(images):
        label = "BACKGROUND" if idx == background_index else "OBJECT"
        parts.append(f"Reference {idx+1}: {label} image follows.")
        parts.append(_image_part_from_pil(img))

    parts.append(
        "Craft the single best recontextualization prompt following the guidance above."
    )

    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=parts,
        config=types.GenerateContentConfig(
            response_modalities=["Text"],
        ),
    )

    # Extract first text block
    for cand in getattr(resp, "candidates", []) or []:
        for part in getattr(cand.content, "parts", []) or []:
            if getattr(part, "text", None):
                return part.text.strip()
    # Fallback
    return "Create a coherent recontextualization of the provided images."


def generate_image_from_prompt(
    prompt: str,
    images: List[Image.Image],
    client: genai.Client,
    aspect_ratio: Optional[str] = None,
    images_only: bool = True,
) -> List[Image.Image]:
    """Use Gemini image generation to create an image from prompt (+ optional refs).

    The new image generator lives behind models like 'gemini-2.5-flash-image'.
    We can pass the prompt with optional reference images to steer composition/style.
    """
    parts = [prompt]
    for img in images:
        ds = _downscale_for_generation(img)
        parts.append(_image_part_from_pil(ds))

    cfg = {}
    if images_only:
        # Prefer IMAGE modality; some SDKs accept either case, but use upper for consistency
        cfg["response_modalities"] = ["IMAGE"]
    if aspect_ratio:
        cfg["image_config"] = types.ImageConfig(aspect_ratio=aspect_ratio)

    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=parts,
        config=types.GenerateContentConfig(**cfg) if cfg else None,
    )

    out_images: List[Image.Image] = []
    for cand in getattr(resp, "candidates", []) or []:
        for part in getattr(cand.content, "parts", []) or []:
            if getattr(part, "inline_data", None) is not None:
                data = part.inline_data.data
                try:
                    # Some SDKs may deliver bytes directly
                    img = Image.open(BytesIO(data))
                except Exception:
                    # If Base64-encoded string
                    if isinstance(data, str):
                        img = Image.open(BytesIO(base64.b64decode(data)))
                    else:
                        raise
                out_images.append(img)
    return out_images


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recontextualize images via Gemini")
    p.add_argument(
        "--sets-json",
        required=True,
        help=(
            "Path to sets JSON manifest (required). Use src.scripts.create_random_sets to generate this file."
        ),
    )
    p.add_argument(
        "--outdir",
        default="data_generation/outputs",
        help="Directory to write prompt and generated image(s)",
    )
    p.add_argument(
        "--system-prompt-file",
        help=(
            "Path to a text file containing a system prompt template. The template may contain placeholders: {group_id}, {num_objs}, {aspect_clause}."
        ),
    )
    p.add_argument(
        "--system-prompt",
        help=(
            "Inline system prompt template string (use quotes). Overrides the built-in default."
        ),
    )
    # --no-ref-images removed; references are always passed for better fidelity
    p.add_argument(
        "--use-batch",
        action="store_true",
        help=(
            "Use Gemini Batch API to generate prompts in batch for the provided sets manifest. "
                "This can reduce cost vs. many single requests. Prompts are then used for image generation."
        ),
    )
    # Note: Image batch generation is disabled; images are always generated locally (threaded)
    p.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel workers for image generation in batch mode (default: 1).",
    )
    p.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of identical retry attempts for image generation per group (default: 3).",
    )
    p.add_argument(
        "--max-objects",
        type=int,
        default=3,
        help=(
            "Maximum number of object reference images to use per set. Extra objects are ignored. (default: 3)"
        ),
    )
    p.add_argument(
        "--only-missing",
        action="store_true",
        help="Process only groups that don't yet have a generated image in the output.",
    )
    p.add_argument(
        "--filter-ids",
        type=str,
        default=None,
        help="Comma-separated list of group IDs to process (e.g., 0077,0088). If omitted, process all.",
    )
    return p.parse_args(argv)


def _run_one_case(
    image_paths: List[Path],
    outdir: Path,
    client: genai.Client,
    background_index_zero_based: int = 0,
    prompt_override: Optional[str] = None,
    group_id: Optional[str] = None,
    retries: int = 1,
) -> None:
    """Run a single generation job for the provided image paths.

    image_paths should contain the background at background_index_zero_based and
    zero or more additional object images. Consider capping with --max-objects for reliability.
    """
    imgs = [_load_image(p) for p in image_paths]

    _ensure_outdir(outdir)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_prefix = group_id if group_id else ts
    prompt_path = outdir / f"{base_prefix}prompt.txt"

    if not (0 <= background_index_zero_based < len(imgs)):
        raise SystemExit(
            f"background index must be between 0 and {len(imgs)-1} (got {background_index_zero_based})"
        )
    bg_idx = background_index_zero_based
    background_img = imgs[bg_idx]

    # Infer aspect ratio and crop if needed
    bg_w, bg_h = background_img.size
    aspect_label, aspect_value, aspect_diff = _nearest_supported_aspect(bg_w, bg_h)

    fits_threshold = 0.01
    rel_err = aspect_diff / (bg_w / bg_h)
    if rel_err > fits_threshold:
        cropped_bg = _center_crop_to_aspect(background_img, aspect_value)
        cropped_bg_path = outdir / f"{base_prefix}cropped.png"
        cropped_bg.save(cropped_bg_path)
        print(
            f"Background did not match a supported aspect. Cropped to {aspect_label} and saved -> {cropped_bg_path}"
        )
        background_img = cropped_bg
        imgs[bg_idx] = cropped_bg
    else:
        # Save a copy as '<id>cropped.png' even if no crop is needed for consistency
        copied_bg_path = outdir / f"{base_prefix}cropped.png"
        background_img.save(copied_bg_path)
        print(
            f"Background aspect close to {aspect_label}; no cropping applied. Saved copy -> {copied_bg_path}"
        )

    # Build or reuse prompt
    if prompt_override is None:
        prompt = build_recontextualization_prompt(
            imgs, client, background_index=bg_idx, aspect_label=aspect_label
        )
    else:
        prompt = prompt_override
    prompt_path.write_text(prompt, encoding="utf-8")
    print(f"Saved prompt -> {prompt_path}")

    # Generate with identical retries (same inputs each time)
    ref_imgs = imgs
    out_images: List[Image.Image] = []
    last_err: Optional[str] = None
    for attempt in range(max(1, int(retries))):
        try:
            out_images = generate_image_from_prompt(
                prompt=prompt,
                images=ref_imgs,
                client=client,
                aspect_ratio=aspect_label,
            )
            if out_images:
                break
            else:
                last_err = f"No images returned on attempt {attempt+1}/{retries}"
        except Exception as e:
            last_err = f"Exception on attempt {attempt+1}/{retries}: {e}"
            continue
        finally:
            # On failure (no images), sleep with exponential backoff before next attempt
            if not out_images and attempt < max(1, int(retries)) - 1:
                # Longer wait for transient 5xx/unavailable
                base_wait = 3 * (2 ** attempt)
                # If the last error indicates UNAVAILABLE/timeout, add extra delay
                extra = 5 if (last_err and ("UNAVAILABLE" in last_err or "Deadline" in last_err or "503" in last_err)) else 0
                time.sleep(min(60, base_wait + extra))

    if not out_images:
        # Write error log to help debugging
        err_path = outdir / f"{base_prefix}error.txt"
        msg = last_err or "No images returned after retries."
        try:
            err_path.write_text(msg, encoding="utf-8")
        except Exception:
            pass
        print(f"Generation failed for group {group_id or base_prefix}: {msg}")
        return

    for i, img in enumerate(out_images, start=1):
        out_path = outdir / f"{base_prefix}generated_{i:02d}.png"
        img.save(out_path)
        print(f"Saved image -> {out_path}")


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "GOOGLE_API_KEY not set. Create one at https://aistudio.google.com/apikey and set it in your environment or a .env file."
        )

    client = genai.Client(api_key=api_key)

    outdir = Path(args.outdir)

    # Resolve system prompt template (priority: file -> inline -> default)
    system_template: Optional[str] = None
    if getattr(args, "system_prompt_file", None):
        sf = Path(args.system_prompt_file)
        if sf.exists() and sf.is_file():
            try:
                system_template = sf.read_text(encoding="utf-8")
            except Exception:
                system_template = None
    if not system_template and getattr(args, "system_prompt", None):
        system_template = str(args.system_prompt)

    batches: List[Tuple[str, Path, List[Path]]]
    # --input-dir legacy mode removed. Require a sets JSON manifest.
    if not args.sets_json:
        raise SystemExit(
            "Provide --sets-json with a sets manifest (required). Create one with src.scripts.create_random_sets or produce a JSON file matching the expected schema."
        )
    manifest_path = Path(args.sets_json)
    if not manifest_path.exists() or not manifest_path.is_file():
        raise SystemExit(
            f"--sets-json not found or not a file: {manifest_path}. Create a manifest with src.scripts.create_random_sets or verify the path."
        )
    batches = _load_sets_manifest(manifest_path, max_objects=args.max_objects)
    if not batches:
        raise SystemExit(
            "No valid groups found. Check the sets JSON manifest schema and that referenced image paths exist. Use src.scripts.create_random_sets to generate a valid manifest."
        )
    # Optional filtering by IDs
    filter_ids = None
    if args.filter_ids:
        filter_ids = {s.strip() for s in str(args.filter_ids).split(",") if s.strip()}
        if filter_ids:
            batches = [t for t in batches if t[0] in filter_ids]
            if not batches:
                raise SystemExit("No batches matched --filter-ids.")
    print(f"Discovered {len(batches)} groups. Processing...")

    def _has_generated(gid: str) -> bool:
        gdir = outdir / gid
        if not gdir.exists():
            return False
        return any(gdir.glob(f"{gid}generated_*.png"))

    if args.use_batch:
        # Prepare batch prompt requests
        prompts_by_id: Dict[str, str] = {}
        # Reuse prompts already on disk to avoid generating again
        for gid, _, _ in batches:
            existing = _read_existing_prompt(outdir, gid)
            if existing:
                prompts_by_id[gid] = existing

        # Filter groups that still need a prompt
        to_prompt: List[Tuple[str, Path, List[Path]]] = [
            (gid, bg, objs) for (gid, bg, objs) in batches if gid not in prompts_by_id
        ]

        uploaded = {}
        items: List[dict] = []
        gids_for_items: List[str] = []
        if to_prompt:
            all_paths = []
            for _, bg, objs in to_prompt:
                all_paths.extend([bg] + objs)
            print("Uploading images for batch prompt job (only for groups missing prompts)...")
            uploaded = _upload_for_batch(client, all_paths)

        # Compute aspect label per group and build batch items
        if to_prompt:
            for gid, bg_path, obj_paths in to_prompt:
                try:
                    with Image.open(bg_path) as bg_img:
                        label, _, _ = _nearest_supported_aspect(*bg_img.size)
                except Exception:
                    label = None
                item = _build_batch_src_for_group(
                    group_id=gid,
                    bg_path=bg_path,
                    obj_paths=obj_paths,
                    aspect_label=label,
                    uploaded_files=uploaded,
                    max_objects=args.max_objects,
                    system_template=system_template,
                )
                items.append(item)
                gids_for_items.append(gid)

            print("Submitting batch prompt job for missing prompts...")
            batch_prompts = _run_batch_prompts(client, items, gids_for_items)
            if not batch_prompts:
                print(
                    "Batch prompt job returned no prompts; will generate per-group prompts as fallback."
                )
            else:
                prompts_by_id.update(batch_prompts)

        # Generate images with limited parallelism
        max_workers = max(1, int(args.max_workers or 1))
        print(f"Generating images with up to {max_workers} parallel workers...")
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = []
            for gid, bg_path, obj_paths in batches:
                if args.only_missing and _has_generated(gid):
                    continue
                group_outdir = outdir / gid
                paths = [bg_path] + obj_paths
                # Keep background + up to max_objects
                if isinstance(args.max_objects, int) and args.max_objects >= 0:
                    paths = paths[: 1 + max(0, args.max_objects)]
                prompt_override = prompts_by_id.get(gid)
                print(
                    f"\n[Group {gid}] background={bg_path.name}, objects={[p.name for p in obj_paths]}"
                )
                futures.append(
                    ex.submit(
                        _run_one_case,
                        paths,
                        group_outdir,
                        client,
                        0,
                        system_template,
                        prompt_override,
                        gid,
                        args.retries,
                    )
                )
            for _ in as_completed(futures):
                pass
    else:
        # Generate images with per-group prompts locally
        max_workers = max(1, int(args.max_workers or 1))
        print(f"Generating images with up to {max_workers} parallel workers...")
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = []
            for gid, bg_path, obj_paths in batches:
                if args.only_missing and _has_generated(gid):
                    continue
                group_outdir = outdir / gid
                paths = [bg_path] + obj_paths
                if isinstance(args.max_objects, int) and args.max_objects >= 0:
                    paths = paths[: 1 + max(0, args.max_objects)]
                print(
                    f"\n[Group {gid}] background={bg_path.name}, objects={[p.name for p in obj_paths]}"
                )
                futures.append(
                    ex.submit(
                        _run_one_case,
                        paths,
                        group_outdir,
                        client,
                        0,
                        system_template,
                        _read_existing_prompt(outdir, gid),
                        gid,
                        args.retries,
                    )
                )
            for _ in as_completed(futures):
                pass
    return


if __name__ == "__main__":
    main()
