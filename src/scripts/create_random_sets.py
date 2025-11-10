"""
Create random background-object sets (PNG conversion + JSON manifest).

What it does:
- Converts ALL images in the provided backgrounds and objects folders into PNGs
    and writes them into the output folder under:
        <outdir>/backgrounds/*.png
        <outdir>/objects/*.png
- For each background PNG, randomly selects two distinct object PNGs and creates
    two sets by default.
- Writes a JSON manifest with all the sets to: <outdir>/sets.json

JSON schema (v1):
{
    "version": 1,
        "sets_per_bg": 2,
        "objects_per_set": 2,
    "backgrounds_dir": "data/backgrounds",
    "objects_dir": "data/objects",
    "sets": [
        {
            "id": "0001",
            "background": "data/backgrounds/room1.png",
            "objects": ["data/objects/chair.png", "data/objects/table.png"]
        },
        ...
    ]
}

Usage (PowerShell):
    # Overwrite manifest (current behavior)
    python -m src.scripts.create_random_sets --backgrounds backgrounds --objects objects --outdir data --sets-per-bg 2 --objects-per-set 2

    # Append to existing data/sets.json (continue IDs, keep old sets)
    python -m src.scripts.create_random_sets --backgrounds backgrounds --objects objects --outdir data --sets-per-bg 2 --objects-per-set 2 --append

Notes:
- Supports common image types via Pillow. AVIF is supported if the optional
    pillow-avif-plugin is installed; otherwise AVIF files are skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Callable

from PIL import Image, ImageOps

# Try to enable AVIF support if available (attempt multiple known plugin names)
AVIF_SUPPORTED = False
_avif_import_err: Optional[Exception] = None
for _mod in ("pillow_avif", "pillow_avif_plugin"):
    try:  # pragma: no cover - optional dependency
        __import__(_mod)  # type: ignore
        AVIF_SUPPORTED = True
        break
    except Exception as _e:  # pragma: no cover - optional dependency missing
        _avif_import_err = _e

SUPPORTED_READ_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
if AVIF_SUPPORTED:
    SUPPORTED_READ_EXTS.add(".avif")

OUTPUT_EXT = ".png"
PREFIX_RE = re.compile(r"^(\d{4})$", re.IGNORECASE)


def _is_supported_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in SUPPORTED_READ_EXTS


def _load_image(path: Path) -> Image.Image:
    img = Image.open(path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img


def _ensure_outdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _next_index_from_sets_json(manifest_path: Path) -> int:
    """Return next 1-based index based on existing sets.json IDs, if present."""
    if not manifest_path.exists():
        return 1
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        ids = [s.get("id", "0") for s in data.get("sets", [])]
        max_idx = 0
        for sid in ids:
            try:
                max_idx = max(max_idx, int(str(sid)))
            except Exception:
                continue
        return max_idx + 1
    except Exception:
        return 1


def _safe_name(stem: str) -> str:
    # Keep alnum, dash, underscore
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return cleaned or "image"


def _convert_dir_to_png(src_dir: Path, dst_dir: Path) -> list[Path]:
    """Convert all supported images from src_dir into PNGs in dst_dir.

    Returns list of destination PNG paths.
    """
    _ensure_outdir(dst_dir)
    written: list[Path] = []
    used_names: set[str] = set()
    # Track existing PNG basenames to skip re-conversion
    existing_png_stems = [
        p.stem
        for p in dst_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".png"
    ]
    existing_png_stems_lower = [s.lower() for s in existing_png_stems]
    total = 0
    skipped = 0
    for p in sorted(src_dir.iterdir(), key=lambda x: x.name.lower()):
        if not _is_supported_image(p):
            continue
        total += 1
        base = _safe_name(p.stem)
        # If we've already got any PNG that matches this base (exact or base_N), skip
        base_l = base.lower()
        if any((s == base_l) or s.startswith(base_l + "_") for s in existing_png_stems_lower):
            skipped += 1
            continue
        try:
            img = _load_image(p)
        except Exception:
            skipped += 1
            continue
        name = base
        i = 1
        while name.lower() in used_names or (dst := dst_dir / f"{name}.png").exists():
            i += 1
            name = f"{base}_{i}"
        used_names.add(name.lower())
        dst = dst_dir / f"{name}.png"
        try:
            img.save(dst, format="PNG")
            written.append(dst)
            existing_png_stems_lower.append(name.lower())
        except Exception:
            # Skip files that cannot be saved
            skipped += 1
            continue
    # Helpful message if AVIFs were present but plugin isn't enabled
    if not AVIF_SUPPORTED and any(p.suffix.lower() == ".avif" for p in src_dir.iterdir() if p.is_file()):
        print(
            f"Warning: AVIF plugin not available; AVIF files in {src_dir} will be skipped. "
            "Install 'pillow-avif-plugin' (import pillow_avif) and re-run."
        )
    print(f"Converted {len(written)}/{total} images from {src_dir} -> {dst_dir}")
    # Return ALL available PNGs in destination (newly written + pre-existing),
    # so downstream pairing works even when nothing needed conversion.
    all_pngs = sorted(
        [p for p in dst_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
        key=lambda x: x.name.lower(),
    )
    return all_pngs


def _collect_images(dir_path: Path) -> List[Path]:
    return sorted([p for p in dir_path.iterdir() if _is_supported_image(p)], key=lambda x: x.name.lower())


def _parse_objects_per_set_spec(spec: str) -> tuple[Callable[[], int], dict]:
    """Parse objects-per-set specification.

    Accepts one of:
      - Single integer, e.g. "2" (fixed)
      - Range "A-B" (inclusive), e.g. "1-3" (variable)
      - Comma list of ints, e.g. "1,2,3" (variable uniform)

    Returns (chooser_fn, meta), where chooser_fn() -> int selects k per set,
    and meta includes {mode: "fixed"|"variable", fixed: int|None, options: List[int]}.
    """
    spec = str(spec).strip()
    meta = {"mode": "fixed", "fixed": None, "options": []}
    # Single int
    if re.fullmatch(r"\d+", spec):
        k = max(1, int(spec))
        meta.update({"mode": "fixed", "fixed": k, "options": [k]})

        def choose() -> int:
            return k

        return choose, meta
    # Range A-B
    m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", spec)
    if m:
        a = int(m.group(1))
        b = int(m.group(2))
        lo, hi = (a, b) if a <= b else (b, a)
        lo = max(1, lo)
        meta.update({"mode": "variable", "fixed": None, "options": list(range(lo, hi + 1))})

        def choose() -> int:
            return random.randint(lo, hi)

        return choose, meta
    # Comma list
    if "," in spec:
        vals = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if not part.isdigit():
                continue
            vals.append(max(1, int(part)))
        vals = sorted(set(vals))
        if not vals:
            # Fallback to fixed 2 if parsing failed
            vals = [2]
        meta.update({"mode": "variable", "fixed": None, "options": vals})

        def choose() -> int:
            return random.choice(vals)

        return choose, meta

    # Fallback: treat anything else as fixed int 2
    meta.update({"mode": "fixed", "fixed": 2, "options": [2]})

    def choose() -> int:
        return 2

    return choose, meta


def create_sets(
    backgrounds_dir: Path,
    objects_dir: Path,
    outdir: Path,
    sets_per_bg: int = 2,
    objects_per_set: str | int = 2,
    append: bool = False,
    seed: Optional[int] = None,
) -> int:
    """Create random sets: convert to PNGs and save a JSON manifest.

    Returns the number of sets created.
    """
    if seed is not None:
        random.seed(seed)

    # Prepare folders inside outdir
    png_bgs_dir = outdir / "backgrounds"
    png_objs_dir = outdir / "objects"
    _ensure_outdir(outdir)

    # Convert sources to PNGs
    converted_bgs = _convert_dir_to_png(backgrounds_dir, png_bgs_dir)
    converted_objs = _convert_dir_to_png(objects_dir, png_objs_dir)

    if not converted_bgs:
        raise SystemExit(f"No convertible backgrounds found in: {backgrounds_dir}")
    # Parse objects-per-set spec
    if isinstance(objects_per_set, int):
        spec_str = str(objects_per_set)
    else:
        spec_str = str(objects_per_set)
    choose_k, meta = _parse_objects_per_set_spec(spec_str)
    min_k = min(meta["options"]) if meta.get("options") else 1
    if len(converted_objs) < min_k:
        raise SystemExit(
            f"Need at least {min_k} convertible object images in: {objects_dir}"
        )

    # Build sets
    sets = []
    manifest_path = outdir / "sets.json"
    next_idx = _next_index_from_sets_json(manifest_path)

    # Stable ordering for determinism
    converted_bgs_sorted = sorted(converted_bgs, key=lambda p: p.name.lower())
    converted_objs_sorted = sorted(converted_objs, key=lambda p: p.name.lower())

    for bg_path in converted_bgs_sorted:
        for _ in range(max(1, int(sets_per_bg))):
            k = choose_k()
            # Choose distinct objects
            if len(converted_objs_sorted) >= k:
                obj_paths = random.sample(converted_objs_sorted, k=k)
            else:
                continue

            sid = f"{next_idx:04d}"
            next_idx += 1
            sets.append(
                {
                    "id": sid,
                    "background": str(bg_path.as_posix()),
                    "objects": [str(p.as_posix()) for p in obj_paths],
                }
            )

    # Write manifest (append or overwrite)
    if append and manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        prev_sets = existing.get("sets", []) if isinstance(existing, dict) else []
        merged_sets = prev_sets + sets
        manifest = {
            "version": 1,
            "sets_per_bg": int(sets_per_bg),
            "objects_per_set": meta["fixed"] if meta["mode"] == "fixed" else None,
            "objects_per_set_spec": spec_str,
            "backgrounds_dir": str(png_bgs_dir.as_posix()),
            "objects_dir": str(png_objs_dir.as_posix()),
            "sets": merged_sets,
        }
    else:
        manifest = {
            "version": 1,
            "sets_per_bg": int(sets_per_bg),
            "objects_per_set": meta["fixed"] if meta["mode"] == "fixed" else None,
            "objects_per_set_spec": spec_str,
            "backgrounds_dir": str(png_bgs_dir.as_posix()),
            "objects_dir": str(png_objs_dir.as_posix()),
            "sets": sets,
        }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return len(sets)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert images to PNG and create a JSON manifest of random background/object sets")
    p.add_argument("--backgrounds", default="backgrounds", help="Directory with background images")
    p.add_argument("--objects", default="objects", help="Directory with object images")
    p.add_argument("--outdir", default="data", help="Output directory for generated files")
    p.add_argument("--sets-per-bg", type=int, default=2, help="Number of sets to create per background (default: 2)")
    p.add_argument(
        "--objects-per-set",
        default="2",
        help=(
            "Objects per set: integer (e.g., 2), range A-B (e.g., 1-3), or list (e.g., 1,2,3)."
        ),
    )
    p.add_argument("--append", action="store_true", help="Append new sets to existing data/sets.json (if present) instead of overwriting")
    p.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducibility")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    backgrounds_dir = Path(args.backgrounds)
    objects_dir = Path(args.objects)
    outdir = Path(args.outdir)

    if not backgrounds_dir.exists() or not backgrounds_dir.is_dir():
        raise SystemExit(f"Backgrounds directory not found: {backgrounds_dir}")
    if not objects_dir.exists() or not objects_dir.is_dir():
        raise SystemExit(f"Objects directory not found: {objects_dir}")

    total = create_sets(backgrounds_dir, objects_dir, outdir, args.sets_per_bg, args.objects_per_set, args.append, args.seed)
    print(f"Created {total} set(s) in {outdir}")


if __name__ == "__main__":
    main()
