from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz
from PIL import Image
from PyPDF2 import PdfReader, PdfWriter

from .project_paths import (
    CADP_DIR,
    CADP_DATA_DIR,
    CADP_DATA_JSON,
    IMG_DATA_DIR,
    PDF_DATA_DIR,
    PIXEL_BLANK_SINGLE_DIR,
    PIXEL_GT_SINGLE_DIR,
)


DEFAULT_DPI = 200
DEFAULT_MAX_WORKERS = min(8, (os.cpu_count() or 8))
DEFAULT_COMPILE_TIMEOUT = 120
MARKER = "1111111111"
LEGACY_PIXEL_BLANK_TEMP_DIR = CADP_DIR / "pixel_blank_temp"
LEGACY_PIXEL_GT_PREPARE_SUMMARY_PATH = CADP_DIR / "pixel_gt_prepare_summary.json"

warnings.filterwarnings(
    "ignore",
    message=r"Multiple definitions in dictionary at byte .* for key /Group",
)
logging.getLogger("PyPDF2").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare pixel-level GT page images and blank-page templates for CADP."
    )
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="Render DPI for PDF -> PNG")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Worker count for blank-page preparation",
    )
    parser.add_argument("--limit", type=int, default=0, help="Prepare only the first N pages (0=all)")
    parser.add_argument(
        "--compile-timeout",
        type=int,
        default=DEFAULT_COMPILE_TIMEOUT,
        help="Per-page pdflatex timeout in seconds",
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sanitize_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", str(name))


def normalize_rgb_image(src_path: Path, dst_path: Path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img.convert("RGB").save(dst_path)


def render_pdf_first_page_to_png(pdf_path: Path, png_path: Path, dpi: int):
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_path) as doc:
        if doc.page_count < 1:
            raise RuntimeError(f"PDF has no pages: {pdf_path}")
        page = doc.load_page(0)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(str(png_path))


def extract_pages_between_markers(src_pdf: Path, dst_pdf: Path, marker: str = MARKER):
    reader = PdfReader(str(src_pdf))
    writer = PdfWriter()

    marker_pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if marker in text:
            marker_pages.append(i)

    if len(marker_pages) < 2:
        raise ValueError(f"Less than 2 marker pages found in PDF. found={marker_pages}")

    start = marker_pages[0] + 1
    end = marker_pages[1]
    if start >= end:
        raise ValueError(f"No pages available for extraction. marker_pages={marker_pages}")

    for i in range(start, end):
        writer.add_page(reader.pages[i])

    with open(dst_pdf, "wb") as f:
        writer.write(f)


def inject_at_insert_node(base_tex: str, mid_tex: str, insert_node):
    if insert_node is None:
        raise ValueError("insert_node is None")

    if isinstance(insert_node, str):
        try:
            insert_node = int(insert_node)
        except ValueError as exc:
            raise TypeError(f"insert_node is not an int-like string: {insert_node!r}") from exc

    if not isinstance(insert_node, int):
        raise TypeError(f"insert_node must be an int, got {type(insert_node).__name__}")

    if insert_node < 0 or insert_node > len(base_tex):
        raise ValueError(f"insert_node out of range: {insert_node}, valid range is [0, {len(base_tex)}]")

    return base_tex[:insert_node] + mid_tex + base_tex[insert_node:]


def wrap_blank_snippet() -> str:
    return "1111\n\\clearpage\n1111111111\n\\clearpage\n\\null\n\\clearpage\n1111111111\n\\clearpage\n"


def run_cmd_capture(cmd, cwd: Path, timeout: int):
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        combined = "===== TIMEOUT =====\n"
        if out:
            combined += "\n===== STDOUT =====\n" + out
        if err:
            combined += "\n===== STDERR =====\n" + err
        return False, combined
    except FileNotFoundError as exc:
        return False, f"===== COMMAND NOT FOUND =====\n{exc}"
    except Exception as exc:
        return False, f"===== COMMAND FAILED BEFORE EXECUTION =====\n{repr(exc)}"

    out = proc.stdout or ""
    err = proc.stderr or ""
    combined = ""
    if out:
        combined += "===== STDOUT =====\n" + out
    if err:
        combined += ("\n" if combined else "") + "===== STDERR =====\n" + err
    return proc.returncode == 0, combined


def copy_base_folder(page_key: str, dst_dir: Path):
    src = CADP_DATA_DIR / page_key
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"base folder not found: {src}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    shutil.copytree(src, dst_dir)


def a4_size_for_dpi(dpi: int) -> tuple[int, int]:
    width = max(1, int(round(8.27 * dpi)))
    height = max(1, int(round(11.69 * dpi)))
    return width, height


def blank_canvas_size(gt_image_path: Path, pdf_path: Path | None, dpi: int) -> tuple[tuple[int, int], str]:
    if gt_image_path.exists():
        with Image.open(gt_image_path) as img:
            return img.size, "gt_image"

    if pdf_path is not None and pdf_path.exists():
        with fitz.open(pdf_path) as doc:
            if doc.page_count > 0:
                rect = doc.load_page(0).rect
                width = max(1, int(round(rect.width * dpi / 72.0)))
                height = max(1, int(round(rect.height * dpi / 72.0)))
                return (width, height), "compiled_pdf"

    return a4_size_for_dpi(dpi), "default_a4"


def create_fallback_blank_page(
    page_key: str,
    blank_pdf_path: Path,
    blank_png_path: Path,
    gt_image_path: Path,
    dpi: int,
    pdf_reference_path: Path | None = None,
):
    size, size_source = blank_canvas_size(gt_image_path, pdf_reference_path, dpi=dpi)
    image = Image.new("RGB", size, "white")
    blank_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    blank_png_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(blank_png_path)
    image.save(blank_pdf_path, "PDF", resolution=float(dpi))
    return {
        "page_key": page_key,
        "status": "fallback_blank",
        "blank_pdf_path": str(blank_pdf_path),
        "blank_png_path": str(blank_png_path),
        "fallback_size": [int(size[0]), int(size[1])],
        "fallback_size_source": size_source,
    }


def prepare_gt_page_image(page_key: str, gt_single_dir: Path, dpi: int):
    dst = gt_single_dir / f"{page_key}.png"
    src_png = IMG_DATA_DIR / f"{page_key}.png"
    src_pdf = PDF_DATA_DIR / f"{page_key}.pdf"

    try:
        if src_png.exists():
            normalize_rgb_image(src_png, dst)
            return {"page_key": page_key, "status": "copied_from_img", "gt_png_path": str(dst)}

        if src_pdf.exists():
            render_pdf_first_page_to_png(src_pdf, dst, dpi=dpi)
            return {"page_key": page_key, "status": "rendered_from_pdf", "gt_png_path": str(dst)}

        return {
            "page_key": page_key,
            "status": "missing_source",
            "error": f"missing both {src_png} and {src_pdf}",
        }
    except Exception as exc:
        return {
            "page_key": page_key,
            "status": "failed",
            "error": repr(exc),
        }


def compile_blank_page_for_key(
    page_key: str,
    item: dict,
    blank_pdf_path: Path,
    blank_png_path: Path,
    temp_root: Path,
    dpi: int,
    compile_timeout: int,
):
    work_dir = temp_root / sanitize_name(page_key)
    gt_image_path = PIXEL_GT_SINGLE_DIR / f"{page_key}.png"
    pdf_reference_path = None

    try:
        copy_base_folder(page_key, work_dir)
        base_tex_path = work_dir / "main_flat.tex"
        if not base_tex_path.exists():
            raise FileNotFoundError(f"missing main_flat.tex: {base_tex_path}")

        base_tex = base_tex_path.read_text(encoding="utf-8", errors="replace")
        merged = inject_at_insert_node(base_tex, wrap_blank_snippet(), item.get("insert_node"))
        base_tex_path.write_text(merged, encoding="utf-8", errors="replace")

        ok, log_text = run_cmd_capture(
            ["pdflatex", "-interaction=nonstopmode", "main_flat.tex"],
            cwd=work_dir,
            timeout=compile_timeout,
        )
        pdf_reference_path = work_dir / "main_flat.pdf"
        if not pdf_reference_path.exists():
            raise FileNotFoundError(
                f"compiled blank PDF not found for {page_key}. "
                + (log_text[-1000:] if log_text else "")
            )

        blank_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        extract_pages_between_markers(pdf_reference_path, blank_pdf_path, marker=MARKER)
        render_pdf_first_page_to_png(blank_pdf_path, blank_png_path, dpi=dpi)

        result = {
            "page_key": page_key,
            "status": "compiled",
            "blank_pdf_path": str(blank_pdf_path),
            "blank_png_path": str(blank_png_path),
            "compile_warning": None if ok else (log_text[-4000:] if log_text else "pdflatex returned nonzero"),
        }
        return result
    except Exception as exc:
        fallback = create_fallback_blank_page(
            page_key=page_key,
            blank_pdf_path=blank_pdf_path,
            blank_png_path=blank_png_path,
            gt_image_path=gt_image_path,
            dpi=dpi,
            pdf_reference_path=pdf_reference_path,
        )
        fallback["fallback_reason"] = repr(exc)
        return fallback
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def prepare_blank_pages(
    payload: dict,
    page_keys: list[str],
    blank_single_dir: Path,
    temp_root: Path,
    dpi: int,
    max_workers: int,
    compile_timeout: int,
):
    if blank_single_dir.exists():
        shutil.rmtree(blank_single_dir, ignore_errors=True)
    if temp_root.exists():
        shutil.rmtree(temp_root, ignore_errors=True)

    blank_single_dir.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)

    results = {}
    failures = []
    completed = 0
    total = len(page_keys)
    start_time = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
        future_map = {}
        for page_key in page_keys:
            item = payload.get(page_key) or {}
            blank_pdf_path = blank_single_dir / f"{page_key}.pdf"
            blank_png_path = blank_single_dir / f"{page_key}.png"
            future = executor.submit(
                compile_blank_page_for_key,
                page_key,
                item,
                blank_pdf_path,
                blank_png_path,
                temp_root,
                dpi,
                compile_timeout,
            )
            future_map[future] = page_key

        for future in as_completed(future_map):
            page_key = future_map[future]
            completed += 1
            try:
                result = future.result()
                results[page_key] = result
                elapsed = time.perf_counter() - start_time
                print(
                    f"[pixel-blank] [{completed}/{total}] {page_key} {result.get('status')} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failures.append({"page_key": page_key, "error": repr(exc)})
                elapsed = time.perf_counter() - start_time
                print(
                    f"[pixel-blank] [{completed}/{total}] {page_key} failed | {exc} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    shutil.rmtree(temp_root, ignore_errors=True)
    return results, failures


def remove_legacy_outputs():
    if LEGACY_PIXEL_BLANK_TEMP_DIR.exists():
        shutil.rmtree(LEGACY_PIXEL_BLANK_TEMP_DIR, ignore_errors=True)
    if LEGACY_PIXEL_GT_PREPARE_SUMMARY_PATH.exists():
        LEGACY_PIXEL_GT_PREPARE_SUMMARY_PATH.unlink(missing_ok=True)
    for path in CADP_DIR.glob("pixel_blank_*"):
        if path.is_dir() and path.name != PIXEL_BLANK_SINGLE_DIR.name:
            shutil.rmtree(path, ignore_errors=True)


def main() -> None:
    args = parse_args()
    payload = load_json(Path(CADP_DATA_JSON))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict in {CADP_DATA_JSON}, got {type(payload).__name__}")

    page_keys = sorted(payload.keys())
    if args.limit > 0:
        page_keys = page_keys[: args.limit]

    remove_legacy_outputs()

    if PIXEL_GT_SINGLE_DIR.exists():
        shutil.rmtree(PIXEL_GT_SINGLE_DIR, ignore_errors=True)
    PIXEL_GT_SINGLE_DIR.mkdir(parents=True, exist_ok=True)

    gt_results = {}
    for page_key in page_keys:
        result = prepare_gt_page_image(page_key, PIXEL_GT_SINGLE_DIR, dpi=args.dpi)
        gt_results[page_key] = result

    temp_dir = CADP_DIR / "pixel_blank_temp"
    try:
        blank_results, blank_failures = prepare_blank_pages(
            payload=payload,
            page_keys=page_keys,
            blank_single_dir=PIXEL_BLANK_SINGLE_DIR,
            temp_root=temp_dir,
            dpi=args.dpi,
            max_workers=args.workers,
            compile_timeout=args.compile_timeout,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    summary = {
        "requested_page_count": len(page_keys),
        "prepared_gt_page_count": sum(
            1 for item in gt_results.values() if item.get("status") in {"copied_from_img", "rendered_from_pdf"}
        ),
        "rendered_gt_from_pdf_count": sum(
            1 for item in gt_results.values() if item.get("status") == "rendered_from_pdf"
        ),
        "missing_gt_page_count": sum(1 for item in gt_results.values() if item.get("status") == "missing_source"),
        "failed_gt_page_count": sum(1 for item in gt_results.values() if item.get("status") == "failed"),
        "blank_compiled_count": sum(1 for item in blank_results.values() if item.get("status") == "compiled"),
        "blank_fallback_count": sum(1 for item in blank_results.values() if item.get("status") == "fallback_blank"),
        "blank_prepare_failed_count": len(blank_failures),
    }
    remove_legacy_outputs()
    print(
        f"[pixel-gt] prepared_gt={summary['prepared_gt_page_count']} "
        f"blank_compiled={summary['blank_compiled_count']} "
        f"blank_fallback={summary['blank_fallback_count']}",
        flush=True,
    )
    print(f"[pixel-gt] gt_single_dir={PIXEL_GT_SINGLE_DIR}", flush=True)
    print(f"[pixel-gt] blank_single_dir={PIXEL_BLANK_SINGLE_DIR}", flush=True)


if __name__ == "__main__":
    main()
