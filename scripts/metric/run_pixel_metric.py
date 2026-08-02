import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pdf2image import convert_from_path
from PIL import Image

from ..evaluate.project_paths import (
    CADP_DATA_JSON,
    OUTPUT_DIR,
    PIXEL_BLANK_SINGLE_DIR,
    PIXEL_GT_SINGLE_DIR,
)


MODELS = []
NAME = None
LIMIT = None
MAX_WORKERS = 8
DPI = 200


DATA_PATH = Path(CADP_DATA_JSON)
GT_SINGLE_DIR = PIXEL_GT_SINGLE_DIR
BLANK_SINGLE_DIR = PIXEL_BLANK_SINGLE_DIR


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
        errors="replace",
    )


def select_names(all_names, name=None, limit=None):
    ordered = list(all_names)
    if name:
        return [name]
    if limit is not None:
        return ordered[:limit]
    return ordered


def output_dir_for_metric(model: str, output_root: Path | None = None) -> Path:
    base = output_root if output_root is not None else OUTPUT_DIR
    return Path(base) / str(model).strip()


def pred_pdf_root_for_model(model: str, output_root: Path | None = None) -> Path:
    model_dir = output_dir_for_metric(model, output_root=output_root)
    if str(model).strip().lower().startswith("qwen"):
        preferred = model_dir / "outputpdf"
        if preferred.exists():
            return preferred
        fallback_matches = sorted(model_dir.glob("outputpdf*"))
        if fallback_matches:
            return fallback_matches[0]
    return model_dir / "output_pdf"


def pdf_to_pil_pages(pdf_path: Path, dpi: int = DPI):
    return [img.convert("RGB") for img in convert_from_path(str(pdf_path), dpi=dpi)]


def load_rgb(path: Path):
    with Image.open(path) as img:
        return img.convert("RGB")


def blank_like(template: Image.Image, blank_template: Image.Image):
    if blank_template.size == template.size:
        return blank_template.copy()
    return blank_template.resize(template.size)

def pad_to_same_size(*images: Image.Image):
    width = max(img.width for img in images)
    height = max(img.height for img in images)

    def _pad(img: Image.Image):
        if img.size == (width, height):
            return img
        canvas = Image.new("RGB", (width, height), "white")
        canvas.paste(img, (0, 0))
        return canvas

    return tuple(_pad(img) for img in images)


def compare_pixels(gt_img: Image.Image, pred_img: Image.Image, bg_img: Image.Image):
    gt_img, pred_img, bg_img = pad_to_same_size(gt_img, pred_img, bg_img)
    gt_arr = np.asarray(gt_img, dtype=np.uint8)
    pred_arr = np.asarray(pred_img, dtype=np.uint8)
    bg_arr = np.asarray(bg_img, dtype=np.uint8)

    gt_is_bg = np.all(gt_arr == bg_arr, axis=2)
    pred_is_bg = np.all(pred_arr == bg_arr, axis=2)
    valid_mask = ~(gt_is_bg & pred_is_bg)
    valid_pixel_count = int(np.count_nonzero(valid_mask))
    ignored_background_pixel_count = int(valid_mask.size - valid_pixel_count)

    if valid_pixel_count == 0:
        exact_match_ratio = 1.0
        mean_abs_diff = 0.0
        pixel_similarity = 1.0
    else:
        exact_match_ratio = float(np.mean(np.all(gt_arr == pred_arr, axis=2)[valid_mask]))
        mean_abs_diff = float(
            np.mean(np.abs(gt_arr.astype(np.int16) - pred_arr.astype(np.int16))[valid_mask])
        )
        pixel_similarity = float(max(0.0, min(1.0, 1.0 - mean_abs_diff / 255.0)))

    return {
        "exact_match_ratio": exact_match_ratio,
        "mean_abs_diff": mean_abs_diff,
        "pixel_similarity": pixel_similarity,
        "valid_pixel_count": valid_pixel_count,
        "ignored_background_pixel_count": ignored_background_pixel_count,
        "aligned_width": int(gt_img.width),
        "aligned_height": int(gt_img.height),
    }


def build_gt_reference_pages(gt_page: Image.Image, blank_template: Image.Image, pred_page_count: int):
    if pred_page_count <= 0:
        return [gt_page.copy()]
    images = [gt_page.copy()]
    for _ in range(pred_page_count - 1):
        images.append(blank_like(gt_page, blank_template))
    return images


def evaluate_one(model: str, name: str):
    gt_path = GT_SINGLE_DIR / f"{name}.png"
    blank_path = BLANK_SINGLE_DIR / f"{name}.png"
    pred_path = pred_pdf_root_for_model(model, output_root=OUTPUT_DIR) / f"{name}.pdf"

    if not gt_path.exists():
        return {
            "name": name,
            "status": "missing_gt_image",
            "pred_page_count": None,
            "gt_page_count": None,
            "pixel_similarity": 0.0,
            "exact_match_ratio": 0.0,
        }

    if not blank_path.exists():
        return {
            "name": name,
            "status": "missing_blank_image",
            "pred_page_count": None,
            "gt_page_count": None,
            "pixel_similarity": 0.0,
            "exact_match_ratio": 0.0,
        }

    if not pred_path.exists():
        return {
            "name": name,
            "status": "missing_output_pdf",
            "pred_page_count": 0,
            "gt_page_count": 1,
            "pixel_similarity": 0.0,
            "exact_match_ratio": 0.0,
        }

    gt_page = load_rgb(gt_path)
    blank_template = load_rgb(blank_path)
    pred_pages = pdf_to_pil_pages(pred_path, dpi=DPI)
    if not pred_pages:
        return {
            "name": name,
            "status": "empty_pred_pdf",
            "pred_page_count": 0,
            "gt_page_count": 1,
            "pixel_similarity": 0.0,
            "exact_match_ratio": 0.0,
        }

    gt_reference_pages = build_gt_reference_pages(gt_page, blank_template, len(pred_pages))
    per_page_metrics = []
    for page_index, pred_page in enumerate(pred_pages):
        background_page = blank_like(gt_reference_pages[page_index], blank_template)
        metrics = compare_pixels(gt_reference_pages[page_index], pred_page, background_page)
        metrics["page_index"] = page_index + 1
        per_page_metrics.append(metrics)

    return {
        "name": name,
        "status": "scored",
        "pred_page_count": len(pred_pages),
        "gt_page_count": len(gt_reference_pages),
        "pixel_similarity": safe_mean(item.get("pixel_similarity") for item in per_page_metrics),
        "exact_match_ratio": safe_mean(item.get("exact_match_ratio") for item in per_page_metrics),
        "mean_abs_diff": safe_mean(item.get("mean_abs_diff") for item in per_page_metrics),
        "per_page_metrics": per_page_metrics,
    }


def evaluate_dataset(model: str, names: list[str], max_workers: int):
    result_map = {}
    errors = []
    total = len(names)
    completed = 0
    start_time = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(evaluate_one, model, name): name
            for name in names
        }
        for future in as_completed(future_map):
            name = future_map[future]
            completed += 1
            try:
                result = future.result()
                result_map[name] = result
                elapsed = time.perf_counter() - start_time
                print(
                    f"[pixel] [OK] {completed}/{total} | {name} | status={result.get('status')} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                errors.append({"name": name, "error": str(exc)})
                elapsed = time.perf_counter() - start_time
                print(f"[pixel] [ERR] {completed}/{total} | {name}: {exc} | elapsed={elapsed:.1f}s", flush=True)

    results = [result_map[name] for name in names if name in result_map]
    return results, errors


def build_summary(results: list[dict], names: list[str]):
    all_similarity = [item.get("pixel_similarity") for item in results]
    all_exact = [item.get("exact_match_ratio") for item in results]
    multi_page = [item for item in results if (item.get("pred_page_count") or 0) > 1]
    return {
        "requested_page_count": len(names),
        "result_page_count": len(results),
        "error_page_count": max(0, len(names) - len(results)),
        "missing_output_pdf_count": sum(1 for item in results if item.get("status") == "missing_output_pdf"),
        "missing_gt_image_count": sum(1 for item in results if item.get("status") == "missing_gt_image"),
        "missing_blank_image_count": sum(1 for item in results if item.get("status") == "missing_blank_image"),
        "multi_page_pred_count": len(multi_page),
        "average_pixel_similarity_all_pages": safe_mean(all_similarity),
        "average_exact_match_ratio_all_pages": safe_mean(all_exact),
    }


def safe_mean(values):
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def run_for_model(model: str, names: list[str]):
    model_dir = output_dir_for_metric(model, output_root=OUTPUT_DIR)
    pred_pdf_root = pred_pdf_root_for_model(model, output_root=OUTPUT_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pixel] start | model={model} | pages={len(names)} | workers={MAX_WORKERS}", flush=True)
    results, errors = evaluate_dataset(model, names, MAX_WORKERS)
    summary = build_summary(results, names)
    output_path = model_dir / "pixel_metric.json"
    payload = {
        "model": model,
        "dataset": {
            "data_path": str(DATA_PATH),
            "requested_page_count": len(names),
        },
        "paths": {
            "gt_single_dir": str(GT_SINGLE_DIR),
            "blank_single_dir": str(BLANK_SINGLE_DIR),
            "pred_output_pdf_root": str(pred_pdf_root),
        },
        "summary": summary,
        "results": results,
        "errors": errors,
    }
    write_json(output_path, payload)
    print(f"[pixel] saved: {output_path}", flush=True)


def main():
    if not GT_SINGLE_DIR.exists():
        raise FileNotFoundError(
            f"missing prepared GT single-page dir: {GT_SINGLE_DIR}"
        )
    if not BLANK_SINGLE_DIR.exists():
        raise FileNotFoundError(
            f"missing prepared blank-page dir: {BLANK_SINGLE_DIR}"
        )

    data_payload = load_json(DATA_PATH)
    if not isinstance(data_payload, dict):
        raise TypeError(f"Expected dict in {DATA_PATH}, got {type(data_payload).__name__}")

    selected_names = select_names(list(data_payload.keys()), NAME, LIMIT)
    names = [
        name
        for name in selected_names
        if (GT_SINGLE_DIR / f"{name}.png").exists() and (BLANK_SINGLE_DIR / f"{name}.png").exists()
    ]
    models = [str(model).strip() for model in MODELS if str(model).strip()]
    if not models:
        raise ValueError("No models configured. Please set MODELS at the top of run_pixel_metric.py")

    print(
        f"[pixel] data_path={DATA_PATH}, selected_pages={len(selected_names)}, "
        f"prepared_pages={len(names)}, gt_dir={GT_SINGLE_DIR.name}, blank_dir={BLANK_SINGLE_DIR.name}, "
        f"models={len(models)}",
        flush=True,
    )
    for model in models:
        try:
            run_for_model(model, names)
        except Exception as exc:
            print(f"[pixel] model failed: {model} | error={exc}", flush=True)


if __name__ == "__main__":
    main()
