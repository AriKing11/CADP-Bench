import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..evaluate.project_paths import OUTPUT_DIR, PDF_MINERU_DIR

DEFAULT_MODEL = "gemini-3.1-pro"
GT_ROOT = str(PDF_MINERU_DIR)
PAGE_W = 1000
PAGE_H = 1400
DOWNSAMPLE = 4
IGNORE_EMPTY_BBOX = True


def find_content_list_json(folder_path: str):
    if not os.path.isdir(folder_path):
        return None

    for name in os.listdir(folder_path):
        if "content_list" in name and name.endswith(".json"):
            return os.path.join(folder_path, name)

    return None


def load_pages_from_json(json_path: str):
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    pages = defaultdict(list)
    for item in data:
        item_type = item.get("type")
        if item_type == "discarded":
            continue
        if item_type == "text" and not (item.get("text", "") or "").strip():
            continue

        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        if IGNORE_EMPTY_BBOX:
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                continue

        page_idx = int(item.get("page_idx", 0))
        pages[page_idx].append(bbox)

    return dict(pages)


def rasterize_boxes(boxes, height: int, width: int):
    diff = np.zeros((height + 1, width + 1), dtype=np.int32)

    for x1, y1, x2, y2 in boxes:
        x1 = int(np.floor(x1))
        y1 = int(np.floor(y1))
        x2 = int(np.ceil(x2))
        y2 = int(np.ceil(y2))

        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        diff[y1, x1] += 1
        diff[y1, x2] -= 1
        diff[y2, x1] -= 1
        diff[y2, x2] += 1

    cover = diff.cumsum(axis=0).cumsum(axis=1)
    return cover[:height, :width]


def page_iou_from_boxes(gt_boxes, pred_boxes, height: int, width: int):
    gt_map = rasterize_boxes(gt_boxes, height, width)
    pred_map = rasterize_boxes(pred_boxes, height, width)

    inter = np.minimum(gt_map, pred_map).sum(dtype=np.int64)
    union = np.maximum(gt_map, pred_map).sum(dtype=np.int64)
    if union == 0:
        return 1.0

    return float(inter / union)


def compute_pageiou_single_gt_multi_pred(
    gt_pages: dict,
    pred_pages: dict,
    page_h: int,
    page_w: int,
    downsample: int = 4,
):
    gt_boxes = gt_pages.get(0, [])

    if pred_pages:
        pred_page_count = max(pred_pages.keys()) + 1
    else:
        pred_page_count = 1

    total_h = max(page_h, pred_page_count * page_h)
    hs = int(np.ceil(total_h / downsample))
    ws = int(np.ceil(page_w / downsample))

    gt_scaled = []
    for x1, y1, x2, y2 in gt_boxes:
        gt_scaled.append([
            x1 / downsample,
            y1 / downsample,
            x2 / downsample,
            y2 / downsample,
        ])

    pred_scaled = []
    for page_idx, boxes in pred_pages.items():
        y_offset = page_idx * page_h
        for x1, y1, x2, y2 in boxes:
            pred_scaled.append([
                x1 / downsample,
                (y1 + y_offset) / downsample,
                x2 / downsample,
                (y2 + y_offset) / downsample,
            ])

    return page_iou_from_boxes(gt_scaled, pred_scaled, hs, ws)


def evaluate_pageiou(
    gt_root: str = GT_ROOT,
    pred_root: str | None = None,
    page_h: int = PAGE_H,
    page_w: int = PAGE_W,
    downsample: int = DOWNSAMPLE,
    include_docs: set[str] | None = None,
):
    if pred_root is None:
        pred_root = str(OUTPUT_DIR / DEFAULT_MODEL / "mineru")
    results = []
    missing_pred_folder = 0
    missing_pred_json = 0
    skipped_no_gt_dir = 0
    skipped_no_gt_json = 0

    if include_docs is not None:
        task_names = sorted(include_docs)
    else:
        task_names = sorted(
            name for name in os.listdir(gt_root)
            if os.path.isdir(os.path.join(gt_root, name))
        )

    for task_name in task_names:
        gt_task_dir = os.path.join(gt_root, task_name)
        if not os.path.isdir(gt_task_dir):
            skipped_no_gt_dir += 1
            continue

        gt_json = find_content_list_json(gt_task_dir)
        if gt_json is None:
            skipped_no_gt_json += 1
            continue

        pred_task_dir = os.path.join(pred_root, task_name)
        pred_json = None
        pred_pages = {}
        if not os.path.isdir(pred_task_dir):
            missing_pred_folder += 1
        else:
            pred_json = find_content_list_json(pred_task_dir)
            if pred_json is None:
                missing_pred_json += 1
            else:
                pred_pages = load_pages_from_json(pred_json)

        gt_pages = load_pages_from_json(gt_json)
        score = compute_pageiou_single_gt_multi_pred(
            gt_pages=gt_pages,
            pred_pages=pred_pages,
            page_h=page_h,
            page_w=page_w,
            downsample=downsample,
        )

        results.append({
            "task_name": task_name,
            "pageiou": score,
            "pred_json": pred_json,
            "gt_json": gt_json,
            "missing_pred_folder": not os.path.isdir(pred_task_dir),
            "missing_pred_json": pred_json is None,
        })

    return {
        "results": results,
        "mean_pageiou": float(np.mean([item["pageiou"] for item in results])) if results else 0.0,
        "num_valid": len(results),
        "missing_pred_folder": missing_pred_folder,
        "missing_pred_json": missing_pred_json,
        "skipped_no_gt_dir": skipped_no_gt_dir,
        "skipped_no_gt_json": skipped_no_gt_json,
    }


def save_pageiou(summary, output_path: Path):
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def main():
    pred_root = str(OUTPUT_DIR / DEFAULT_MODEL / "mineru")
    output = OUTPUT_DIR / DEFAULT_MODEL / "pageiou.json"
    summary = evaluate_pageiou(pred_root=pred_root)
    save_pageiou(summary, output)

    print("=" * 80)
    print("PageIoU Finished")
    print("=" * 80)
    print(f"Valid tasks           : {summary['num_valid']}")
    print(f"Missing pred folder   : {summary['missing_pred_folder']}")
    print(f"Missing pred json     : {summary['missing_pred_json']}")
    print(f"Skipped (no gt dir)   : {summary['skipped_no_gt_dir']}")
    print(f"Skipped (no gt json)  : {summary['skipped_no_gt_json']}")
    print(f"Mean PageIoU          : {summary['mean_pageiou']:.6f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
