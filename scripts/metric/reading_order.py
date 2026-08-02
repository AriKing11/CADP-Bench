import json
import os
import re
from pathlib import Path

import Levenshtein
from PyPDF2 import PdfMerger

from ..evaluate.project_paths import OUTPUT_DIR, PDF_MINERU_DIR

DEFAULT_MODEL = "gemini-3.1-pro"
GT_MINERU = str(PDF_MINERU_DIR)
KEEP = {"text", "table", "image", "equation"}
TYPE_THRESHOLDS = {
    "text": 0.35,
    "table": 0.30,
    "image": 0.30,
    "equation": 0.60,
}
HIGH_THRESHOLD = 0.5
HIGH_TOPK = 10
EXPORT_HIGH = False
EXPORT_DIR = ""
FULL_WIDTH_RATIO = 0.78
TOP_FULL_MARGIN = 8.0


def get_content_list_json(folder):
    files = [
        filename for filename in os.listdir(folder)
        if filename.lower().endswith(".json") and "content_list" in filename.lower()
    ]
    return os.path.join(folder, files[0]) if files else None


def normalize_text(text: str):
    text = (text or "").lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_no_space_text(text: str):
    return re.sub(r"\s+", "", normalize_text(text))


def normalize_equation_text(text: str):
    # Equation comparison uses raw content with whitespaces removed only.
    return re.sub(r"\s+", "", str(text or ""))


def get_equation_text(item: dict):
    candidates = [
        item.get("text", ""),
        item.get("latex", ""),
        item.get("equation", ""),
        item.get("equation_text", ""),
        item.get("formula", ""),
    ]
    merged = " ".join(str(value or "") for value in candidates)
    return normalize_equation_text(merged)


def extract_item_content(item_type: str, item: dict):
    if item_type == "text":
        return normalize_text(item.get("text", ""))
    if item_type == "table":
        caption = " ".join(item.get("table_caption", []) or [])
        return normalize_text(caption)
    if item_type == "image":
        caption = " ".join(item.get("image_caption", []) or [])
        return normalize_text(caption)
    if item_type == "equation":
        return get_equation_text(item)
    return ""


def should_skip_item(item: dict):
    item_type = item.get("type")
    if item_type == "discarded":
        return True
    if item_type not in KEEP:
        return True

    if item_type == "text":
        return not normalize_text(item.get("text", ""))

    if item_type == "table":
        caption = normalize_text(" ".join(item.get("table_caption", []) or []))
        return not caption

    if item_type == "image":
        caption = normalize_text(" ".join(item.get("image_caption", []) or []))
        return not caption

    if item_type == "equation":
        return not get_equation_text(item)

    return True


def parse_bbox(item: dict):
    bbox = item.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _item_top(elem: dict):
    bbox = elem.get("bbox")
    if not bbox:
        return float("inf")
    return float(bbox[1])


def _item_left(elem: dict):
    bbox = elem.get("bbox")
    if not bbox:
        return float("inf")
    return float(bbox[0])


def _item_bottom(elem: dict):
    bbox = elem.get("bbox")
    if not bbox:
        return float("inf")
    return float(bbox[3])


def _single_column_sort(page_items: list[dict]):
    return sorted(page_items, key=lambda elem: (_item_top(elem), _item_left(elem), elem["_orig_idx"]))


def _classify_page_columns(page_items: list[dict]):
    with_bbox = [elem for elem in page_items if elem.get("bbox") is not None]
    if len(with_bbox) < 4:
        return False, [], [], []

    min_x = min(elem["bbox"][0] for elem in with_bbox)
    max_x = max(elem["bbox"][2] for elem in with_bbox)
    page_w = max(max_x - min_x, 1.0)
    mid_x = (min_x + max_x) / 2.0

    left = []
    right = []
    full = []

    for elem in page_items:
        bbox = elem.get("bbox")
        if bbox is None:
            full.append(elem)
            continue

        x1, _, x2, _ = bbox
        width = x2 - x1
        center = (x1 + x2) / 2.0
        crosses_mid = (x1 < mid_x < x2)

        if crosses_mid or width >= page_w * FULL_WIDTH_RATIO:
            full.append(elem)
        elif center <= mid_x:
            left.append(elem)
        else:
            right.append(elem)

    is_two_column = len(left) >= 2 and len(right) >= 2
    return is_two_column, left, right, full


def _two_column_sort(page_items: list[dict]):
    is_two_column, left, right, full = _classify_page_columns(page_items)
    if not is_two_column:
        return _single_column_sort(page_items)

    left = sorted(left, key=lambda elem: (_item_top(elem), _item_left(elem), elem["_orig_idx"]))
    right = sorted(right, key=lambda elem: (_item_top(elem), _item_left(elem), elem["_orig_idx"]))
    full = sorted(full, key=lambda elem: (_item_top(elem), _item_left(elem), elem["_orig_idx"]))

    top_candidates = []
    if left:
        top_candidates.append(_item_top(left[0]))
    if right:
        top_candidates.append(_item_top(right[0]))
    top_cols = min(top_candidates) if top_candidates else float("inf")

    top_full = []
    remain_full = []
    for elem in full:
        if _item_bottom(elem) <= top_cols + TOP_FULL_MARGIN:
            top_full.append(elem)
        else:
            remain_full.append(elem)

    ordered = list(top_full)
    full_idx = 0

    # Left column first, then right column.
    # For cross-column blocks, use bottom-vs-top height relationship to decide
    # whether they should appear before the current column item.
    for elem in left:
        while (
            full_idx < len(remain_full)
            and _item_bottom(remain_full[full_idx]) <= _item_top(elem) + TOP_FULL_MARGIN
        ):
            ordered.append(remain_full[full_idx])
            full_idx += 1
        ordered.append(elem)

    for elem in right:
        while (
            full_idx < len(remain_full)
            and _item_bottom(remain_full[full_idx]) <= _item_top(elem) + TOP_FULL_MARGIN
        ):
            ordered.append(remain_full[full_idx])
            full_idx += 1
        ordered.append(elem)

    while full_idx < len(remain_full):
        ordered.append(remain_full[full_idx])
        full_idx += 1

    return ordered


def reorder_elements(elements: list[dict]):
    by_page = {}
    for elem in elements:
        by_page.setdefault(elem["page_idx"], []).append(elem)

    ordered = []
    for page_idx in sorted(by_page.keys()):
        page_items = by_page[page_idx]
        ordered.extend(_two_column_sort(page_items))
    return ordered


def load_elements(json_path):
    with open(json_path, "r", encoding="utf-8") as handle:
        items = json.load(handle)

    raw_elements = []
    raw_idx = 0
    for item in items:
        if should_skip_item(item):
            continue
        item_type = item.get("type")

        raw_elements.append({
            "type": item_type,
            "content": extract_item_content(item_type, item),
            "page_idx": int(item.get("page_idx", 0)),
            "bbox": parse_bbox(item),
            "_orig_idx": raw_idx,
        })
        raw_idx += 1

    ordered = reorder_elements(raw_elements)
    elements = []
    for idx, elem in enumerate(ordered):
        elements.append({
            "idx": idx,
            "type": elem["type"],
            "content": elem["content"],
            "page_idx": elem["page_idx"],
        })
    return elements


def string_similarity(a: str, b: str):
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) >= 10 and a in b:
        return len(a) / max(len(a), len(b))
    if len(b) >= 10 and b in a:
        return len(b) / max(len(a), len(b))
    return float(Levenshtein.ratio(a, b))


def pair_score(gt_item: dict, pred_item: dict):
    if gt_item["type"] != pred_item["type"]:
        return 0.0

    return string_similarity(gt_item["content"], pred_item["content"])


def build_matches(gt_elements, pred_elements):
    candidates = []
    for gt in gt_elements:
        threshold = TYPE_THRESHOLDS.get(gt["type"], 0.35)
        for pred in pred_elements:
            if pred["type"] != gt["type"]:
                continue
            score = pair_score(gt, pred)
            if score >= threshold:
                candidates.append((score, gt["idx"], pred["idx"], gt["type"]))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_gt = set()
    matched_pred = set()
    matches = []

    for score, gt_idx, pred_idx, item_type in candidates:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matches.append({
            "gt_idx": gt_idx,
            "pred_idx": pred_idx,
            "score": score,
            "type": item_type,
        })

    return matches


def sequence_edit_distance(seq_a, seq_b):
    n = len(seq_a)
    m = len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            bj = seq_b[j - 1]
            cost = 0 if ai == bj else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[n][m]


def compute_order_score(gt_elements, pred_elements, matches):
    gt_len = len(gt_elements)
    pred_len = len(pred_elements)
    k = len(matches)
    upper = max(gt_len, pred_len, 1)

    if gt_len == 0 and pred_len == 0:
        return {
            "matched_count": 0,
            "matched_edit_distance": 0,
            "matched_norm_edit_distance": 0.0,
            "edit_distance": 0,
            "norm_edit_distance": 0.0,
            "unmatched_gt": 0,
            "unmatched_pred": 0,
            "match_ratio": 1.0,
        }

    if k == 0:
        return {
            "matched_count": 0,
            "matched_edit_distance": 0,
            "matched_norm_edit_distance": 1.0,
            "edit_distance": upper,
            "norm_edit_distance": 1.0,
            "unmatched_gt": gt_len,
            "unmatched_pred": pred_len,
            "match_ratio": 0.0,
            "kendall_inversion_count": 0,
            "kendall_norm_distance": 1.0,
        }

    gt_seq = sorted(item["gt_idx"] for item in matches)
    pred_seq = [item["gt_idx"] for item in sorted(matches, key=lambda x: x["pred_idx"])]

    matched_edit = sequence_edit_distance(gt_seq, pred_seq)
    matched_norm = matched_edit / max(len(gt_seq), 1)
    unmatched_gt = gt_len - k
    unmatched_pred = pred_len - k
    full_edit = matched_edit + unmatched_gt + unmatched_pred
    norm = min(1.0, full_edit / upper)

    matched_by_pred = {item["pred_idx"]: item["gt_idx"] for item in matches}
    gt_tokens = [f"g_{i}" for i in range(gt_len)]
    pred_tokens = []
    for pred_idx in range(pred_len):
        gt_idx = matched_by_pred.get(pred_idx)
        if gt_idx is None:
            pred_tokens.append(f"p_{pred_idx}")
        else:
            pred_tokens.append(f"g_{gt_idx}")
    token_edit = sequence_edit_distance(gt_tokens, pred_tokens)

    inversion = 0
    total_pairs = 0
    for i in range(len(pred_seq)):
        for j in range(i + 1, len(pred_seq)):
            total_pairs += 1
            if pred_seq[i] > pred_seq[j]:
                inversion += 1
    kendall_norm = (inversion / total_pairs) if total_pairs > 0 else 0.0
    approx_norm = norm
    token_norm = min(1.0, token_edit / upper)

    return {
        "matched_count": k,
        "matched_edit_distance": matched_edit,
        "matched_norm_edit_distance": matched_norm,
        "edit_distance": full_edit,
        "norm_edit_distance": norm,
        "approx_edit_distance": full_edit,
        "approx_norm_edit_distance": approx_norm,
        "token_edit_distance": token_edit,
        "token_norm_edit_distance": token_norm,
        "unmatched_gt": unmatched_gt,
        "unmatched_pred": unmatched_pred,
        "match_ratio": k / upper,
        "kendall_inversion_count": inversion,
        "kendall_norm_distance": kendall_norm,
    }


def evaluate_reading_order(
    gt_root: str = GT_MINERU,
    pred_root: str | None = None,
    include_docs: set[str] | None = None,
):
    if pred_root is None:
        pred_root = str(OUTPUT_DIR / DEFAULT_MODEL / "mineru")

    results = []
    missing_pred_folder = 0
    missing_pred_json = 0
    skipped_missing_gt_folder = 0
    skipped_missing_gt_json = 0

    if include_docs is not None:
        docs = sorted(include_docs)
    else:
        docs = sorted(
            name for name in os.listdir(gt_root)
            if os.path.isdir(os.path.join(gt_root, name))
        )

    for doc in docs:
        gt_folder = os.path.join(gt_root, doc)
        if not os.path.exists(gt_folder):
            skipped_missing_gt_folder += 1
            continue

        gt_json = get_content_list_json(gt_folder)
        if not gt_json:
            skipped_missing_gt_json += 1
            continue

        pred_folder = os.path.join(pred_root, doc)
        pred_json = None
        pred_elements = []
        if not os.path.exists(pred_folder):
            missing_pred_folder += 1
        else:
            pred_json = get_content_list_json(pred_folder)
            if not pred_json:
                missing_pred_json += 1
            else:
                pred_elements = load_elements(pred_json)

        gt_elements = load_elements(gt_json)
        matches = build_matches(gt_elements, pred_elements)
        score = compute_order_score(gt_elements, pred_elements, matches)

        item = {
            "doc": doc,
            "gt_len": len(gt_elements),
            "pred_len": len(pred_elements),
            "pred_json": pred_json,
            "gt_json": gt_json,
            "missing_pred_folder": not os.path.exists(pred_folder),
            "missing_pred_json": pred_json is None,
        }
        item.update(score)
        results.append(item)

    return {
        "results": results,
        "num_valid": len(results),
        "mean_norm_edit_distance": (
            sum(item["norm_edit_distance"] for item in results) / len(results)
            if results else 0.0
        ),
        "mean_matched_norm_edit_distance": (
            sum(item["matched_norm_edit_distance"] for item in results) / len(results)
            if results else 0.0
        ),
        "mean_match_ratio": (
            sum(item["match_ratio"] for item in results) / len(results)
            if results else 0.0
        ),
        "mean_kendall_norm_distance": (
            sum(item["kendall_norm_distance"] for item in results) / len(results)
            if results else 0.0
        ),
        "missing_pred_folder": missing_pred_folder,
        "missing_pred_json": missing_pred_json,
        "skipped_missing_gt_folder": skipped_missing_gt_folder,
        "skipped_missing_gt_json": skipped_missing_gt_json,
    }


def save_reading_order(summary, output_path: Path):
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def find_origin_pdf(folder: Path):
    if not folder.exists() or not folder.is_dir():
        return None
    origin = sorted(folder.glob("*_origin.pdf"))
    if origin:
        return origin[0]
    any_pdf = sorted(folder.glob("*.pdf"))
    return any_pdf[0] if any_pdf else None


def merge_gt_pred_pdf(gt_pdf: Path, pred_pdf: Path, out_pdf: Path):
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    merger = PdfMerger()
    merger.append(str(gt_pdf))
    merger.append(str(pred_pdf))
    with out_pdf.open("wb") as handle:
        merger.write(handle)
    merger.close()


def export_high_cases(summary, gt_root: str, pred_root: str, export_dir: Path, threshold: float, topk: int):
    export_dir.mkdir(parents=True, exist_ok=True)
    high = [
        item for item in summary.get("results", [])
        if item.get("norm_edit_distance", 0.0) >= threshold
    ]
    high.sort(key=lambda x: x.get("norm_edit_distance", 0.0), reverse=True)
    if topk > 0:
        high = high[:topk]

    manifest = []
    for item in high:
        doc = item["doc"]
        gt_pdf = find_origin_pdf(Path(gt_root) / doc)
        pred_pdf = find_origin_pdf(Path(pred_root) / doc)

        record = {
            "doc": doc,
            "norm_edit_distance": item.get("norm_edit_distance"),
            "gt_pdf": str(gt_pdf) if gt_pdf else None,
            "pred_pdf": str(pred_pdf) if pred_pdf else None,
            "merged_pdf": None,
            "status": "ok",
        }

        if not gt_pdf or not pred_pdf:
            record["status"] = "missing_pdf"
        else:
            merged_pdf = export_dir / f"{doc}__gt_pred.pdf"
            try:
                merge_gt_pred_pdf(gt_pdf, pred_pdf, merged_pdf)
                record["merged_pdf"] = str(merged_pdf)
            except Exception as exc:
                record["status"] = f"merge_failed: {exc}"
        manifest.append(record)

    payload = {
        "threshold": threshold,
        "topk": topk,
        "count": len(manifest),
        "cases": manifest,
    }
    manifest_path = export_dir / "high_reading_order_cases.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, manifest_path


def main():
    pred_root = str(OUTPUT_DIR / DEFAULT_MODEL / "mineru")
    gt_root = GT_MINERU
    output = OUTPUT_DIR / DEFAULT_MODEL / "reading_order.json"
    summary = evaluate_reading_order(gt_root=gt_root, pred_root=pred_root)
    save_reading_order(summary, output)

    print(f"valid={summary['num_valid']}")
    print(f"mean_norm_edit_distance={summary['mean_norm_edit_distance']:.6f}")
    print(f"saved: {output}")

    if EXPORT_HIGH:
        export_dir = (
            Path(EXPORT_DIR)
            if EXPORT_DIR
            else (OUTPUT_DIR / DEFAULT_MODEL / "reading_order_high_cases")
        )
        payload, manifest_path = export_high_cases(
            summary=summary,
            gt_root=gt_root,
            pred_root=pred_root,
            export_dir=export_dir,
            threshold=HIGH_THRESHOLD,
            topk=HIGH_TOPK,
        )
        print(
            f"exported high reading-order cases: {payload['count']} "
            f"(threshold={HIGH_THRESHOLD}, topk={HIGH_TOPK})"
        )
        print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
