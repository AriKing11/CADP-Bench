import json
from pathlib import Path

from ..evaluate.project_paths import CADP_DATA_JSON, OUTPUT_DIR, PDF_MINERU_DIR
from .pageiou import evaluate_pageiou
from .reading_order import evaluate_reading_order


def merge_results(pageiou_summary, reading_order_summary):
    papers = {}

    for item in pageiou_summary["results"]:
        name = item["task_name"]
        papers[name] = {
            "pageiou": item["pageiou"],
            "reading_order_norm_edit_distance": None,
            "reading_order_edit_distance": None,
            "missing_pred_folder": bool(item.get("missing_pred_folder", False)),
            "missing_pred_json": bool(item.get("missing_pred_json", False)),
        }

    for item in reading_order_summary["results"]:
        name = item["doc"]
        paper = papers.setdefault(
            name,
            {
                "pageiou": None,
                "reading_order_norm_edit_distance": None,
                "reading_order_edit_distance": None,
                "missing_pred_folder": False,
                "missing_pred_json": False,
            },
        )
        paper["reading_order_norm_edit_distance"] = item["norm_edit_distance"]
        paper["reading_order_edit_distance"] = item["edit_distance"]
        paper["missing_pred_folder"] = bool(item.get("missing_pred_folder", False))
        paper["missing_pred_json"] = bool(item.get("missing_pred_json", False))

    return dict(sorted(papers.items()))


# Set the models you want to evaluate.
MODELS = []

DATA_PATH = Path(CADP_DATA_JSON)


def load_data_keys(data_path: Path) -> list[str]:
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Data file should be dict, got {type(payload)}")
    return list(payload.keys())


def run_for_model(model: str, data_keys: list[str], data_path: Path):
    model = str(model or "").strip()
    if not model:
        print("[run_mineru_eval_x] skip empty model")
        return

    model_dir = OUTPUT_DIR / model
    pred_root = model_dir / "mineru"
    gt_root = str(PDF_MINERU_DIR)

    model_dir.mkdir(parents=True, exist_ok=True)

    combined_output = model_dir / "mineru_eval.json"

    include_docs = set(data_keys)
    pageiou_summary = evaluate_pageiou(
        gt_root=gt_root,
        pred_root=str(pred_root),
        include_docs=include_docs,
    )
    reading_order_summary = evaluate_reading_order(
        gt_root=gt_root,
        pred_root=str(pred_root),
        include_docs=include_docs,
    )
    papers = merge_results(pageiou_summary, reading_order_summary)

    combined = {
        "model": model,
        "data_path": str(data_path),
        "summary": {
            "pageiou": {
                "num_valid": pageiou_summary["num_valid"],
                "mean_pageiou": pageiou_summary["mean_pageiou"],
                "missing_pred_folder": pageiou_summary["missing_pred_folder"],
                "missing_pred_json": pageiou_summary["missing_pred_json"],
                "skipped_no_gt_dir": pageiou_summary["skipped_no_gt_dir"],
                "skipped_no_gt_json": pageiou_summary["skipped_no_gt_json"],
            },
            "reading_order": {
                "num_valid": reading_order_summary["num_valid"],
                "mean_norm_edit_distance": reading_order_summary["mean_norm_edit_distance"],
                "mean_matched_norm_edit_distance": reading_order_summary["mean_matched_norm_edit_distance"],
                "mean_match_ratio": reading_order_summary["mean_match_ratio"],
                "mean_kendall_norm_distance": reading_order_summary["mean_kendall_norm_distance"],
                "missing_pred_folder": reading_order_summary["missing_pred_folder"],
                "missing_pred_json": reading_order_summary["missing_pred_json"],
                "skipped_missing_gt_folder": reading_order_summary["skipped_missing_gt_folder"],
                "skipped_missing_gt_json": reading_order_summary["skipped_missing_gt_json"],
            },
        },
        "dataset_counts": {
            "requested_docs": len(data_keys),
            "pageiou_valid_docs": pageiou_summary["num_valid"],
            "reading_order_valid_docs": reading_order_summary["num_valid"],
        },
        "papers": papers,
    }

    with combined_output.open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, ensure_ascii=False, indent=2)

    print(
        f"[run_mineru_eval_x:{model}] data_path={data_path} "
        f"| pageiou mean={pageiou_summary['mean_pageiou']:.6f} "
        f"| reading_order mean norm edit distance={reading_order_summary['mean_norm_edit_distance']:.6f}"
    )
    print(f"[run_mineru_eval_x:{model}] saved combined summary: {combined_output}")


def main():
    data_keys = load_data_keys(DATA_PATH)

    print(
        f"[run_mineru_eval_x] data_path={DATA_PATH}, keys={len(data_keys)}"
    )

    for model in MODELS:
        try:
            run_for_model(model, data_keys, DATA_PATH)
        except Exception as exc:
            print(f"[run_mineru_eval_x] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
