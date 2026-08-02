from __future__ import annotations

import json
from pathlib import Path

from ..evaluate.project_paths import OUTPUT_DIR


MODELS = []


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
        errors="replace",
    )


def list_models() -> list[str]:
    explicit_models = [str(model).strip() for model in MODELS if str(model).strip()]
    if explicit_models:
        return explicit_models

    if not OUTPUT_DIR.exists():
        return []

    models = []
    for path in sorted(OUTPUT_DIR.iterdir()):
        if not path.is_dir():
            continue
        if path.name.startswith("_"):
            continue
        models.append(path.name)
    return models


def try_load_json(path: Path):
    if not path.exists():
        return None
    try:
        payload = load_json(path)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def first_scalar(payload: dict, *keys):
    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def collect_llm_scores(model_dir: Path, pattern: str, summary_key: str) -> dict:
    scores = {}
    found = False
    for path in sorted(model_dir.glob(pattern)):
        if "_pairs_" in path.name:
            continue
        found = True
        payload = try_load_json(path)
        if payload is None:
            scores[path.name] = "no result"
            continue
        score = first_scalar(payload, "summary", summary_key)
        scores[path.name] = score if score is not None else "no result"
    if not found:
        return "no result"
    return scores


def build_payload(model: str, model_dir: Path) -> dict:
    table_alg_payload = try_load_json(model_dir / "score_table_alg.json") or {}
    cdm_payload = try_load_json(model_dir / "score_cdm.json") or {}
    mineru_payload = try_load_json(model_dir / "mineru_eval.json") or {}
    pixel_payload = try_load_json(model_dir / "pixel_metric.json") or {}

    return {
        "model": model,
        "auto": {
            "table_teds": (
                first_scalar(table_alg_payload, "summary", "table", "TEDS")
                if table_alg_payload
                else "no result"
            ),
            "algorithm_prs_avg": (
                first_scalar(table_alg_payload, "summary", "algorithm", "PRS_avg")
                if table_alg_payload
                else "no result"
            ),
            "cdm_f1_score_avg": (
                first_scalar(cdm_payload, "summary", "F1_score_avg")
                if cdm_payload
                else "no result"
            ),
            "mineru_pageiou_mean_pageiou": (
                first_scalar(
                mineru_payload,
                "summary",
                "pageiou",
                "mean_pageiou",
                )
                if mineru_payload
                else "no result"
            ),
            "mineru_reading_order_mean_norm_edit_distance": (
                first_scalar(
                mineru_payload,
                "summary",
                "reading_order",
                "mean_norm_edit_distance",
                )
                if mineru_payload
                else "no result"
            ),
            "pixel_average_pixel_similarity_all_pages": (
                first_scalar(
                pixel_payload,
                "summary",
                "average_pixel_similarity_all_pages",
                )
                if pixel_payload
                else "no result"
            ),
        },
        "llm": {
            "table": collect_llm_scores(
                model_dir,
                "LLM_gpt_table_*.json",
                "average_score_all_tables",
            ),
            "layout": collect_llm_scores(
                model_dir,
                "LLM_gpt_layout_*.json",
                "average_score_all_pages",
            ),
            "chart": collect_llm_scores(
                model_dir,
                "LLM_gpt_chart_*.json",
                "average_score_all_gt_charts",
            ),
            "algorithm": collect_llm_scores(
                model_dir,
                "LLM_gpt_alg_*.json",
                "average_score_all_algorithms",
            ),
        },
    }


def run_for_model(model: str) -> None:
    model = str(model or "").strip()
    if not model:
        print("[all_score] skip empty model")
        return

    model_dir = OUTPUT_DIR / model
    model_dir.mkdir(parents=True, exist_ok=True)

    payload = build_payload(model, model_dir)
    output_path = model_dir / "all_score.json"
    write_json(output_path, payload)
    print(f"[all_score] saved: {output_path}")


def main() -> None:
    models = list_models()
    if not models:
        raise ValueError("No model directories found. Please set MODELS or prepare output/<model>/ first.")

    print(f"[all_score] models={len(models)}")
    for model in models:
        try:
            run_for_model(model)
        except Exception as exc:
            print(f"[all_score] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
