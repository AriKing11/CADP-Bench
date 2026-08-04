import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from ..evaluate.project_paths import OUTPUT_DIR
from .gpt_metric_common import (
    attach_computed_overall_score,
    compute_vrf_a,
    DEFAULT_DPI,
    extract_overall_score,
    file_to_base64,
    gt_image_path,
    load_exec_rate_records,
    load_data_keys,
    output_dir_for_metric,
    parse_json_content,
    pdf_to_base64_pages,
    pred_pdf_path,
    sanitize_filename_component,
    safe_mean,
    select_names,
)

SYSTEM_PROMPT = """You are a professional document typesetting and layout evaluation expert. Your task is to strictly evaluate the layout restoration consistency between a "Ground Truth raw page image" and one or more "Predicted rendered page images", focusing on the macro distribution, alignment logic, and spacing proportions of the page.

Input contains:
1. A Ground Truth raw page image.
2. One or more rendered output images (predicted results) corresponding to the same test sample.

[Evaluation Principles and Constraints]
- Only evaluate layout reconstruction fidelity. Ignore OCR text recognition errors, minor deviations in formula content, or correctness of data within charts.
- Due to font scaling or rendering engine differences, the prediction may render multiple pages; consider which page each element appears on.

[Scoring Criteria]
Please assign scores from 0 to 4 for the following three dimensions. The scoring must strictly follow the criteria below, and provide concise, objective justifications:

1. macro_distribution:
Evaluate the overall layout structure, relative positions of modules, and continuity of reading flow (including cross-page logic).
   - 4: The macro layout structure (single/double column) is perfectly reproduced. All modules (title/charts/body text/formulas) match the GT positions exactly. Perfect single-page layout.
   - 3: The structure is largely consistent, with slight vertical drift of modules; in multi-page cases, reading flow is smooth with only a few extra lines of text.
   - 2: Noticeable structural changes (e.g., partial shift from double-column to single-column), or charts are clearly displaced or moved to another page.
   - 1: The layout structure is severely damaged; charts/formulas intrude into the text flow.
   - 0: Content is completely disordered, structure collapses, and reading flow is broken.

2. alignment_logic:
Evaluate alignment details such as edges, baselines, indentation, and centering.
   - 4: All alignment types are perfectly reproduced, and all content remains within a reasonable layout without any noticeable anomalies.
   - 3: Most alignments are correct, with only a few minor indentation or edge alignment issues in some paragraphs, formulas, or charts.
   - 2: Multiple noticeable alignment failures (e.g., centered titles shifted to one side, loss of list indentation hierarchy, or content exceeding normal boundaries).
   - 1: Large-scale misalignment; uneven column edges; visually chaotic layout.
   - 0: No coherent alignment logic at all.

3. spacing_proportion:
Evaluate whitespace (line spacing, paragraph spacing, margins) and relative visual scale (font hierarchy, chart scaling).
   - 4: Whitespace closely matches GT; element proportions are perfectly reproduced (charts properly scaled; clear distinction between heading levels and body text).
   - 3: Spacing and proportions are generally reasonable; occasional minor inconsistencies in paragraph spacing or slight chart scaling issues; font hierarchy slightly weakened but still clear.
   - 2: Noticeable imbalance (e.g., charts tightly packed with no spacing, large unreasonable blank areas; small icons overly enlarged, or important charts severely reduced).
   - 1: Severe distortion (e.g., overlapping content; body text larger than headings, breaking hierarchy).
   - 0: Elements are compressed, overlapping, or fragmented; proportions are completely out of control, causing visual distortion.

[Output Requirements]
Output in JSON format, maintaining the following structure. Do not add any extra text:
```json
{
  "metrics": {
    "macro_distribution": {"reasoning": "", "score": x},
    "alignment_logic": {"reasoning": "", "score": x},
    "spacing_proportion": {"reasoning": "", "score": x}
  }
}
```
"""


# Set the models you want to evaluate.
MODELS = []

# Set metric model manually here.
METRIC_MODEL = ""
NAME = None
LIMIT = None
MAX_WORKERS = 8

# Set metric client parameters manually here.

METRIC_BASE_URL = ""
METRIC_API_KEY = ""
METRIC_TIMEOUT = 600
DPI = DEFAULT_DPI
VRF_A_METRICS = (
    "macro_distribution",
    "alignment_logic",
    "spacing_proportion",
)
VRF_A_MIN_SCORE = 0
VRF_A_MAX_SCORE = 4


class MetricResponseError(RuntimeError):
    def __init__(self, message: str, raw_response: str | None = None):
        super().__init__(message)
        self.raw_response = raw_response


def request_metric_content(model: str, messages) -> str:
    client = OpenAI(
        base_url=METRIC_BASE_URL,
        api_key=METRIC_API_KEY,
        timeout=METRIC_TIMEOUT,
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
        )
    except Exception as exc:
        raise RuntimeError(f"Metric request failed: {exc}") from exc

    try:
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError("empty content")
        return content
    except Exception as exc:
        fallback = str(getattr(resp, "output_text", ""))
        if fallback:
            return fallback
        raise RuntimeError(f"response parse failed: {exc}") from exc


def request_metric_json(model: str, system_prompt: str, user_content):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    content = request_metric_content(model, messages)
    try:
        return parse_json_content(content), content
    except Exception as exc:
        raise MetricResponseError(f"metric output is not valid JSON: {exc}", raw_response=content) from exc


def sanitize_for_output(value):
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if str(key).lower().endswith("_b64"):
                continue
            cleaned[key] = sanitize_for_output(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_for_output(item) for item in value]
    if isinstance(value, str) and value.startswith("data:image/") and ";base64," in value:
        return "[base64 omitted]"
    return value


def strip_layout_results_for_output(results):
    keys = (
        "name",
        "status",
        "has_output_pdf",
        "pred_rendered_page_count",
        "score",
        "overall_score",
        "vrf_a",
        "metric_raw_response",
    )
    return [{key: result.get(key) for key in keys if key in result} for result in results]


def fallback_score_payload(notes: str):
    return {
        "metrics": {},
        "summary": {
            "overall_score": 1,
            "notes": notes,
        },
    }


def evaluate_one(metric_model: str, model: str, name: str, dpi: int, output_root: Path):
    gt_path = gt_image_path(name)
    pred_path = pred_pdf_path(model, name, output_root=output_root)
    if not gt_path.exists():
        raise FileNotFoundError(f"missing gt image: {gt_path}")
    if not pred_path.exists():
        score = fallback_score_payload("missing output_pdf; page assigned score 1")
        return {
            "name": name,
            "status": "missing_output_pdf",
            "has_output_pdf": False,
            "score": score,
            "overall_score": 1.0,
            "vrf_a": 0.0,
        }

    gt_page_b64 = file_to_base64(gt_path)
    pred_pages = pdf_to_base64_pages(pred_path, dpi=dpi)
    user_content = [
        {"type": "text", "text": "GT page image"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{gt_page_b64}"}},
        {"type": "text", "text": f"Pred rendered page count: {len(pred_pages)}"},
    ]
    for index, page_b64 in enumerate(pred_pages, start=1):
        user_content.append({"type": "text", "text": f"Rendered PDF page {index}"})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_b64}"}})

    score, raw_response = request_metric_json(metric_model, SYSTEM_PROMPT, user_content)
    score = attach_computed_overall_score(score)
    return {
        "name": name,
        "status": "scored",
        "has_output_pdf": True,
        "pred_rendered_page_count": len(pred_pages),
        "score": score,
        "metric_raw_response": raw_response,
        "overall_score": extract_overall_score(score),
        "vrf_a": compute_vrf_a(score, VRF_A_METRICS, VRF_A_MIN_SCORE, VRF_A_MAX_SCORE),
    }


def evaluate_dataset(metric_model: str, model: str, names, dpi: int, output_root: Path, max_workers: int):
    result_map = {}
    errors = []
    total = len(names)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(evaluate_one, metric_model, model, name, dpi, output_root): name
            for name in names
        }
        for future in as_completed(future_map):
            name = future_map[future]
            completed += 1
            try:
                result_map[name] = future.result()
                print(f"[OK][layout] {completed}/{total} | {name}")
            except Exception as exc:
                errors.append(
                    {
                        "name": name,
                        "error": str(exc),
                        "metric_raw_response": getattr(exc, "raw_response", None),
                    }
                )
                print(f"[ERR][layout] {completed}/{total} | {name}: {exc}")
    results = [result_map[name] for name in names if name in result_map]
    return results, errors


def build_summary(results, names, exec_records: dict):
    result_by_name = {item["name"]: item for item in results}
    all_scores = [result_by_name[name].get("overall_score") for name in names if name in result_by_name]
    all_vrf_a = [float(result_by_name.get(name, {}).get("vrf_a") or 0.0) for name in names]
    existing_pdf_scores = [
        item.get("overall_score")
        for item in results
        if item.get("has_output_pdf")
    ]
    python_and_latex_ok_scores = []
    for name in names:
        record = exec_records.get(name, {})
        if bool(record.get("python_ok")) and bool(record.get("latex_ok")) and name in result_by_name:
            python_and_latex_ok_scores.append(result_by_name[name].get("overall_score"))

    return {
        "requested_page_count": len(names),
        "scored_page_count": sum(1 for item in results if item.get("status") == "scored"),
        "missing_output_pdf_count": sum(1 for item in results if item.get("status") == "missing_output_pdf"),
        "error_page_count": max(0, len(names) - len(results)),
        "python_and_latex_ok_page_count": len(python_and_latex_ok_scores),
        "average_score_python_ok_and_latex_ok": safe_mean(python_and_latex_ok_scores),
        "average_score_all_pages": safe_mean(all_scores),
        "average_score_existing_output_pdf_only": safe_mean(existing_pdf_scores),
        "vrf_a": safe_mean(all_vrf_a),
    }


def run_for_model(model: str, names):
    output_dir = output_dir_for_metric(model, output_root=OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    exec_records = load_exec_rate_records(model, output_root=OUTPUT_DIR)
    print(f"[layout] start scoring | model={model} | pages={len(names)} | workers={MAX_WORKERS}")
    results, errors = evaluate_dataset(METRIC_MODEL, model, names, DPI, OUTPUT_DIR, MAX_WORKERS)
    summary = build_summary(results, names, exec_records)

    metric_model_tag = sanitize_filename_component(METRIC_MODEL)
    output = output_dir / f"LLM_gpt_layout_{metric_model_tag}.json"
    payload = {
        "model": model,
        "metric_model": METRIC_MODEL,
        "paths": {
            "gt_image_root": str(gt_image_path("").parent),
            "pred_output_pdf_root": str(pred_pdf_path(model, "", output_root=OUTPUT_DIR).parent),
            "exec_rate": str(output_dir / "exec_rate.json"),
        },
        "summary": summary,
        "requested_page_count": len(names),
        "results": sanitize_for_output(strip_layout_results_for_output(results)),
        "errors": sanitize_for_output(errors),
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"[layout] saved: {output}")


def main():
    names = load_data_keys()
    names = select_names(names, NAME, LIMIT)
    models = [str(model).strip() for model in MODELS if str(model).strip()]
    if not models:
        raise ValueError("No models configured. Please set MODELS at the top of GPT_Layout.py")

    print(f"[layout] requested_pages={len(names)}, models={len(models)}")
    for model in models:
        try:
            run_for_model(model, names)
        except Exception as exc:
            print(f"[layout] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
