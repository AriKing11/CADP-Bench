import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from ..evaluate.project_paths import CADP_DIR, OUTPUT_DIR

from .gpt_metric_common import (
    attach_computed_overall_score,
    compute_vrf_s,
    extract_overall_score,
    load_data_payload,
    output_dir_for_metric,
    parse_json_content,
    pdf_to_base64_pages,
    sanitize_filename_component,
    safe_mean,
    select_names,
)

SYSTEM_PROMPT = """You are a professional expert in pseudocode layout parsing and visual restoration evaluation. Your task is to strictly evaluate the visual and structural consistency between a GT algorithm render and a predicted algorithm render.

[Evaluation Criteria]
Please score the following three dimensions on a scale of 1-5. The scoring must strictly follow the specific criteria below, and provide concise, objective reasons:

1. Structure and Indentation Fidelity (structure_and_indentation): Examine the number of lines of code, line numbers (if any), hierarchical indentation, and the border lines/guidelines of code blocks.
   - 5 points: Hierarchical indentation is perfectly consistent with the GT, accurately restoring the nested levels of control flows such as if/for/while; line numbers correspond completely; the overall algorithm borders and separator lines have no omissions.
   - 4 points: The vast majority of the structure is correct, occasionally there are slight deviations in single-line indentation, but it does not affect the visual hierarchy of the overall control flow.
   - 3 points: There are obvious structural flaws, such as missing original line numbers in the GT, or the indentation levels of some nested code blocks are lost/confused, but the rough structure remains.
   - 2 points: The indentation logic is severely damaged, multiple nested levels are flattened or disordered, resulting in an extremely chaotic visual control flow of the code.
   - 1 point: No structure to speak of, all code is crowded together or completely flattened into regular paragraphs.

2. Math Symbols and Content Transcription (math_and_content_transcription): Examine the accuracy of variable names, mathematical formulas, Greek letters, and logical/assignment operators (such as \\leftarrow, \\forall, \\sum).
   - 5 points: All regular text, complex mathematical symbols, superscripts/subscripts, and special operators are perfectly and precisely recognized and restored, without a single error or omission.
   - 4 points: The main content is precise, with only a very few (1-2) minor OCR or LaTeX compilation flaws.
   - 3 points: There are multiple obvious symbol transcription errors, but the original meaning can still be barely guessed.
   - 2 points: Large-scale failure in recognizing mathematical symbols, garbled text, or loss; core formulas are completely damaged.
   - 1 point: Completely failed to correctly recognize the math/symbol content in the pseudocode, or presents meaningless garbled text.

3. Style and Formatting (style_and_formatting): Examine the style of keywords (bold/italic), font environment (distinction between math mode and text mode), and the alignment logic of comments.
   - 5 points: The font weight (bold/regular) of keywords (e.g., Input, while, return) is consistent with the GT; variables (italic math mode) and regular explanatory text (upright) are strictly distinguished; end-of-line comment symbols and indentation alignment are perfectly restored.
   - 4 points: The style is mostly correct; occasionally keywords might be forgotten to be bolded, or comment alignment has extremely slight misalignment.
   - 3 points: Obvious neglect of style details, for example, no bold/italic distinction throughout the entire text, or comment positions are messy and unaligned.
   - 2 points: Formatting style is completely wrong, for example, forcing all plain text into math mode, making it visually extremely unprofessional.
   - 1 point: No formatting style to speak of at all.


[Output Requirements]
The output must be JSON, do not add any additional text:
```json
{
  "metrics": {
    "structure_and_indentation": {"reasoning": "", "score": x},
    "math_and_content_transcription": {"reasoning": "", "score": x},
    "style_and_formatting": {"reasoning": "", "score": x}
  }
}
```
"""


GT_ALGORITHM_PDF_ROOT = CADP_DIR / "algorithm_pdf"

# Set the models you want to evaluate.
MODELS = []

# Set metric model manually here.
METRIC_MODEL = ""
NAME = None
LIMIT = None
MAX_WORKERS = 12

# Set metric client parameters manually here.
METRIC_BASE_URL = ""
METRIC_API_KEY = ""
METRIC_TIMEOUT = 600
DPI = 200
VRF_S_METRICS = (
    "structure_and_indentation",
    "math_and_content_transcription",
    "style_and_formatting",
)
VRF_S_MIN_SCORE = 1
VRF_S_MAX_SCORE = 5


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


def fallback_score_payload(notes: str):
    return {
        "metrics": {},
        "summary": {
            "overall_score": 1,
            "notes": notes,
        },
    }


def fallback_pair_result(gt_record: dict | None, pred_record: dict | None, pair_index: int, note: str):
    return {
        "pair_index": pair_index,
        "gt_index": gt_record["index"] if gt_record else None,
        "pred_index": pred_record["index"] if pred_record else None,
        "status": "count_mismatch",
        "gt_pdf_path": gt_record["pdf_path"] if gt_record else None,
        "pred_pdf_path": pred_record["pdf_path"] if pred_record else None,
        "gt_rendered_page_count": None,
        "pred_rendered_page_count": None,
        "score": fallback_score_payload(note),
        "overall_score": 1.0,
        "vrf_s": 0.0,
        "metric_raw_response": None,
    }


def load_element_pdf_groups(pdf_root: Path, element: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    token = f"__{element}_"
    if not pdf_root.exists():
        return groups

    for path in sorted(pdf_root.glob(f"*__{element}_*.pdf")):
        stem = path.stem
        if token not in stem:
            continue
        page_key, index_text = stem.rsplit(token, 1)
        try:
            index = int(index_text)
        except ValueError:
            continue
        groups.setdefault(page_key, []).append(
            {
                "index": index,
                "pdf_path": str(path),
            }
        )

    for records in groups.values():
        records.sort(key=lambda x: x["index"])
    return groups


def evaluate_pair(metric_model: str, gt_pdf_path: str, pred_pdf_path: str):
    gt_pages = pdf_to_base64_pages(Path(gt_pdf_path), dpi=DPI)
    pred_pages = pdf_to_base64_pages(Path(pred_pdf_path), dpi=DPI)
    user_content = [
        {"type": "text", "text": f"GT algorithm rendered page count: {len(gt_pages)}"},
    ]
    for index, page_b64 in enumerate(gt_pages, start=1):
        user_content.append({"type": "text", "text": f"GT algorithm rendered page {index}"})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_b64}"}})
    user_content.append({"type": "text", "text": f"Pred algorithm rendered page count: {len(pred_pages)}"})
    for index, page_b64 in enumerate(pred_pages, start=1):
        user_content.append({"type": "text", "text": f"Pred algorithm rendered page {index}"})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_b64}"}})

    score, raw_response = request_metric_json(metric_model, SYSTEM_PROMPT, user_content)
    score = attach_computed_overall_score(score)
    overall_score = extract_overall_score(score)
    vrf_s = compute_vrf_s(score, VRF_S_METRICS, VRF_S_MIN_SCORE, VRF_S_MAX_SCORE)
    return score, raw_response, overall_score, vrf_s, len(gt_pages), len(pred_pages)


def evaluate_one(metric_model: str, model: str, name: str, gt_groups: dict, pred_groups: dict):
    gt_records = gt_groups.get(name, [])
    pred_records = pred_groups.get(name, [])

    if not gt_records:
        return {
            "name": name,
            "status": "no_gt_algorithm",
            "gt_algorithm_count": 0,
            "pred_algorithm_count": len(pred_records),
            "matched_pair_count": 0,
            "page_score": None,
            "pairs": [],
        }

    pairs = []
    pair_scores = []

    shared_count = min(len(gt_records), len(pred_records))
    has_count_mismatch = len(gt_records) != len(pred_records)

    for pair_index in range(shared_count):
        gt_record = gt_records[pair_index]
        pred_record = pred_records[pair_index]
        score, raw_response, pair_overall_score, pair_vrf_s, gt_rendered_page_count, pred_rendered_page_count = evaluate_pair(
            metric_model,
            gt_record["pdf_path"],
            pred_record["pdf_path"],
        )
        pairs.append(
            {
                "pair_index": pair_index,
                "gt_index": gt_record["index"],
                "pred_index": pred_record["index"],
                "status": "scored",
                "gt_pdf_path": gt_record["pdf_path"],
                "pred_pdf_path": pred_record["pdf_path"],
                "gt_rendered_page_count": gt_rendered_page_count,
                "pred_rendered_page_count": pred_rendered_page_count,
                "score": score,
                "overall_score": pair_overall_score,
                "vrf_s": pair_vrf_s,
                "metric_raw_response": raw_response,
            }
        )
        if pair_overall_score is not None:
            pair_scores.append(pair_overall_score)

    for pair_index in range(shared_count, len(gt_records)):
        gt_record = gt_records[pair_index]
        pairs.append(
            fallback_pair_result(
                gt_record,
                None,
                pair_index,
                "algorithm count mismatch; missing predicted algorithm; pair assigned score 1",
            )
        )
        pair_scores.append(1.0)

    extra_pred_count = max(0, len(pred_records) - len(gt_records))
    page_vrf_s = safe_mean(pair.get("vrf_s") for pair in pairs)

    return {
        "name": name,
        "status": "count_mismatch" if has_count_mismatch else ("scored" if pairs else "no_pairs"),
        "gt_algorithm_count": len(gt_records),
        "pred_algorithm_count": len(pred_records),
        "matched_pair_count": sum(1 for pair in pairs if pair.get("status") == "scored"),
        "page_score": safe_mean(pair_scores),
        "vrf_s": page_vrf_s,
        "extra_pred_algorithm_count": extra_pred_count,
        "pairs": pairs,
    }


def evaluate_dataset(metric_model: str, model: str, names, gt_groups: dict, pred_groups: dict, max_workers: int):
    result_map = {}
    errors = []
    total = len(names)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(evaluate_one, metric_model, model, name, gt_groups, pred_groups): name
            for name in names
        }
        for future in as_completed(future_map):
            name = future_map[future]
            completed += 1
            try:
                result_map[name] = future.result()
                print(f"[alg] [OK] {completed}/{total} | {name}")
            except Exception as exc:
                errors.append(
                    {
                        "name": name,
                        "error": str(exc),
                        "metric_raw_response": getattr(exc, "raw_response", None),
                    }
                )
                print(f"[alg] [ERR] {completed}/{total} | {name}: {exc}")
    results = [result_map[name] for name in names if name in result_map]
    return results, errors


def strip_alg_results_for_output(results):
    keys = (
        "name",
        "status",
        "gt_algorithm_count",
        "pred_algorithm_count",
        "matched_pair_count",
        "page_score",
        "vrf_s",
        "pairs",
    )
    stripped = []
    for result in results:
        item = {key: result.get(key) for key in keys if key in result}
        if "pairs" in item:
            clean_pairs = []
            for pair in item["pairs"]:
                clean_pairs.append(
                    {
                        "pair_index": pair.get("pair_index"),
                        "gt_index": pair.get("gt_index"),
                        "pred_index": pair.get("pred_index"),
                        "status": pair.get("status"),
                        "overall_score": pair.get("overall_score"),
                        "vrf_s": pair.get("vrf_s"),
                        "score": pair.get("score"),
                        "metric_raw_response": pair.get("metric_raw_response"),
                        "gt_pdf_path": pair.get("gt_pdf_path"),
                        "pred_pdf_path": pair.get("pred_pdf_path"),
                        "gt_rendered_page_count": pair.get("gt_rendered_page_count"),
                        "pred_rendered_page_count": pair.get("pred_rendered_page_count"),
                    }
                )
            item["pairs"] = clean_pairs
        stripped.append(item)
    return stripped


def build_summary(results, names, exec_records: dict, expected_gt_algorithm_count: int):
    result_by_name = {item["name"]: item for item in results}
    all_page_scores = [result_by_name[name].get("page_score") for name in names if name in result_by_name]

    all_pair_scores = []
    existing_pdf_page_scores = [
        item.get("page_score")
        for item in results
        if (item.get("pred_algorithm_count") or 0) > 0
    ]
    python_and_latex_ok_page_scores = []
    existing_pdf_pair_scores = []
    python_and_latex_ok_pair_scores = []
    total_gt_pairs = 0
    matched_pair_count = 0
    count_mismatch_pair_count = 0
    all_pair_vrf_s = []

    for item in results:
        for pair in item.get("pairs", []):
            total_gt_pairs += 1
            all_pair_vrf_s.append(float(pair.get("vrf_s") or 0.0))
            if pair.get("status") == "scored":
                matched_pair_count += 1
            if pair.get("status") == "count_mismatch":
                count_mismatch_pair_count += 1
            score = pair.get("overall_score")
            if score is not None:
                all_pair_scores.append(score)
                if (item.get("pred_algorithm_count") or 0) > 0:
                    existing_pdf_pair_scores.append(score)

    for name in names:
        record = exec_records.get(name, {})
        if bool(record.get("python_ok")) and bool(record.get("latex_ok")) and name in result_by_name:
            page_result = result_by_name[name]
            page_score = page_result.get("page_score")
            if page_score is not None:
                python_and_latex_ok_page_scores.append(page_score)
            for pair in page_result.get("pairs", []):
                if pair.get("overall_score") is not None:
                    python_and_latex_ok_pair_scores.append(pair.get("overall_score"))

    return {
        "requested_page_count": len(names),
        "result_page_count": len(results),
        "error_page_count": max(0, len(names) - len(results)),
        "count_mismatch_page_count": sum(1 for item in results if item.get("status") == "count_mismatch"),
        "total_gt_algorithm_count": expected_gt_algorithm_count,
        "matched_pair_count": matched_pair_count,
        "count_mismatch_pair_count": count_mismatch_pair_count,
        "python_and_latex_ok_page_count": len(python_and_latex_ok_page_scores),
        "average_page_score_all_pages": safe_mean(all_page_scores),
        "average_pair_score_all_pairs": safe_mean(all_pair_scores),
        "average_score_all_algorithms": safe_mean(all_pair_scores),
        "average_score_python_ok_and_latex_ok": safe_mean(python_and_latex_ok_pair_scores),
        "average_score_all_pages": safe_mean(all_pair_scores),
        "average_score_existing_output_pdf_only": safe_mean(existing_pdf_pair_scores),
        "average_page_score_existing_output_pdf_only": safe_mean(existing_pdf_page_scores),
        "average_page_score_python_ok_and_latex_ok": safe_mean(python_and_latex_ok_page_scores),
        "vrf_s": safe_mean(
            all_pair_vrf_s
            + [0.0] * max(0, expected_gt_algorithm_count - len(all_pair_vrf_s))
        ),
    }


def run_for_model(model: str, names, data_path: Path, gt_groups: dict):
    output_dir = output_dir_for_metric(model, output_root=OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_pdf_root = output_dir / "algorithm_pdf"
    pred_groups = load_element_pdf_groups(pred_pdf_root, "algorithm")

    print(f"[alg] start scoring | model={model} | pages={len(names)} | workers={MAX_WORKERS}")
    results, errors = evaluate_dataset(METRIC_MODEL, model, names, gt_groups, pred_groups, MAX_WORKERS)
    expected_gt_algorithm_count = sum(len(gt_groups.get(name, [])) for name in names)
    summary = build_summary(results, names, {}, expected_gt_algorithm_count)

    metric_model_tag = sanitize_filename_component(METRIC_MODEL)
    output = output_dir / f"LLM_gpt_alg_{metric_model_tag}.json"
    payload = {
        "model": model,
        "metric_model": METRIC_MODEL,
        "dataset": {
            "data_path": str(data_path),
            "requested_page_count": len(names),
        },
        "paths": {
            "gt_algorithm_pdf_root": str(GT_ALGORITHM_PDF_ROOT),
            "pred_algorithm_pdf_root": str(pred_pdf_root),
            "exec_rate": None,
        },
        "summary": summary,
        "results": sanitize_for_output(strip_alg_results_for_output(results)),
        "errors": sanitize_for_output(errors),
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"[alg] saved: {output}")


def main():
    data_path, data_payload = load_data_payload()
    data_keys = list(data_payload.keys())
    names = select_names(data_keys, NAME, LIMIT)
    gt_groups = load_element_pdf_groups(GT_ALGORITHM_PDF_ROOT, "algorithm")
    names = [name for name in names if gt_groups.get(name)]

    models = [str(model).strip() for model in MODELS if str(model).strip()]
    if not models:
        raise ValueError("No models configured. Please set MODELS at the top of GPT_ALG.py")

    print(
        f"[alg] data_path={data_path}, "
        f"requested_pages={len(names)}, models={len(models)}"
    )
    for model in models:
        try:
            run_for_model(model, names, data_path, gt_groups)
        except Exception as exc:
            print(f"[alg] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
