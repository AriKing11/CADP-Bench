import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from ..evaluate.project_paths import CADP_DIR, OUTPUT_DIR
from .gpt_metric_common import (
    DEFAULT_DPI,
    attach_computed_overall_score,
    compute_vrf_s,
    extract_overall_score,
    load_data_payload,
    load_exec_rate_records,
    output_dir_for_metric,
    parse_json_content,
    pdf_to_base64_pages,
    sanitize_filename_component,
    safe_mean,
    select_names,
)

SYSTEM_PROMPT = """You are an expert in document parsing and table structure evaluation. Your task is to rigorously assess the restoration fidelity between a table in the original page image and the corresponding table in one or more rendered page images / parsing outputs.

Input:
1. One GT image containing the original table.
2. One or more predicted images or parsing-result renderings for the same test sample.

Evaluation Objective:
Evaluate how faithfully the predicted result restores the table in the GT image. The evaluation must consider:
- table topology and structure
- cell content accuracy
- formatting and alignment
- advanced visual styling

If a large table is split across multiple predicted pages, assess whether the page split is logically handled and whether all content is preserved without omission.

Scoring Instructions:
For each dimension below, assign an integer score from 0 to 4, strictly following the rubric. Also provide a brief, objective justification.

1. table_structure
Evaluate row/column organization, merged/split cells, and header hierarchy.
   - 4: Perfect structural restoration. Row and column layout exactly matches the GT. All merged cells (spanned cells) are restored with correct positions and spans. Header hierarchy is clear and perfectly aligned.
   - 3: Structure is mostly correct. There are only minor non-critical merge/split errors, but they do not affect the ownership of data across full rows or columns.
   - 2: Noticeable structural errors exist, such as row/column misalignment, row shifting, or incorrect header merges that partially confuse data association.
   - 1: The table topology is severely damaged. Many merged cells fail or are incorrectly split, making it difficult to locate original data by row and column.
   - 0: The table structure collapses completely, appearing as plain text or with fully broken row/column logic.

2. table_content
Evaluate the accuracy of text, numbers, symbols, and preservation of empty cells inside each cell.
   - 4: All cell content is restored with 100% accuracy. No missing, extra, or incorrect characters. Punctuation is exact. Empty cells are correctly preserved.
   - 3: Content is overwhelmingly accurate, with only a few minor OCR-like issues (for example, full-width/half-width symbol confusion, or 0 vs O), but no change to core meaning or numeric value.
   - 2: Multiple obvious content errors exist, such as missing words, incorrect characters, altered numbers, missing decimal points, wrong units, or hallucinated text.
   - 1: Large portions of the content are missing or incorrect. Important data (such as amounts, key metrics, or identifiers) is badly distorted, or many empty cells are incorrectly filled with garbage text.
   - 0: Content is almost entirely unrecognizable, empty, or completely wrong.

3. format_and_alignment
Evaluate alignment, line breaks, font hierarchy, emphasis styles (bold, italic, underline), and overall visual proportion.
   - 4: Alignment is fully correct (for example, centered titles, right-aligned numbers, left-aligned body text). Line wrapping is natural and closely matches the GT. Font hierarchy is clear. Bold, italic, underline, and other emphasis styles are accurately restored. Column widths, row heights, and overall proportions closely match the GT.
   - 3: Most formatting and alignment are correct, with only minor local deviations. Line breaks or font proportions may differ slightly. A few emphasis styles may be imperfect, but overall readability and interpretation are unaffected.
   - 2: Clear formatting problems exist, such as inconsistent alignment across columns, awkward line wrapping, unbalanced font hierarchy, or partially missing bold/italic/underline styles. The table remains readable, but usability is reduced.
   - 1: Formatting is obviously chaotic. Text is cramped, overflowed, miswrapped, misaligned, or overlapping. Alignment logic fails in many places. Emphasis styles are mostly missing or incorrect, seriously harming readability.
   - 0: The table loses nearly all formatting logic and visual organization. Content is piled together and cannot be understood through layout or styling.

4. advanced_style
Evaluate higher-level visual styling, including background colors, fills/shading, text colors, border thickness and line styles, separator hierarchy, bullets, arrows, asterisks, brackets, superscripts/subscripts, and other special symbols or decorative elements.
   - 4: All advanced styles are accurately restored. Background fills, shading, text colors, border weights, solid/dashed lines, separator hierarchy, and special symbols are complete and correctly positioned.
   - 3: Most advanced styles are restored correctly. There may be slight deviations in color intensity, border thickness, or a few symbol style details, but the visual hierarchy and emphasis remain clear.
   - 2: Noticeable advanced-style loss or errors exist, such as missing header background color, missing key borders, inconsistent line styles, or missing/replaced special symbols, causing visible mismatch from the GT.
   - 1: Advanced styling is severely distorted. Many colors, borders, and symbols are missing or wrong, and important regions can no longer be distinguished visually.
   - 0: Almost no advanced styling is preserved. Colors, borders, and special symbols are entirely missing or fundamentally incorrect.

Output Requirements:
Output in JSON format, maintaining the following structure. Do not add any extra text:
```json
{
  "metrics": {
    "table_structure": {"reasoning": "", "score": x},
    "table_content": {"reasoning": "", "score": x},
    "format_and_alignment": {"reasoning": "", "score": x},
    "advanced_style": {"reasoning": "", "score": x}
  }
}
```
Notes:
*Compare them on a cell-by-cell basis*
"""


GT_TABLE_PDF_ROOT = CADP_DIR / "table_pdf"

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
DPI = DEFAULT_DPI
VRF_S_METRICS = (
    "table_structure",
    "table_content",
    "format_and_alignment",
    "advanced_style",
)
VRF_S_MIN_SCORE = 0
VRF_S_MAX_SCORE = 4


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


def has_gt_table(item) -> bool:
    if not isinstance(item, dict):
        return False

    table_num = item.get("table_num")
    try:
        if int(table_num) > 0:
            return True
    except (TypeError, ValueError):
        pass

    tables = item.get("table")
    if isinstance(tables, list):
        return any(bool(str(table or "").strip()) for table in tables)
    if isinstance(tables, str):
        return bool(tables.strip())
    return False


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


def evaluate_pair(metric_model: str, gt_pdf_path: str, pred_pdf_path: str, dpi: int):
    gt_pages = pdf_to_base64_pages(Path(gt_pdf_path), dpi=dpi)
    pred_pages = pdf_to_base64_pages(Path(pred_pdf_path), dpi=dpi)
    user_content = [
        {"type": "text", "text": f"GT table rendered page count: {len(gt_pages)}"},
    ]
    for index, page_b64 in enumerate(gt_pages, start=1):
        user_content.append({"type": "text", "text": f"GT table rendered page {index}"})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_b64}"}})
    user_content.append({"type": "text", "text": f"Pred table rendered page count: {len(pred_pages)}"})
    for index, page_b64 in enumerate(pred_pages, start=1):
        user_content.append({"type": "text", "text": f"Pred table rendered page {index}"})  
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_b64}"}})

    score, raw_response = request_metric_json(metric_model, SYSTEM_PROMPT, user_content)
    score = attach_computed_overall_score(score)
    overall_score = extract_overall_score(score)
    vrf_s = compute_vrf_s(score, VRF_S_METRICS, VRF_S_MIN_SCORE, VRF_S_MAX_SCORE)
    return score, raw_response, overall_score, vrf_s, len(gt_pages), len(pred_pages)


def evaluate_one(metric_model: str, model: str, name: str, gt_groups: dict, pred_groups: dict, dpi: int):
    gt_records = gt_groups.get(name, [])
    pred_records = pred_groups.get(name, [])

    if not gt_records:
        return {
            "name": name,
            "status": "no_gt_table",
            "gt_table_count": 0,
            "pred_table_count": len(pred_records),
            "matched_pair_count": 0,
            "page_score": None,
            "overall_score": None,
            "pairs": [],
        }

    if len(gt_records) != len(pred_records):
        pairs = []
        for pair_index, gt_record in enumerate(gt_records):
            pred_record = pred_records[pair_index] if pair_index < len(pred_records) else None
            pairs.append(
                {
                    "pair_index": pair_index,
                    "gt_index": gt_record["index"],
                    "pred_index": pred_record["index"] if pred_record else None,
                    "status": "count_mismatch",
                    "gt_pdf_path": gt_record["pdf_path"],
                    "pred_pdf_path": pred_record["pdf_path"] if pred_record else None,
                    "gt_rendered_page_count": None,
                    "pred_rendered_page_count": None,
                    "score": fallback_score_payload("table count mismatch; pair assigned score 1"),
                    "overall_score": 1.0,
                    "vrf_s": 0.0,
                    "metric_raw_response": None,
                }
            )
        return {
            "name": name,
            "status": "count_mismatch",
            "gt_table_count": len(gt_records),
            "pred_table_count": len(pred_records),
            "matched_pair_count": 0,
            "page_score": 1.0,
            "overall_score": 1.0,
            "vrf_s": 0.0,
            "pairs": pairs,
        }

    pairs = []
    pair_scores = []
    for pair_index, gt_record in enumerate(gt_records):
        pred_record = pred_records[pair_index]
        score, raw_response, pair_overall_score, pair_vrf_s, gt_rendered_page_count, pred_rendered_page_count = evaluate_pair(
            metric_model,
            gt_record["pdf_path"],
            pred_record["pdf_path"],
            dpi,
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

    page_score = safe_mean(pair_scores)
    page_vrf_s = safe_mean(pair.get("vrf_s") for pair in pairs)
    return {
        "name": name,
        "status": "scored",
        "gt_table_count": len(gt_records),
        "pred_table_count": len(pred_records),
        "matched_pair_count": len(pairs),
        "page_score": page_score,
        "overall_score": page_score,
        "vrf_s": page_vrf_s,
        "pairs": pairs,
    }


def evaluate_dataset(metric_model: str, model: str, names, gt_groups: dict, pred_groups: dict, dpi: int, max_workers: int):
    result_map = {}
    errors = []
    total = len(names)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(evaluate_one, metric_model, model, name, gt_groups, pred_groups, dpi): name
            for name in names
        }
        for future in as_completed(future_map):
            name = future_map[future]
            completed += 1
            try:
                result_map[name] = future.result()
                print(f"[table] [OK] {completed}/{total} | {name}")
            except Exception as exc:
                errors.append(
                    {
                        "name": name,
                        "error": str(exc),
                        "metric_raw_response": getattr(exc, "raw_response", None),
                    }
                )
                print(f"[table] [ERR] {completed}/{total} | {name}: {exc}")
    results = [result_map[name] for name in names if name in result_map]
    return results, errors


def strip_table_results_for_output(results):
    keys = (
        "name",
        "status",
        "gt_table_count",
        "pred_table_count",
        "matched_pair_count",
        "page_score",
        "overall_score",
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


def build_summary(
    results,
    names,
    exec_records: dict,
    skipped_no_gt_table_count: int,
    expected_gt_table_count: int,
):
    result_by_name = {item["name"]: item for item in results}
    all_page_scores = [result_by_name[name].get("overall_score") for name in names if name in result_by_name]
    existing_pdf_page_scores = [
        item.get("overall_score")
        for item in results
        if (item.get("pred_table_count") or 0) > 0
    ]
    python_and_latex_ok_page_scores = []
    all_pair_scores = []
    existing_pdf_pair_scores = []
    python_and_latex_ok_pair_scores = []
    all_pair_vrf_s = []
    total_gt_pairs = 0
    matched_pair_count = 0

    for item in results:
        total_gt_pairs += int(item.get("gt_table_count") or 0)
        matched_pair_count += int(item.get("matched_pair_count") or 0)
        for pair in item.get("pairs", []):
            all_pair_vrf_s.append(float(pair.get("vrf_s") or 0.0))
            if pair.get("overall_score") is not None:
                all_pair_scores.append(pair.get("overall_score"))
                if (item.get("pred_table_count") or 0) > 0:
                    existing_pdf_pair_scores.append(pair.get("overall_score"))

    for name in names:
        record = exec_records.get(name, {})
        if bool(record.get("python_ok")) and bool(record.get("latex_ok")) and name in result_by_name:
            page_result = result_by_name[name]
            python_and_latex_ok_page_scores.append(page_result.get("overall_score"))
            for pair in page_result.get("pairs", []):
                if pair.get("overall_score") is not None:
                    python_and_latex_ok_pair_scores.append(pair.get("overall_score"))

    return {
        "requested_page_count": len(names),
        "skipped_no_gt_table_count": skipped_no_gt_table_count,
        "scored_page_count": sum(1 for item in results if item.get("status") == "scored"),
        "count_mismatch_page_count": sum(1 for item in results if item.get("status") == "count_mismatch"),
        "error_page_count": max(0, len(names) - len(results)),
        "total_gt_table_count": expected_gt_table_count,
        "matched_pair_count": matched_pair_count,
        "python_and_latex_ok_page_count": len(python_and_latex_ok_page_scores),
        "average_page_score_all_pages": safe_mean(all_page_scores),
        "average_pair_score_all_pairs": safe_mean(all_pair_scores),
        "average_score_all_tables": safe_mean(all_pair_scores),
        "average_score_python_ok_and_latex_ok": safe_mean(python_and_latex_ok_pair_scores),
        "average_score_all_pages": safe_mean(all_pair_scores),
        "average_score_existing_output_pdf_only": safe_mean(existing_pdf_pair_scores),
        "average_page_score_existing_output_pdf_only": safe_mean(existing_pdf_page_scores),
        "average_page_score_python_ok_and_latex_ok": safe_mean(python_and_latex_ok_page_scores),
        "vrf_s": safe_mean(
            all_pair_vrf_s
            + [0.0] * max(0, expected_gt_table_count - len(all_pair_vrf_s))
        ),
    }


def run_for_model(model: str, names, skipped_no_gt_table_count: int, gt_groups: dict):
    output_dir = output_dir_for_metric(model, output_root=OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    exec_records = load_exec_rate_records(model, output_root=OUTPUT_DIR)
    pred_pdf_root = output_dir / "table_pdf"
    pred_groups = load_element_pdf_groups(pred_pdf_root, "table")

    print(f"[table] start scoring | model={model} | pages={len(names)} | workers={MAX_WORKERS}")
    results, errors = evaluate_dataset(METRIC_MODEL, model, names, gt_groups, pred_groups, DPI, MAX_WORKERS)
    expected_gt_table_count = sum(len(gt_groups.get(name, [])) for name in names)
    summary = build_summary(
        results,
        names,
        exec_records,
        skipped_no_gt_table_count,
        expected_gt_table_count,
    )

    metric_model_tag = sanitize_filename_component(METRIC_MODEL)
    output = output_dir / f"LLM_gpt_table_{metric_model_tag}.json"
    payload = {
        "model": model,
        "metric_model": METRIC_MODEL,
        "paths": {
            "gt_table_pdf_root": str(GT_TABLE_PDF_ROOT),
            "pred_table_pdf_root": str(pred_pdf_root),
            "exec_rate": str(output_dir / "exec_rate.json"),
        },
        "summary": summary,
        "requested_page_count": len(names),
        "skipped_no_gt_table_count": skipped_no_gt_table_count,
        "results": sanitize_for_output(strip_table_results_for_output(results)),
        "errors": sanitize_for_output(errors),
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"[table] saved: {output}")


def main():
    _, data_payload = load_data_payload()
    all_names = list(data_payload.keys())
    selected_names = select_names(all_names, NAME, LIMIT)
    names = [name for name in selected_names if has_gt_table(data_payload.get(name))]
    skipped_no_gt_table_count = len(selected_names) - len(names)
    gt_groups = load_element_pdf_groups(GT_TABLE_PDF_ROOT, "table")
    names = [name for name in names if gt_groups.get(name)]

    models = [str(model).strip() for model in MODELS if str(model).strip()]
    if not models:
        raise ValueError("No models configured. Please set MODELS at the top of GPT_Table.py")

    print(
        f"[table] selected_pages={len(selected_names)}, requested_pages={len(names)}, "
        f"skipped_no_gt_table={skipped_no_gt_table_count}, models={len(models)}"
    )
    for model in models:
        try:
            run_for_model(model, names, skipped_no_gt_table_count, gt_groups)
        except Exception as exc:
            print(f"[table] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
