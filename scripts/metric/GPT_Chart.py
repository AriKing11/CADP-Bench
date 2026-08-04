import base64
import json
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from openai import OpenAI

from ..evaluate.project_paths import OUTPUT_DIR
from .matching_utils import optimal_row_matching
from .gpt_metric_common import (
    attach_computed_overall_score,
    caption_similarity,
    compute_vrf_a,
    extract_overall_score,
    file_to_base64,
    flatten_text,
    gt_mineru_dir,
    load_content_list,
    load_data_keys,
    normalize_caption_text,
    ordered_items,
    output_dir_for_metric,
    parse_json_content,
    pred_mineru_dir,
    resolve_mineru_image,
    sanitize_filename_component,
    select_names,
)

SYSTEM_PROMPT = """You are a professional data visualization evaluation expert. Your task is to strictly evaluate the consistency between a "Ground Truth" chart and a "Predicted" chart, focusing on the data expression, visual elements, and layout design of the charts themselves.

[Scoring Criteria]
Please score the following four dimensions on a scale of 0 to 4. The scoring must strictly follow the specific criteria below, and you must provide concise, objective reasons:

1. Data Expression & Morphology (trend_shape) - The core metric, evaluating the accuracy of data transmission.
   - 4: The main trends, data point distribution, peak/valley positions, clustering structures, or overall shape are highly consistent with the original chart; visual deviations are difficult to discern with the naked eye.
   - 3: The overall shape is consistent, but there are extremely slight deviations in a very small number of local data points, line curvature, or bar heights, which do not affect the data's conclusions.
   - 2: Possesses the basic trend and rough structure of the original chart, but there are deviations clearly visible to the naked eye (e.g., some data points are misaligned, trend lines do not fit well).
   - 1: Retains only extremely vague morphological similarities; the relative sizes, trends, or distributions of key data have changed, easily misleading readers.
   - 0: Incorrect chart type, or the data morphology has absolutely no relation to the original chart.

2. Text & Labels (text_labels) - Evaluating the completeness of information transmission.
   - 4: The spelling, casing, and position of all key text (main/subtitles, legends, axis labels, tick values, data labels) are completely accurate.
   - 3: The text is basically complete, with only minor typographic shifts in non-critical positions, or occasional typos/omissions that do not affect understanding.
   - 2: There are obvious missing texts (e.g., missing an axis label) or relatively many typos, but this does not hinder guessing the basic content of the chart.
   - 1: Key information such as legends or axis ticks is lost, or overlapping and cluttered text makes it difficult to read.
   - 0: No meaningful text labels exist at all, or the text content completely contradicts the original chart.

3. Color & Visual Style (color_style) - Evaluating the consistency of visual encoding.
   - 4: Visual encodings such as color values (RGB/Hex), opacity, line types (solid/dashed), point types (circle/square/triangle), shadows, or fill patterns are highly consistent with the original chart.
   - 3: The color scheme is similar (e.g., same color palette but slight differences in saturation), line and point types basically correspond, and semantic differentiation functions remain intact.
   - 2: Completely different colors are used, but correct categorical differentiation is maintained (e.g., original uses red/blue, reproduction uses green/yellow); or there is a major style difference but the chart remains readable.
   - 1: Changes in color or visual style destroy the readability of the data (e.g., the original uses two colors to distinguish two categories, but the reproduction uses only one color).
   - 0: Extremely poor visual style, or severe contrast issues make the chart unviewable.

4. Local Layout & Proportions (local_layout) - Evaluating spatial composition.
   - 4: The aspect ratio of the plot area, legend position, axis margins, grid line density, and relative spatial relationships of internal elements are highly consistent.
   - 3: The overall layout is harmonious; only the legend position is slightly shifted, or there are slight differences in margin proportions.
   - 2: Obvious proportion imbalances appear (e.g., the original is a wide chart, but the reproduction is a square chart), or the legend/title encroaches on too much of the plot area's space.
   - 1: Severe mutual overlapping between elements occurs (e.g., labels blocking lines, legends covering data); spatial utilization is extremely unreasonable.
   - 0: The internal layout is fragmented, losing the basic structure of a chart.

[Output Requirements]
Output in JSON format, maintaining the following structure. Do not add any extra text:
```json
{
  "metrics": {
    "trend_shape": {"reasoning": "", "score": x},
    "text_labels": {"reasoning": "", "score": x},
    "color_style": {"reasoning": "", "score": x},
    "local_layout": {"reasoning": "", "score": x}
  }
}
```
"""


# Set the models you want to evaluate.
MODELS = []

# When True, only export the paired preview PDF/JSON and skip metric scoring.
PREVIEW_ONLY = False

# Set metric model manually here.
METRIC_MODEL = ""
NAME = None
LIMIT = None
MAX_WORKERS = 128

# Set metric client parameters manually here.
METRIC_BASE_URL = ""
METRIC_API_KEY = ""
METRIC_TIMEOUT = 600
VRF_A_METRICS = (
    "trend_shape",
    "text_labels",
    "color_style",
    "local_layout",
)
VRF_A_MIN_SCORE = 0
VRF_A_MAX_SCORE = 4


class MetricResponseError(RuntimeError):
    def __init__(self, message: str, raw_response: str | None = None):
        super().__init__(message)
        self.raw_response = raw_response


def call_model(model: str, messages) -> str:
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
    content = call_model(model, messages)
    try:
        return parse_json_content(content), content
    except Exception as exc:
        raise MetricResponseError(f"metric output is not valid JSON: {exc}", raw_response=content) from exc


def chart_meta(item):
    return {
        "caption": item.get("image_caption", []),
        "caption_key": normalize_caption_text(item.get("image_caption", [])),
        "footnote": item.get("image_footnote", []),
        "bbox": item.get("bbox"),
        "page_idx": item.get("page_idx"),
    }


def chart_caption(item) -> str:
    return flatten_text(item.get("image_caption", []))


def match_chart_items(gt_charts, pred_charts):
    if not gt_charts or not pred_charts:
        return [], "none"

    gt_captions = [chart_caption(item) for item in gt_charts]
    pred_captions = [chart_caption(item) for item in pred_charts]
    has_caption_signal = any(normalize_caption_text(text) for text in gt_captions + pred_captions)

    if not has_caption_signal:
        pair_count = min(len(gt_charts), len(pred_charts))
        return [(index, index, 0.0) for index in range(pair_count)], "order_no_caption"

    score_matrix = [
        [caption_similarity(gt_caption, pred_caption) for pred_caption in pred_captions]
        for gt_caption in gt_captions
    ]
    if max((max(row) for row in score_matrix), default=0.0) <= 0.0:
        pair_count = min(len(gt_charts), len(pred_charts))
        return [(index, index, 0.0) for index in range(pair_count)], "order_zero_similarity"

    matches = optimal_row_matching(score_matrix)
    matches.sort(key=lambda item: item[0])
    return matches, "caption_optimal"


def fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        return image
    scale = min(max_width / width, max_height / height, 1.0)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    if new_size == image.size:
        return image
    return image.resize(new_size)


def draw_wrapped_text(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, width: int, font):
    for line in textwrap.wrap(text, width=width) or [""]:
        draw.text((x, y), line, fill="black", font=font)
        y += 20
    return y


def preview_image_b64(image_path: Path | None):
    if image_path is None or not image_path.exists():
        return None
    return file_to_base64(image_path)


def decode_preview_image(image_b64: str | None):
    if not image_b64:
        return None
    try:
        return Image.open(BytesIO(base64.b64decode(image_b64))).convert("RGB")
    except Exception:
        return None


def preview_pair_to_page(result_name: str, pair: dict) -> Image.Image:
    page_width = 1800
    page_height = 1100
    margin = 40
    gap = 30
    header_height = 120
    column_width = (page_width - margin * 2 - gap) // 2
    image_max_width = column_width
    image_max_height = page_height - header_height - margin * 2

    canvas = Image.new("RGB", (page_width, page_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    title = (
        f"{result_name} | pair {pair['pair_index']} | status={pair['status']} | "
        f"strategy={pair.get('matching_strategy') or 'n/a'}"
    )
    y = draw_wrapped_text(draw, title, margin, margin, width=140, font=font)

    left_x = margin
    right_x = left_x + column_width + gap
    content_y = max(header_height, y + 10)
    draw.text((left_x, content_y), "GT", fill="black", font=font)
    draw.text((right_x, content_y), "Pred", fill="black", font=font)
    image_y = content_y + 25

    gt_img = decode_preview_image(pair.get("gt_image_b64"))
    pred_img = decode_preview_image(pair.get("pred_image_b64"))

    if gt_img is not None:
        gt_img = fit_image(gt_img, image_max_width, image_max_height)
        gt_x = left_x + (column_width - gt_img.width) // 2
        gt_y = image_y + (image_max_height - gt_img.height) // 2
        canvas.paste(gt_img, (gt_x, gt_y))
    else:
        draw.rectangle([left_x, image_y, left_x + column_width, image_y + image_max_height], outline="gray", width=2)
        draw.text((left_x + 20, image_y + 20), "GT image missing", fill="red", font=font)

    if pred_img is not None:
        pred_img = fit_image(pred_img, image_max_width, image_max_height)
        pred_x = right_x + (column_width - pred_img.width) // 2
        pred_y = image_y + (image_max_height - pred_img.height) // 2
        canvas.paste(pred_img, (pred_x, pred_y))
    else:
        draw.rectangle([right_x, image_y, right_x + column_width, image_y + image_max_height], outline="gray", width=2)
        draw.text((right_x + 20, image_y + 20), "Pred image missing", fill="red", font=font)

    return canvas


def export_preview_pdf(results, pdf_path: Path):
    pages = []
    for result in results:
        for pair in result.get("pairs", []):
            pages.append(preview_pair_to_page(result["name"], pair))
    if not pages:
        print("[chart] no pairs for pdf export")
        return

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    first, rest = pages[0], pages[1:]
    first.save(pdf_path, save_all=True, append_images=rest)
    print(f"[chart] saved preview pdf: {pdf_path}")


def strip_preview_images(results):
    cleaned_results = []
    for result in results:
        cleaned_pairs = []
        for pair in result.get("pairs", []):
            cleaned_pair = dict(pair)
            cleaned_pair.pop("gt_image_b64", None)
            cleaned_pair.pop("pred_image_b64", None)
            cleaned_pairs.append(cleaned_pair)
        cleaned_result = dict(result)
        cleaned_result["pairs"] = cleaned_pairs
        cleaned_results.append(cleaned_result)
    return cleaned_results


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


def strip_chart_results_for_output(results):
    page_keys = ("name", "page_status", "gt_chart_count", "pred_chart_count", "pair_count")
    pair_keys = ("pair_index", "status", "score", "overall_score", "vrf_a", "metric_raw_response")
    cleaned_results = []
    for result in results:
        cleaned_result = {key: result.get(key) for key in page_keys if key in result}
        cleaned_pairs = []
        for pair in result.get("pairs", []):
            cleaned_pair = {key: pair.get(key) for key in pair_keys if key in pair}
            cleaned_pairs.append(cleaned_pair)
        cleaned_result["pairs"] = cleaned_pairs
        cleaned_results.append(cleaned_result)
    return cleaned_results


def fallback_score_payload(notes: str):
    return {
        "metrics": {},
        "summary": {
            "overall_score": 1,
            "notes": notes,
        },
    }


def evaluate_chart_pair(metric_model: str, gt_image: Path, pred_image: Path):
    user_content = [
        {"type": "text", "text": "GT chart image"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{file_to_base64(gt_image)}"}},
        {"type": "text", "text": "Pred chart image"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{file_to_base64(pred_image)}"}},
    ]
    score, raw_response = request_metric_json(metric_model, SYSTEM_PROMPT, user_content)
    score = attach_computed_overall_score(score)
    return {
        "score": score,
        "raw_response": raw_response,
        "vrf_a": compute_vrf_a(score, VRF_A_METRICS, VRF_A_MIN_SCORE, VRF_A_MAX_SCORE),
    }


def evaluate_one(metric_model: str, model: str, name: str, output_root: Path):
    gt_dir = gt_mineru_dir(name)
    pred_dir = pred_mineru_dir(model, name, output_root=output_root)
    gt_items = load_content_list(gt_dir)
    if gt_items is None:
        raise FileNotFoundError(f"missing gt mineru result: {name}")

    gt_charts = ordered_items(gt_items, "image")
    pred_items = load_content_list(pred_dir)
    if pred_items is None:
        pair_results = []
        for index, gt_item in enumerate(gt_charts):
            gt_image = resolve_mineru_image(gt_dir, gt_item)
            pair = {
                "pair_index": index,
                "status": "missing_pred_mineru",
                "matching_strategy": "fallback_all_ones",
                "gt_image_b64": preview_image_b64(gt_image),
                "pred_image_b64": None,
                "gt_meta": chart_meta(gt_item),
                "pred_meta": None,
            }
            if not PREVIEW_ONLY:
                pair["score"] = fallback_score_payload("missing pred mineru; page assigned score 1 for this chart")
                pair["overall_score"] = 1.0
                pair["vrf_a"] = 0.0
            pair_results.append(pair)
        return {
            "name": name,
            "page_status": "missing_pred_mineru",
            "gt_chart_count": len(gt_charts),
            "pred_chart_count": None,
            "pair_count": len(pair_results),
            "pairs": pair_results,
        }

    pred_charts = ordered_items(pred_items, "image")
    matches, matching_strategy = match_chart_items(gt_charts, pred_charts)
    match_by_gt = {gt_idx: (pred_idx, similarity) for gt_idx, pred_idx, similarity in matches}
    used_pred = {pred_idx for _, pred_idx, _ in matches}
    pair_results = []

    for gt_idx, gt_item in enumerate(gt_charts):
        pair_index = len(pair_results)
        gt_image = resolve_mineru_image(gt_dir, gt_item)
        if gt_idx not in match_by_gt:
            pair = {
                "pair_index": pair_index,
                "status": "missing_pred_match",
                "matching_strategy": matching_strategy,
                "gt_image_b64": preview_image_b64(gt_image),
                "pred_image_b64": None,
                "gt_meta": chart_meta(gt_item),
                "pred_meta": None,
            }
            if not PREVIEW_ONLY:
                pair["score"] = fallback_score_payload("no matched pred chart; assigned score 1")
                pair["overall_score"] = 1.0
                pair["vrf_a"] = 0.0
            pair_results.append(pair)
            continue

        pred_idx, similarity = match_by_gt[gt_idx]
        pred_item = pred_charts[pred_idx]
        pred_image = resolve_mineru_image(pred_dir, pred_item)
        status = "paired" if gt_image is not None and pred_image is not None else "missing_matched_image"
        pair = {
            "pair_index": pair_index,
            "status": status,
            "matching_strategy": matching_strategy,
            "gt_image_b64": preview_image_b64(gt_image),
            "pred_image_b64": preview_image_b64(pred_image),
            "gt_meta": chart_meta(gt_item),
            "pred_meta": chart_meta(pred_item),
            "caption_similarity": similarity,
        }
        if not PREVIEW_ONLY:
            if status == "paired":
                metric_result = evaluate_chart_pair(metric_model, gt_image, pred_image)
                pair["score"] = metric_result["score"]
                pair["metric_raw_response"] = metric_result["raw_response"]
                pair["overall_score"] = extract_overall_score(metric_result["score"])
                pair["vrf_a"] = metric_result["vrf_a"]
                pair["status"] = "scored"
            else:
                pair["score"] = fallback_score_payload("matched pred mineru image missing; assigned score 1")
                pair["overall_score"] = 1.0
                pair["vrf_a"] = 0.0
        pair_results.append(pair)

    for pred_idx, pred_item in enumerate(pred_charts):
        if pred_idx in used_pred:
            continue
        pred_image = resolve_mineru_image(pred_dir, pred_item)
        pair = {
            "pair_index": len(pair_results),
            "status": "missing_gt_match",
            "matching_strategy": matching_strategy,
            "gt_image_b64": None,
            "pred_image_b64": preview_image_b64(pred_image),
            "gt_meta": None,
            "pred_meta": chart_meta(pred_item),
            "caption_similarity": None,
        }
        if not PREVIEW_ONLY:
            pair["score"] = fallback_score_payload("no matched gt chart; assigned score 1")
            pair["overall_score"] = 1.0
            pair["vrf_a"] = 0.0
        pair_results.append(pair)

    return {
        "name": name,
        "page_status": "scored" if gt_charts else "no_gt_chart",
        "gt_chart_count": len(gt_charts),
        "pred_chart_count": len(pred_charts),
        "pair_count": len(pair_results),
        "pairs": pair_results,
    }


def evaluate_dataset(metric_model: str, model: str, names, output_root: Path, max_workers: int):
    result_map = {}
    errors = []
    total = len(names)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(evaluate_one, metric_model, model, name, output_root): name
            for name in names
        }
        for future in as_completed(future_map):
            name = future_map[future]
            completed += 1
            try:
                result_map[name] = future.result()
                print(f"[OK][chart] {completed}/{total} | {name}")
            except Exception as exc:
                errors.append(
                    {
                        "name": name,
                        "error": str(exc),
                        "metric_raw_response": getattr(exc, "raw_response", None),
                    }
                )
                print(f"[ERR][chart] {completed}/{total} | {name}: {exc}")
    results = [result_map[name] for name in names if name in result_map]
    return results, errors


def build_summary(results, names, expected_gt_chart_count: int):
    if not PREVIEW_ONLY:
        all_scores = []
        existing_pred_mineru_scores = []
        matched_scores = []
        all_gt_vrf_a = []

        for page in results:
            page_scores = [item.get("overall_score") for item in page.get("pairs", []) if item.get("overall_score") is not None]
            gt_chart_count = page.get("gt_chart_count", 0) or 0
            all_gt_vrf_a.extend(
                float(item.get("vrf_a") or 0.0)
                for item in page.get("pairs", [])[:gt_chart_count]
            )
            all_scores.extend(page_scores)
            if page.get("page_status") != "missing_pred_mineru":
                existing_pred_mineru_scores.extend(page_scores)
            matched_scores.extend(
                item.get("overall_score")
                for item in page.get("pairs", [])
                if item.get("status") == "scored" and item.get("overall_score") is not None
            )

        return {
            "mode": "score",
            "requested_page_count": len(names),
            "result_page_count": len(results),
            "total_gt_chart_count": expected_gt_chart_count,
            "missing_pred_mineru_page_count": sum(1 for page in results if page.get("page_status") == "missing_pred_mineru"),
            "matched_chart_count": sum(
                1
                for page in results
                for item in page.get("pairs", [])
                if item.get("status") == "scored"
            ),
            "fallback_chart_count": sum(
                1
                for page in results
                for item in page.get("pairs", [])
                if item.get("status") != "scored"
            ),
            "average_score_all_gt_charts": sum(all_scores) / len(all_scores) if all_scores else None,
            "average_score_existing_pred_mineru_pages_only": (
                sum(existing_pred_mineru_scores) / len(existing_pred_mineru_scores)
                if existing_pred_mineru_scores else None
            ),
            "average_score_matched_pairs_only": sum(matched_scores) / len(matched_scores) if matched_scores else None,
            "vrf_a": (
                sum(all_gt_vrf_a) / expected_gt_chart_count
                if expected_gt_chart_count
                else None
            ),
        }

    return {
        "mode": "preview",
        "requested_page_count": len(names),
        "result_page_count": len(results),
        "total_gt_chart_count": expected_gt_chart_count,
        "total_pred_chart_count": sum((page.get("pred_chart_count") or 0) for page in results),
        "missing_pred_mineru_page_count": sum(1 for page in results if page.get("page_status") == "missing_pred_mineru"),
        "paired_chart_count": sum(
            1
            for page in results
            for item in page.get("pairs", [])
            if item.get("status") == "paired"
        ),
        "missing_pred_pair_count": sum(
            1
            for page in results
            for item in page.get("pairs", [])
            if item.get("status") in {"missing_pred_mineru", "missing_pred_match", "missing_matched_image"}
        ),
        "missing_gt_pair_count": sum(
            1
            for page in results
            for item in page.get("pairs", [])
            if item.get("status") == "missing_gt_match"
        ),
    }


def run_for_model(model: str, names):
    output_dir = output_dir_for_metric(model, output_root=OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "preview" if PREVIEW_ONLY else "score"
    print(f"[chart] start {mode} | model={model} | pages={len(names)} | workers={MAX_WORKERS}")
    results, errors = evaluate_dataset(METRIC_MODEL, model, names, OUTPUT_DIR, MAX_WORKERS)
    expected_gt_chart_count = 0
    for name in names:
        gt_items = load_content_list(gt_mineru_dir(name))
        if gt_items is not None:
            expected_gt_chart_count += len(ordered_items(gt_items, "image"))
    summary = build_summary(results, names, expected_gt_chart_count)

    metric_model_tag = sanitize_filename_component(METRIC_MODEL)
    if PREVIEW_ONLY:
        output = output_dir / f"LLM_gpt_chart_pairs_{metric_model_tag}.json"
        pdf_output = output_dir / f"LLM_gpt_chart_pairs_{metric_model_tag}.pdf"
    else:
        output = output_dir / f"LLM_gpt_chart_{metric_model_tag}.json"
        pdf_output = output_dir / f"LLM_gpt_chart_pairs_{metric_model_tag}.pdf"
    payload = {
        "model": model,
        "metric_model": METRIC_MODEL,
        "paths": {
            "gt_mineru_root": str(gt_mineru_dir("")),
            "pred_mineru_root": str(pred_mineru_dir(model, "", output_root=OUTPUT_DIR)),
        },
        "summary": summary,
        "requested_page_count": len(names),
        "results": sanitize_for_output(strip_chart_results_for_output(results)),
        "errors": sanitize_for_output(errors),
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    if PREVIEW_ONLY:
        export_preview_pdf(results, pdf_output)
    print(f"[chart] saved: {output}")


def main():
    names = load_data_keys()
    names = select_names(names, NAME, LIMIT)
    models = [str(model).strip() for model in MODELS if str(model).strip()]
    if not models:
        raise ValueError("No models configured. Please set MODELS at the top of GPT_Chart.py")

    print(f"[chart] requested_pages={len(names)}, models={len(models)}")
    for model in models:
        try:
            run_for_model(model, names)
        except Exception as exc:
            print(f"[chart] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
