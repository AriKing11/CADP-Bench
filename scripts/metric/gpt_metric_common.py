import base64
import json
import math
import re
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path

from ..evaluate.project_paths import CADP_DATA_JSON, IMG_DATA_DIR, OUTPUT_DIR, PDF_MINERU_DIR

DEFAULT_DPI = 200

DEFAULT_MODEL = "gemini-3.1-pro"
DEFAULT_METRIC_MODEL = DEFAULT_MODEL

LATEX_COMMAND_RE = re.compile(r"\\[a-zA-Z]+(?:\[[^\]]*\])?(?:\{([^{}]*)\})?")
NON_WORD_RE = re.compile(r"[^a-z0-9]+")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_data_path() -> Path:
    return CADP_DATA_JSON


def load_data_payload():
    data_path = get_data_path()
    payload = load_json(data_path)
    if not isinstance(payload, dict):
        raise TypeError(f"Data file should be dict, got {type(payload)}")
    return data_path, payload


def load_data_keys() -> list[str]:
    _, payload = load_data_payload()
    return list(payload.keys())


def select_names(all_names, name=None, limit=None):
    if name:
        return [name]
    if limit is not None:
        return all_names[:limit]
    return all_names


def file_to_base64(path: Path) -> str:
    with path.open("rb") as handle:
        return base64.b64encode(handle.read()).decode("utf-8")


def pil_to_base64_png(img) -> str:
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def pdf_to_base64_pages(pdf_path: Path, dpi: int = DEFAULT_DPI):
    try:
        from pdf2image import convert_from_path
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "pdf2image is required for layout metric rendering. Please install pdf2image."
        ) from exc
    return [pil_to_base64_png(img) for img in convert_from_path(str(pdf_path), dpi=dpi)]


def find_content_list_json(folder: Path):
    if not folder.exists() or not folder.is_dir():
        return None
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() == ".json" and "content_list" in path.name.lower():
            return path
    return None


def load_content_list(folder: Path):
    json_path = find_content_list_json(folder)
    if json_path is None:
        return None
    return load_json(json_path)


def ordered_items(items, item_type: str):
    return [item for item in (items or []) if item.get("type") == item_type]


def resolve_mineru_image(folder: Path, item: dict):
    img_path = item.get("img_path")
    if not img_path:
        return None
    path = folder / img_path
    return path if path.exists() else None


def output_dir_for_metric(model: str | None = None, output_root: Path | None = None) -> Path:
    use_model = (model or DEFAULT_MODEL).strip()
    root = output_root or OUTPUT_DIR
    return root / use_model


def gt_image_path(name: str) -> Path:
    return IMG_DATA_DIR / f"{name}.png"


def pred_pdf_path(model: str, name: str, output_root: Path | None = None) -> Path:
    return output_dir_for_metric(model, output_root=output_root) / "output_pdf" / f"{name}.pdf"


def gt_mineru_dir(name: str) -> Path:
    return PDF_MINERU_DIR / name


def pred_mineru_dir(model: str, name: str, output_root: Path | None = None) -> Path:
    return output_dir_for_metric(model, output_root=output_root) / "mineru" / name


def exec_rate_path(model: str, output_root: Path | None = None) -> Path:
    return output_dir_for_metric(model, output_root=output_root) / "exec_rate.json"


def load_exec_rate_records(model: str, output_root: Path | None = None) -> dict:
    path = exec_rate_path(model, output_root=output_root)
    if not path.exists():
        return {}
    payload = load_json(path)
    records = payload.get("records", {}) if isinstance(payload, dict) else {}
    return records if isinstance(records, dict) else {}


def build_messages(system_prompt: str, user_content):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def escape_invalid_json_backslashes(text: str) -> str:
    valid_escapes = {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}
    result = []
    i = 0
    length = len(text)

    while i < length:
        ch = text[i]
        if ch != "\\":
            result.append(ch)
            i += 1
            continue

        if i + 1 >= length:
            result.append("\\\\")
            i += 1
            continue

        nxt = text[i + 1]
        if nxt in valid_escapes:
            result.append("\\")
            result.append(nxt)
            i += 2
            continue

        result.append("\\\\")
        result.append(nxt)
        i += 2

    return "".join(result)


def parse_json_content(content: str):
    content = content.strip()
    if content.startswith("```"):
        parts = content.split("```")
        for part in parts:
            part = part.strip()
            if not part or part == "json":
                continue
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return json.loads(part)
            except json.JSONDecodeError as exc:
                if "Invalid \\escape" not in str(exc):
                    raise
                return json.loads(escape_invalid_json_backslashes(part))
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        if "Invalid \\escape" not in str(exc):
            raise
        return json.loads(escape_invalid_json_backslashes(content))


def call_json_metric(client, model_name: str, system_prompt: str, user_content):
    response = client.chat.completions.create(
        model=model_name,
        messages=build_messages(system_prompt, user_content),
    )
    content = response.choices[0].message.content
    return parse_json_content(content)


def safe_mean(values) -> float | None:
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def sanitize_filename_component(value: str) -> str:
    text = str(value or "").strip()
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", "_", text)
    return text or "unknown"


def compute_overall_score_from_metrics(payload) -> float | None:
    if not isinstance(payload, dict):
        return None
    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict):
        return None

    scores = []
    for metric_payload in metrics.values():
        if not isinstance(metric_payload, dict):
            continue
        score = metric_payload.get("score")
        try:
            scores.append(float(score))
        except (TypeError, ValueError):
            continue

    if not scores:
        return None
    return sum(scores) / len(scores)


def attach_computed_overall_score(payload):
    if not isinstance(payload, dict):
        return payload

    overall_score = compute_overall_score_from_metrics(payload)
    if overall_score is None:
        return payload

    summary = payload.get("summary")
    if not isinstance(summary, dict):
        summary = {}
        payload["summary"] = summary
    summary["overall_score"] = overall_score
    return payload


def extract_overall_score(payload) -> float | None:
    computed_score = compute_overall_score_from_metrics(payload)
    if computed_score is not None:
        return computed_score
    if not isinstance(payload, dict):
        return None
    summary = payload.get("summary", {})
    if not isinstance(summary, dict):
        return None
    score = summary.get("overall_score")
    try:
        return float(score)
    except (TypeError, ValueError):
        return None


def extract_expected_metric_scores(
    payload,
    metric_names,
    minimum_score: float,
    maximum_score: float,
) -> list[float] | None:
    """Return validated scores for every expected metric, or None if invalid."""
    if maximum_score <= minimum_score or not isinstance(payload, dict):
        return None

    metric_names = tuple(metric_names)
    if not metric_names:
        return None

    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return None

    scores = []
    for metric_name in metric_names:
        metric_payload = metrics.get(metric_name)
        if not isinstance(metric_payload, dict):
            return None
        raw_score = metric_payload.get("score")
        if isinstance(raw_score, bool):
            return None
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score) or score < minimum_score or score > maximum_score:
            return None
        scores.append(score)

    return scores


def compute_vrf_s(
    payload,
    metric_names,
    minimum_score: float,
    maximum_score: float,
) -> float:
    """Strict VRF: 100 only when every required dimension is at full marks."""
    scores = extract_expected_metric_scores(
        payload,
        metric_names,
        minimum_score,
        maximum_score,
    )
    if scores is None:
        return 0.0
    return 100.0 if all(math.isclose(score, maximum_score) for score in scores) else 0.0


def compute_vrf_a(
    payload,
    metric_names,
    minimum_score: float,
    maximum_score: float,
) -> float:
    """Average VRF normalized from the source rubric to a 0-100 scale."""
    scores = extract_expected_metric_scores(
        payload,
        metric_names,
        minimum_score,
        maximum_score,
    )
    if scores is None:
        return 0.0

    average_score = sum(scores) / len(scores)
    normalized = 100.0 * (average_score - minimum_score) / (maximum_score - minimum_score)
    return max(0.0, min(100.0, normalized))


def flatten_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(str(item) for item in value if item is not None)
    if value is None:
        return ""
    return str(value)


def strip_latex_commands(text: str) -> str:
    current = text
    previous = None
    while current != previous:
        previous = current
        current = LATEX_COMMAND_RE.sub(lambda match: match.group(1) or " ", current)
    return current


def normalize_caption_text(value) -> str:
    text = flatten_text(value)
    text = strip_latex_commands(text)
    text = text.lower()
    text = text.replace("\\", " ")
    text = re.sub(r"\b(?:figure|fig|image|chart|plot)\s*[\.:]?\s*\d+[a-z]?\b", " ", text)
    text = re.sub(r"\b(?:figure|fig|image|chart|plot)\b", " ", text)
    text = NON_WORD_RE.sub(" ", text)
    return " ".join(text.split())


def caption_similarity(a, b) -> float:
    norm_a = normalize_caption_text(a)
    norm_b = normalize_caption_text(b)
    if not norm_a and not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    if not norm_a or not norm_b:
        return 0.0

    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    if not tokens_a or not tokens_b:
        token_overlap = 0.0
    else:
        token_overlap = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    return 0.65 * seq_ratio + 0.35 * token_overlap
