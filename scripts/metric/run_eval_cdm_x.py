import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..evaluate.project_paths import CADP_DATA_JSON, OUTPUT_DIR
from .cdm_metric import CDM
from .matching_utils import optimal_row_matching


MULTILINE_EQ_ENVS = (
    "align",
    "align*",
    "aligned",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "flalign",
    "flalign*",
    "eqnarray",
    "eqnarray*",
    "split",
)

MULTILINE_ENV_PATTERN = re.compile(
    r"^\s*\\begin\{(?P<env>[A-Za-z*]+)\}(?P<body>[\s\S]*?)\\end\{(?P=env)\}\s*$",
    re.IGNORECASE,
)
LINE_BREAK_PATTERN = re.compile(r"\\\\(?:\[[^\]]*\])?\*?")
LABEL_PATTERN = re.compile(r"\\label\{[^{}]*\}")
TAG_PATTERN = re.compile(r"\\tag\*?\{[^{}]*\}")
DISPLAYMATH_WRAPPER_PATTERN = re.compile(
    r"^\s*\\begin\{(?P<env>equation\*?|displaymath)\}(?P<body>[\s\S]*?)\\end\{(?P=env)\}\s*$",
    re.IGNORECASE,
)
BRACKET_DISPLAY_PATTERN = re.compile(r"^\s*\\\[(?P<body>[\s\S]*?)\\\]\s*$", re.IGNORECASE)
DOLLAR_DISPLAY_PATTERN = re.compile(r"^\s*\$\$(?P<body>[\s\S]*?)\$\$\s*$", re.IGNORECASE)
SINGLE_DOLLAR_WRAPPER_PATTERN = re.compile(r"^\s*\$(?P<body>[\s\S]*?)\$\s*$", re.IGNORECASE)


def load_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_latex_ok_keys(model_dir: Path) -> set[str]:
    exec_path = model_dir / "exec_rate.json"
    if not exec_path.exists():
        return set()

    try:
        payload = json.loads(exec_path.read_text(encoding="utf-8"))
    except Exception:
        return set()

    if not isinstance(payload, dict):
        return set()

    records = payload.get("records", {})
    if not isinstance(records, dict):
        return set()

    return {
        str(key)
        for key, value in records.items()
        if isinstance(value, dict) and value.get("latex_ok") is True
    }


def to_list_of_str(value):
    if value is None:
        return []
    if isinstance(value, list):
        return ["" if item is None else str(item) for item in value]
    if isinstance(value, str):
        return [value]
    return []


def get_list_field(item, key: str):
    if not isinstance(item, dict):
        return []
    return to_list_of_str(item.get(key))


def safe_id(text: str):
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", text).strip("_") or "sample"


def _clean_multiline_equation_line(line: str) -> str:
    cleaned = line or ""
    cleaned = LABEL_PATTERN.sub(" ", cleaned)
    cleaned = TAG_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.replace(r"\nonumber", " ")
    cleaned = cleaned.replace(r"\notag", " ")
    cleaned = cleaned.replace("&", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _consume_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _extract_group(text: str, index: int, opener: str, closer: str):
    index = _consume_space(text, index)
    if index >= len(text) or text[index] != opener:
        return None, index

    depth = 0
    start = index + 1
    i = index
    while i < len(text):
        ch = text[i]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return None, index


def _unwrap_top_level_layout_wrapper(text: str) -> str | None:
    stripped = (text or "").strip()
    if not stripped.startswith("\\"):
        return None

    wrapper_specs = (
        ("resizebox*", "resizebox"),
        ("resizebox", "resizebox"),
        ("scalebox", "scalebox"),
        ("reflectbox", "reflectbox"),
        ("rotatebox", "rotatebox"),
    )

    for literal, kind in wrapper_specs:
        prefix = "\\" + literal
        if not stripped.startswith(prefix):
            continue

        idx = len(prefix)
        body = None

        if kind == "resizebox":
            _, idx = _extract_group(stripped, idx, "{", "}")
            if idx <= len(prefix):
                continue
            _, idx = _extract_group(stripped, idx, "{", "}")
            if idx <= len(prefix):
                continue
            body, idx = _extract_group(stripped, idx, "{", "}")
        elif kind == "scalebox":
            _, idx = _extract_group(stripped, idx, "{", "}")
            if idx <= len(prefix):
                continue
            optional_arg, next_idx = _extract_group(stripped, idx, "[", "]")
            if optional_arg is not None:
                idx = next_idx
            body, idx = _extract_group(stripped, idx, "{", "}")
        elif kind == "reflectbox":
            body, idx = _extract_group(stripped, idx, "{", "}")
        elif kind == "rotatebox":
            optional_arg, next_idx = _extract_group(stripped, idx, "[", "]")
            if optional_arg is not None:
                idx = next_idx
            _, idx = _extract_group(stripped, idx, "{", "}")
            if idx <= len(prefix):
                continue
            body, idx = _extract_group(stripped, idx, "{", "}")

        if body is None:
            continue

        idx = _consume_space(stripped, idx)
        if idx != len(stripped):
            continue
        return body.strip()

    return None


def _strip_formula_layout_wrappers(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    while True:
        unwrapped = _unwrap_top_level_layout_wrapper(cleaned)
        if not unwrapped or unwrapped == cleaned:
            return cleaned
        cleaned = unwrapped.strip()


def _strip_display_wrappers(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    while True:
        wrapped = DISPLAYMATH_WRAPPER_PATTERN.match(cleaned)
        if wrapped:
            cleaned = (wrapped.group("body") or "").strip()
            continue

        bracket = BRACKET_DISPLAY_PATTERN.match(cleaned)
        if bracket:
            cleaned = (bracket.group("body") or "").strip()
            continue

        dollars = DOLLAR_DISPLAY_PATTERN.match(cleaned)
        if dollars:
            cleaned = (dollars.group("body") or "").strip()
            continue

        single_dollar = SINGLE_DOLLAR_WRAPPER_PATTERN.match(cleaned)
        if single_dollar:
            cleaned = (single_dollar.group("body") or "").strip()
            continue

        break

    return cleaned


def _strip_formula_wrappers(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    while True:
        previous = cleaned
        cleaned = _strip_display_wrappers(cleaned)
        cleaned = LABEL_PATTERN.sub(" ", cleaned)
        cleaned = TAG_PATTERN.sub(" ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        cleaned = _strip_formula_layout_wrappers(cleaned)
        cleaned = _strip_display_wrappers(cleaned)
        if cleaned == previous:
            return cleaned


def _clean_single_formula(formula: str) -> str:
    cleaned = _strip_formula_wrappers(formula)
    cleaned = LABEL_PATTERN.sub(" ", cleaned)
    cleaned = TAG_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.replace(r"\nonumber", " ")
    cleaned = cleaned.replace(r"\notag", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_multiline_body_from_text(text: str):
    text = _strip_formula_wrappers(text)

    direct = MULTILINE_ENV_PATTERN.match(text)
    if direct:
        env = (direct.group("env") or "").strip().lower()
        if env in MULTILINE_EQ_ENVS:
            return direct.group("body") or ""

    wrapped = DISPLAYMATH_WRAPPER_PATTERN.match(text)
    if wrapped:
        inner = (wrapped.group("body") or "").strip()
        nested = MULTILINE_ENV_PATTERN.match(inner)
        if nested:
            env = (nested.group("env") or "").strip().lower()
            if env in MULTILINE_EQ_ENVS:
                return nested.group("body") or ""

    bracket = BRACKET_DISPLAY_PATTERN.match(text)
    if bracket:
        inner = (bracket.group("body") or "").strip()
        nested = MULTILINE_ENV_PATTERN.match(inner)
        if nested:
            env = (nested.group("env") or "").strip().lower()
            if env in MULTILINE_EQ_ENVS:
                return nested.group("body") or ""

    dollars = DOLLAR_DISPLAY_PATTERN.match(text)
    if dollars:
        inner = (dollars.group("body") or "").strip()
        nested = MULTILINE_ENV_PATTERN.match(inner)
        if nested:
            env = (nested.group("env") or "").strip().lower()
            if env in MULTILINE_EQ_ENVS:
                return nested.group("body") or ""

    return None


def expand_formula_item(formula: str):
    if not isinstance(formula, str):
        return []

    text = formula.strip()
    if not text:
        return []

    multiline_body = _extract_multiline_body_from_text(text)
    if multiline_body is None:
        cleaned = _clean_single_formula(text)
        return [cleaned] if cleaned else []

    parts = [part for part in LINE_BREAK_PATTERN.split(multiline_body)]
    expanded = []
    for part in parts:
        line = _clean_multiline_equation_line(part)
        if line:
            expanded.append(line)
    return expanded or [text]


def expand_formula_list(values):
    expanded = []
    for value in values or []:
        expanded.extend(expand_formula_item(value))
    return expanded


def build_samples_from_split_json(gt_data, pred_data):
    if not isinstance(gt_data, dict) or not isinstance(pred_data, dict):
        raise TypeError("When using split-json input, both files must be dict.")

    samples = []
    sample_ids = sorted(set(gt_data.keys()) | set(pred_data.keys()))
    for sample_id in sample_ids:
        pred_item = pred_data.get(sample_id, {})
        gt_item = gt_data.get(sample_id, {})
        gt_list = get_list_field(gt_item, "equation")
        pred_list = get_list_field(pred_item, "equation")
        samples.append(
            {
                "sample_id": str(sample_id),
                "gt_list": gt_list,
                "pred_list": pred_list,
            }
        )
    return samples


def avg(values):
    if not values:
        return None
    return sum(values) / len(values)


def get_model_dir(model: str, output_root: Path) -> Path:
    return Path(output_root) / str(model)


def evaluate_formula_pair(task):
    work_dir, sample_prefix, gt_idx, pred_idx, gt_formula, pred_formula = task
    if not str(pred_formula or "").strip():
        return gt_idx, pred_idx, 0.0, 0.0, 0.0

    evaluator = CDM(output_root=str(work_dir))
    img_id = f"{sample_prefix}_g{gt_idx}_p{pred_idx}"
    score = evaluator.evaluate(gt_formula, pred_formula, img_id)
    return (
        gt_idx,
        pred_idx,
        float(score.get("recall", 0.0)),
        float(score.get("precision", 0.0)),
        float(score.get("F1_score", 0.0)),
    )


def evaluate_formula_pairs(gt_list, pred_list, sample_prefix: str, work_dir: Path, max_workers: int):
    score_matrix = [[0.0 for _ in pred_list] for _ in gt_list]
    pair_score_cache = {}
    tasks = [
        (work_dir, sample_prefix, gt_idx, pred_idx, gt_formula, pred_formula)
        for gt_idx, gt_formula in enumerate(gt_list)
        for pred_idx, pred_formula in enumerate(pred_list)
    ]

    if not tasks:
        return pair_score_cache, score_matrix

    worker_count = max(1, min(max_workers, len(tasks)))
    if worker_count == 1:
        results = map(evaluate_formula_pair, tasks)
        for gt_idx, pred_idx, recall, precision, f1_score in results:
            pair_score_cache[(gt_idx, pred_idx)] = (recall, precision, f1_score)
            score_matrix[gt_idx][pred_idx] = f1_score
        return pair_score_cache, score_matrix

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for gt_idx, pred_idx, recall, precision, f1_score in executor.map(
            evaluate_formula_pair,
            tasks,
        ):
            pair_score_cache[(gt_idx, pred_idx)] = (recall, precision, f1_score)
            score_matrix[gt_idx][pred_idx] = f1_score

    return pair_score_cache, score_matrix


def summarize_from_item_results(item_results, sample_ids):
    all_recall = []
    all_precision = []
    all_f1 = []
    evaluated_samples = 0
    skipped_samples = 0

    for sample_id in sample_ids:
        item = item_results.get(sample_id, {})
        pair_count = int(item.get("pair_count", 0) or 0)
        if pair_count <= 0:
            skipped_samples += 1
            continue

        evaluated_samples += 1
        for pair in item.get("pairs", []):
            all_recall.append(float(pair.get("recall", 0.0)))
            all_precision.append(float(pair.get("precision", 0.0)))
            all_f1.append(float(pair.get("F1_score", 0.0)))

    return {
        "total_samples": len(sample_ids),
        "evaluated_samples": evaluated_samples,
        "skipped_samples": skipped_samples,
        "total_pairs": len(all_f1),
        "recall_avg": avg(all_recall),
        "precision_avg": avg(all_precision),
        "F1_score_avg": avg(all_f1),
    }


def evaluate_samples(
    samples,
    model: str,
    model_dir: Path,
    out_path: Path,
    work_dir: Path,
    max_pairs_per_sample: int,
    workers: int,
    keep_work_dir: bool,
    extra_payload: dict | None = None,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    item_results = {}
    total_samples = len(samples)
    started = time.perf_counter()
    print(
        f"[runeval_cdm:{model}] start. total_samples={total_samples}, "
        f"workers={max(1, workers)}"
    )

    for sample_idx, sample in enumerate(samples, start=1):
        sample_id = sample["sample_id"]
        gt_raw_list = sample["gt_list"] or []
        pred_raw_list = sample["pred_list"] or []
        gt_list = expand_formula_list(gt_raw_list)
        pred_list = expand_formula_list(pred_raw_list)
        pair_count = len(gt_list)
        if max_pairs_per_sample > 0:
            pair_count = min(pair_count, max_pairs_per_sample)
            gt_list = gt_list[:pair_count]

        if pair_count <= 0:
            item_results[sample_id] = {
                "gt_count_raw": len(gt_raw_list),
                "pred_count_raw": len(pred_raw_list),
                "gt_count": len(gt_list),
                "pred_count": len(pred_list),
                "pair_count": 0,
                "avg_recall": None,
                "avg_precision": None,
                "avg_f1": None,
                "pairs": [],
            }
            continue

        pairs = []
        sample_recall = []
        sample_precision = []
        sample_f1 = []
        sample_prefix = safe_id(sample_id)

        pair_score_cache, score_matrix = evaluate_formula_pairs(
            gt_list=gt_list,
            pred_list=pred_list,
            sample_prefix=sample_prefix,
            work_dir=work_dir,
            max_workers=workers,
        )

        match_by_gt = {}
        if score_matrix and pred_list:
            for gt_idx, pred_idx, _ in optimal_row_matching(score_matrix):
                match_by_gt[gt_idx] = pred_idx

        for gt_idx in range(pair_count):
            pred_idx = match_by_gt.get(gt_idx)
            if pred_idx is None:
                recall = 0.0
                precision = 0.0
                f1_score = 0.0
                missing_pred = True
            else:
                recall, precision, f1_score = pair_score_cache[(gt_idx, pred_idx)]
                missing_pred = False

            sample_recall.append(recall)
            sample_precision.append(precision)
            sample_f1.append(f1_score)

            pairs.append(
                {
                    "gt_index": gt_idx,
                    "pred_index": pred_idx,
                    "recall": recall,
                    "precision": precision,
                    "F1_score": f1_score,
                    "missing_pred": missing_pred,
                }
            )

        item_results[sample_id] = {
            "gt_count_raw": len(gt_raw_list),
            "pred_count_raw": len(pred_raw_list),
            "gt_count": len(gt_list),
            "pred_count": len(pred_list),
            "pair_count": pair_count,
            "matched_pair_count": len(match_by_gt),
            "avg_recall": avg(sample_recall),
            "avg_precision": avg(sample_precision),
            "avg_f1": avg(sample_f1),
            "pairs": pairs,
        }

        if sample_idx % 20 == 0 or sample_idx == total_samples:
            elapsed = time.perf_counter() - started
            print(
                f"[runeval_cdm:{model}] progress {sample_idx}/{total_samples} "
                f"({sample_idx/total_samples*100:.1f}%), elapsed={elapsed:.1f}s"
            )

    sample_ids_all = [sample["sample_id"] for sample in samples]
    summary_all = summarize_from_item_results(item_results, sample_ids_all)

    latex_ok_keys = load_latex_ok_keys(model_dir)
    sample_ids_latex_ok = [sample_id for sample_id in sample_ids_all if sample_id in latex_ok_keys]
    summary_latex_ok = summarize_from_item_results(item_results, sample_ids_latex_ok)

    output = {
        "model": model,
        "summary": summary_all,
        "summary_latex_ok": summary_latex_ok,
        "summaries": {
            "all_data": summary_all,
            "latex_ok": summary_latex_ok,
        },
        "samples": item_results,
        "samples_latex_ok": {k: item_results[k] for k in sample_ids_latex_ok if k in item_results},
        "dataset_counts": {
            "all_samples": len(sample_ids_all),
            "latex_ok_samples": len(sample_ids_latex_ok),
        },
    }
    if extra_payload:
        output.update(extra_payload)

    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    if not keep_work_dir and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    elapsed = time.perf_counter() - started
    print(
        f"[runeval_cdm:{model}] done. all_samples={summary_all['total_samples']}, "
        f"all_pairs={summary_all['total_pairs']}, "
        f"latex_ok_samples={summary_latex_ok['total_samples']}, "
        f"latex_ok_pairs={summary_latex_ok['total_pairs']}, "
        f"elapsed={elapsed:.1f}s, saved={out_path}"
    )
    return output


# Set the models you want to evaluate.
MODELS = []

# Optional tuning shared with runevalcdm.py
MAX_PAIRS_PER_SAMPLE = 0
MAX_WORKERS = 12
KEEP_WORK_DIR = False

DATA_PATH = Path(CADP_DATA_JSON)


def load_data_keys(data_path: Path) -> list[str]:
    payload = load_json(data_path)
    if not isinstance(payload, dict):
        raise TypeError(f"Data file should be dict, got {type(payload)}")
    return list(payload.keys())


def build_data_samples(data_path: Path, pred_element_path: Path):
    gt_data = load_json(data_path)
    if not isinstance(gt_data, dict):
        raise TypeError(f"Data file should be dict, got {type(gt_data)}")

    if pred_element_path.exists():
        pred_full = load_json(pred_element_path)
        if not isinstance(pred_full, dict):
            raise TypeError(f"Pred element file should be dict, got {type(pred_full)}")
    else:
        pred_full = {}

    data_keys = list(gt_data.keys())
    pred_data = {key: pred_full.get(key, {}) for key in data_keys}
    samples = build_samples_from_split_json(gt_data, pred_data)
    return data_keys, samples, pred_element_path.exists()


def run_for_model(model: str, data_path: Path):
    model = str(model or "").strip()
    if not model:
        print("[run_eval_cdm_x] skip empty model")
        return

    model_dir = get_model_dir(model, output_root=OUTPUT_DIR)
    pred_element_path = model_dir / "element.json"
    data_keys, samples, has_pred_element = build_data_samples(data_path, pred_element_path)

    out_path = model_dir / "score_cdm.json"
    work_dir = model_dir / "cdm_work"
    extra_payload = {
        "data_path": str(data_path),
        "paths": {
            "data": str(data_path),
            "pred_element": str(pred_element_path),
        },
        "dataset_counts": {
            "requested_samples": len(data_keys),
            "missing_pred_element_source": int(not has_pred_element),
        },
    }

    evaluate_samples(
        samples=samples,
        model=model,
        model_dir=model_dir,
        out_path=out_path,
        work_dir=work_dir,
        max_pairs_per_sample=MAX_PAIRS_PER_SAMPLE,
        workers=MAX_WORKERS,
        keep_work_dir=KEEP_WORK_DIR,
        extra_payload=extra_payload,
    )


def main():
    data_keys = load_data_keys(DATA_PATH)
    print(
        f"[run_eval_cdm_x] data_path={DATA_PATH}, keys={len(data_keys)}"
    )

    models = [str(model).strip() for model in MODELS if str(model).strip()]
    if not models:
        raise ValueError("No models configured. Please set MODELS at the top of run_eval_cdm_x.py")

    for model in models:
        try:
            run_for_model(model, DATA_PATH)
        except Exception as exc:
            print(f"[run_eval_cdm_x] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
