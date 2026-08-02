import json
import time
from pathlib import Path

from ..evaluate.project_paths import CADP_DATA_JSON, CADP_DIR, OUTPUT_DIR
from .algorithm_metric import score_algorithm_pair
from .matching_utils import optimal_row_matching
from .table_metric import TEDS


_teds = TEDS(structure_only=False)
_teds_s = TEDS(structure_only=True)


def load_dict(path):
    with path.open("r", encoding="utf-8") as handle:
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


def teds_score(gt_html: str, pred_html: str, scorer: TEDS) -> float:
    return float(scorer.evaluate(pred_html, gt_html))


def optimal_teds_with_missing(gt_tables: list[str], pred_tables: list[str], scorer: TEDS):
    gt_count = len(gt_tables)
    if gt_count == 0:
        return None
    if not pred_tables:
        return 0.0

    score_matrix = []
    for gt_html in gt_tables:
        row = []
        for pred_html in pred_tables:
            if gt_html and pred_html:
                try:
                    row.append(teds_score(gt_html, pred_html, scorer))
                except Exception:
                    row.append(0.0)
            else:
                row.append(0.0)
        score_matrix.append(row)

    matches = optimal_row_matching(score_matrix)
    total = sum(score for _, _, score in matches)
    return total / float(gt_count)


def average_metric(scores_by_page: dict, metric_name: str):
    values = [
        page_scores[metric_name]
        for page_scores in scores_by_page.values()
        if metric_name in page_scores
    ]
    if not values:
        return None, 0
    return sum(values) / len(values), len(values)


def build_table_summary(scores_by_page: dict, missed: int):
    summary = {
        "matched_pages": len(scores_by_page),
        "miss_in_gt": missed,
        "table": {},
    }

    for metric in ("TEDS", "TEDS_S"):
        avg, count = average_metric(scores_by_page, metric)
        summary["table"][metric] = {"avg": avg, "count": count}

    return summary


def to_list_of_str(value):
    if value is None:
        return []
    if isinstance(value, list):
        return ["" if x is None else str(x) for x in value]
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return []


def extract_tables(item):
    source = item
    if isinstance(item, dict):
        if "tables" in item:
            source = item.get("tables")
        elif "table" in item:
            source = item.get("table")
        else:
            source = []

    return to_list_of_str(source)


def extract_algorithms_from_gt(item):
    if not isinstance(item, dict):
        return []
    return to_list_of_str(item.get("algorithm"))


def extract_algorithms_from_pred(item):
    if not isinstance(item, dict):
        return []
    return to_list_of_str(item.get("algorithm"))


def score_algorithm_page(gt_list: list[str], pred_list: list[str]):
    pair_count = len(gt_list)
    if pair_count <= 0:
        return {
            "gt_count": len(gt_list),
            "pred_count": len(pred_list),
            "pair_count": 0,
            "matched_pair_count": 0,
            "avg_R_text": None,
            "avg_R_struct": None,
            "avg_PRS": None,
            "pairs": [],
        }

    pair_score_cache = {}
    score_matrix = []
    for gt_idx, gt_alg in enumerate(gt_list):
        row = []
        for pred_idx, pred_alg in enumerate(pred_list):
            if not str(pred_alg or "").strip():
                score = {
                    "R_text": 0.0,
                    "R_struct": 0.0,
                    "PRS": 0.0,
                    "gt_step_count": 0,
                    "pred_step_count": 0,
                }
            else:
                score = score_algorithm_pair(gt_alg, pred_alg)
            pair_score_cache[(gt_idx, pred_idx)] = score
            row.append(float(score.get("PRS", 0.0)))
        score_matrix.append(row)

    match_by_gt = {}
    if score_matrix and pred_list:
        for gt_idx, pred_idx, _ in optimal_row_matching(score_matrix):
            match_by_gt[gt_idx] = pred_idx

    pairs = []
    vals_text = []
    vals_struct = []
    vals_final = []

    for gt_idx in range(pair_count):
        pred_idx = match_by_gt.get(gt_idx)
        if pred_idx is None:
            r_text = 0.0
            r_struct = 0.0
            r_final = 0.0
            gt_step_count = 0
            pred_step_count = 0
            missing_pred = True
        else:
            score = pair_score_cache[(gt_idx, pred_idx)]
            r_text = float(score.get("R_text", 0.0))
            r_struct = float(score.get("R_struct", 0.0))
            prs = float(score.get("PRS", 0.0))
            gt_step_count = int(score.get("gt_step_count", 0))
            pred_step_count = int(score.get("pred_step_count", 0))
            missing_pred = False

        vals_text.append(r_text)
        vals_struct.append(r_struct)
        vals_final.append(prs)

        pairs.append(
            {
                "gt_index": gt_idx,
                "pred_index": pred_idx,
                "R_text": r_text,
                "R_struct": r_struct,
                "PRS": prs,
                "gt_step_count": gt_step_count,
                "pred_step_count": pred_step_count,
                "missing_pred": missing_pred,
            }
        )

    return {
        "gt_count": len(gt_list),
        "pred_count": len(pred_list),
        "pair_count": pair_count,
        "matched_pair_count": len(match_by_gt),
        "avg_R_text": sum(vals_text) / len(vals_text) if vals_text else None,
        "avg_R_struct": sum(vals_struct) / len(vals_struct) if vals_struct else None,
        "avg_PRS": sum(vals_final) / len(vals_final) if vals_final else None,
        "pairs": pairs,
    }


def summarize_algorithm_pages(algorithm_pages: dict, keys: list[str]):
    all_text = []
    all_struct = []
    all_prs = []
    evaluated_samples = 0
    skipped_samples = 0

    for key in keys:
        item = algorithm_pages.get(key)
        if not isinstance(item, dict):
            skipped_samples += 1
            continue
        pair_count = int(item.get("pair_count", 0) or 0)
        if pair_count <= 0:
            skipped_samples += 1
            continue

        evaluated_samples += 1
        for pair in item.get("pairs", []):
            all_text.append(float(pair.get("R_text", 0.0)))
            all_struct.append(float(pair.get("R_struct", 0.0)))
            all_prs.append(float(pair.get("PRS", 0.0)))

    def _avg(values):
        return (sum(values) / len(values)) if values else None

    return {
        "total_samples": len(keys),
        "evaluated_samples": evaluated_samples,
        "skipped_samples": skipped_samples,
        "total_pairs": len(all_prs),
        "R_text_avg": _avg(all_text),
        "R_struct_avg": _avg(all_struct),
        "PRS_avg": _avg(all_prs),
    }


# Set the models you want to evaluate.
MODELS = []

DATA_PATH = Path(CADP_DATA_JSON)


def build_gt_table_map(gt_table_full: dict, data_keys: list[str]) -> dict:
    return {key: gt_table_full.get(key, []) for key in data_keys}


def run_for_model(
    model: str,
    data_keys: list[str],
    gt_table_map: dict,
    gt_data_map: dict,
    data_path: Path,
):
    model_dir = OUTPUT_DIR / model
    if not model_dir.exists():
        print(f"[run_eval_x] skip model={model}, model_dir not found: {model_dir}")
        return

    pred_table_path = model_dir / "pred_tables.json"
    if not pred_table_path.exists():
        pred_table_path = model_dir / "element.json"
    pred_element_path = model_dir / "element.json"

    if not pred_table_path.exists():
        print(f"[run_eval_x] skip model={model}, missing pred_table source: {pred_table_path}")
        return
    if not pred_element_path.exists():
        print(f"[run_eval_x] skip model={model}, missing element: {pred_element_path}")
        return

    pred_table_dict = load_dict(pred_table_path)
    pred_element_dict = load_dict(pred_element_path)

    if not isinstance(pred_table_dict, dict):
        raise TypeError(f"PRED table file should be dict, got {type(pred_table_dict)}")
    if not isinstance(pred_element_dict, dict):
        raise TypeError(f"PRED element file should be dict, got {type(pred_element_dict)}")

    scores_by_page = {}
    algorithm_pages = {}
    missing_pred_table = set()
    missing_pred_element = set()

    total = len(data_keys)
    started = time.perf_counter()
    print(f"[run_eval_x:{model}] start. data_path={data_path}, total_keys={total}")

    for idx, page_id in enumerate(data_keys, start=1):
        if page_id not in pred_table_dict:
            missing_pred_table.add(page_id)
        if page_id not in pred_element_dict:
            missing_pred_element.add(page_id)

        page_scores = {}
        gt_tables = extract_tables(gt_table_map.get(page_id))
        pred_tables = extract_tables(pred_table_dict.get(page_id))
        page_scores["length_ok"] = int(
            isinstance(gt_tables, list)
            and isinstance(pred_tables, list)
            and len(gt_tables) == len(pred_tables)
            and len(gt_tables) > 0
        )

        if gt_tables:
            gt_tables = ["" if item is None else str(item) for item in gt_tables]
            pred_tables = ["" if item is None else str(item) for item in pred_tables]

            teds = optimal_teds_with_missing(gt_tables, pred_tables, _teds)
            if teds is not None:
                page_scores["TEDS"] = teds

            teds_s = optimal_teds_with_missing(gt_tables, pred_tables, _teds_s)
            if teds_s is not None:
                page_scores["TEDS_S"] = teds_s

        scores_by_page[page_id] = page_scores

        gt_algorithms = extract_algorithms_from_gt(gt_data_map.get(page_id))
        pred_algorithms = extract_algorithms_from_pred(pred_element_dict.get(page_id))
        algorithm_pages[page_id] = score_algorithm_page(gt_algorithms, pred_algorithms)

        if idx % 100 == 0 or idx == total:
            elapsed = time.perf_counter() - started
            print(
                f"[run_eval_x:{model}] progress {idx}/{total} ({idx/total*100:.1f}%), "
                f"elapsed={elapsed:.1f}s"
            )

    elapsed = time.perf_counter() - started
    print(
        f"[run_eval_x:{model}] done. data_path={data_path}, "
        f"scored={len(scores_by_page)}, elapsed={elapsed:.1f}s"
    )

    summary_all = build_table_summary(scores_by_page, 0)
    summary_all["algorithm"] = summarize_algorithm_pages(algorithm_pages, data_keys)

    latex_ok_keys = load_latex_ok_keys(model_dir)
    latex_ok_data_keys = [key for key in data_keys if key in latex_ok_keys]
    pages_latex_ok = {k: v for k, v in scores_by_page.items() if k in latex_ok_data_keys}
    summary_latex_ok = build_table_summary(pages_latex_ok, 0)
    summary_latex_ok["algorithm"] = summarize_algorithm_pages(
        algorithm_pages,
        latex_ok_data_keys,
    )

    out_path = model_dir / "score_table_alg.json"
    out_payload = {
        "summary": summary_all,
        "summary_latex_ok": summary_latex_ok,
        "summaries": {
            "all_data": summary_all,
            "latex_ok": summary_latex_ok,
        },
        "pages": scores_by_page,
        "pages_latex_ok": pages_latex_ok,
        "algorithm_pages": algorithm_pages,
        "algorithm_pages_latex_ok": {
            k: v for k, v in algorithm_pages.items() if k in latex_ok_data_keys
        },
        "paths": {
            "data": str(data_path),
            "gt_table_full": str(CADP_DIR / "gt_tables.json"),
            "gt_data": str(data_path),
            "pred_table": str(pred_table_path),
            "pred_element": str(pred_element_path),
        },
        "dataset_counts": {
            "requested_eval_keys": len(data_keys),
            "all_scored_pages": len(scores_by_page),
            "latex_ok_keys": len(latex_ok_data_keys),
            "latex_ok_scored_pages": len(pages_latex_ok),
            "missing_pred_table": len(missing_pred_table),
            "missing_pred_element": len(missing_pred_element),
        },
        "missing_pred_keys": {
            "pred_table": sorted(missing_pred_table),
            "pred_element": sorted(missing_pred_element),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out_payload, handle, ensure_ascii=False, indent=2)

    print(
        f"[run_eval_x:{model}] saved={out_path} | "
        f"data_path={data_path} | pages={summary_all['matched_pages']} | "
        f"latex_ok_pages={summary_latex_ok['matched_pages']}"
    )


def main():
    gt_table_full = load_dict(CADP_DIR / "gt_tables.json")
    gt_data = load_dict(DATA_PATH)
    gt_data_full = load_dict(Path(CADP_DATA_JSON))

    if not isinstance(gt_table_full, dict):
        raise TypeError(f"GT table file should be dict, got {type(gt_table_full)}")
    if not isinstance(gt_data, dict):
        raise TypeError(f"Data file should be dict, got {type(gt_data)}")
    if not isinstance(gt_data_full, dict):
        raise TypeError(f"GT data file should be dict, got {type(gt_data_full)}")

    data_keys = [key for key in gt_data.keys() if key in gt_data_full]
    missing_from_full_data = sorted(set(gt_data.keys()) - set(data_keys))
    if missing_from_full_data:
        print(
            f"[run_eval_x] warning: {len(missing_from_full_data)} keys in data.json are not present in full GT data and will be skipped."
        )

    gt_table_map = build_gt_table_map(gt_table_full, data_keys)
    gt_data_map = {key: gt_data_full[key] for key in data_keys}

    for model in MODELS:
        try:
            run_for_model(
                model=model,
                data_keys=data_keys,
                gt_table_map=gt_table_map,
                gt_data_map=gt_data_map,
                data_path=DATA_PATH,
            )
        except Exception as exc:
            print(f"[run_eval_x] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
