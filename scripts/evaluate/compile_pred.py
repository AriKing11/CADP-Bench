import json
import logging
import os
import re
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PyPDF2 import PdfReader, PdfWriter


from .project_paths import CADP_DATA_DIR, CADP_DATA_JSON, OUTPUT_DIR


MODELS = []
ELEMENTS = ["table","algorithm"]
LIMIT_PAGES = None
MAX_WORKERS = 12
COMPILE_TIMEOUT = 600
KEEP_TEMP = False
MARKER = "1111111111"
DATA_PATH = Path(CADP_DATA_JSON)
BASE_DIR = CADP_DATA_DIR

warnings.filterwarnings(
    "ignore",
    message=r"Multiple definitions in dictionary at byte .* for key /Group",
)
logging.getLogger("PyPDF2").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
        errors="replace",
    )


def sanitize_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", str(name))


def extract_pages_between_markers(src_pdf: Path, dst_pdf: Path, marker: str = MARKER):
    reader = PdfReader(str(src_pdf))
    writer = PdfWriter()

    marker_pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if marker in text:
            marker_pages.append(i)

    if len(marker_pages) >= 2:
        start = marker_pages[0] + 1
        end = marker_pages[1]
    elif len(marker_pages) == 1:
        start = marker_pages[0]
        end = len(reader.pages)
    else:
        raise ValueError(f"Less than 1 marker page found in PDF. found={marker_pages}")

    if start >= end:
        raise ValueError(f"No pages available for extraction. marker_pages={marker_pages}")

    for i in range(start, end):
        writer.add_page(reader.pages[i])

    with open(dst_pdf, "wb") as f:
        writer.write(f)


def inject_at_insert_node(base_tex: str, mid_tex: str, insert_node) -> str:
    if insert_node is None:
        raise ValueError("insert_node is None")

    if isinstance(insert_node, str):
        try:
            insert_node = int(insert_node)
        except ValueError as exc:
            raise TypeError(f"insert_node is not an int-like string: {insert_node!r}") from exc

    if not isinstance(insert_node, int):
        raise TypeError(f"insert_node must be an int, got {type(insert_node).__name__}")

    if insert_node < 0 or insert_node > len(base_tex):
        raise ValueError(f"insert_node out of range: {insert_node}, valid range is [0, {len(base_tex)}]")

    return base_tex[:insert_node] + mid_tex + base_tex[insert_node:]


def wrap_with_clearpage(tex_snippet: str) -> str:
    tex_snippet = str(tex_snippet or "").strip()
    prefix = "1111\n\\clearpage\n1111111111\n\\clearpage\n"
    suffix = "\n\\clearpage\n1111111111\n\\clearpage\n"
    return prefix + tex_snippet + suffix


def run_cmd_capture_stderr(cmd, cwd: Path, timeout: int = COMPILE_TIMEOUT):
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            timeout=timeout,
        )
        out = proc.stdout or ""
        err = proc.stderr or ""
        combined = ""
        if out:
            combined += "===== STDOUT =====\n" + out
        if err:
            combined += ("\n" if combined else "") + "===== STDERR =====\n" + err
        return proc.returncode == 0, combined
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        combined = "===== TIMEOUT =====\n"
        if out:
            combined += "\n===== STDOUT =====\n" + out
        if err:
            combined += "\n===== STDERR =====\n" + err
        return False, combined
    except FileNotFoundError as exc:
        return False, f"===== COMMAND NOT FOUND =====\n{exc}"
    except Exception as exc:
        return False, f"===== COMMAND FAILED BEFORE EXECUTION =====\n{repr(exc)}"


def copy_base_folder(page_key: str, dst_dir: Path):
    src = Path(BASE_DIR) / page_key
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"base folder not found: {src}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    shutil.copytree(src, dst_dir)


def extract_blocks_from_element_item(item: dict, element: str) -> list[str]:
    if not isinstance(item, dict):
        return []

    raw_blocks = item.get(element, [])
    if isinstance(raw_blocks, str):
        raw_blocks = [raw_blocks]
    if not isinstance(raw_blocks, list):
        return []

    blocks = []
    for raw in raw_blocks:
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if text:
            blocks.append(text)
    return blocks


def build_empty_page_result(page_key: str, element: str, records: list[dict] | None = None, page_error: str | None = None):
    payload = {
        "page_key": page_key,
        "element": element,
        "block_count": 0,
        "compile_success_count": 0,
        "compile_failed_count": 0,
        "records": records or [],
    }
    if page_error:
        payload["page_error"] = page_error
    return payload


def compile_one_block(
    page_key: str,
    element: str,
    block_index: int,
    tex_block: str,
    insert_node,
    temp_root: Path,
    pdf_root: Path,
):
    safe_page = sanitize_name(page_key)
    work_name = f"{safe_page}__{element}_{block_index:03d}"
    work_dir = temp_root / work_name
    pdf_path = pdf_root / f"{work_name}.pdf"

    record = {
        "page_key": page_key,
        "element": element,
        "index": block_index,
        "temp_dir": str(work_dir),
        "pdf_path": str(pdf_path),
        "status": "pending",
    }

    try:
        copy_base_folder(page_key, work_dir)
    except Exception as exc:
        record["status"] = "copy_failed"
        record["error"] = repr(exc)
        return record

    base_tex_path = work_dir / "main_flat.tex"
    if not base_tex_path.exists():
        record["status"] = "missing_main_flat"
        record["error"] = f"base tex not found: {base_tex_path}"
        if not KEEP_TEMP:
            shutil.rmtree(work_dir, ignore_errors=True)
        return record

    try:
        base_tex = base_tex_path.read_text(encoding="utf-8", errors="replace")
        merged = inject_at_insert_node(base_tex, wrap_with_clearpage(tex_block), insert_node)
        base_tex_path.write_text(merged, encoding="utf-8", errors="replace")
    except Exception as exc:
        record["status"] = "prepare_failed"
        record["error"] = repr(exc)
        if not KEEP_TEMP:
            shutil.rmtree(work_dir, ignore_errors=True)
        return record

    ok, log_text = run_cmd_capture_stderr(
        ["pdflatex", "-interaction=nonstopmode", "main_flat.tex"],
        cwd=work_dir,
        timeout=COMPILE_TIMEOUT,
    )
    log_path = work_dir / "compile.log"
    log_path.write_text(log_text, encoding="utf-8", errors="replace")
    record["log_path"] = str(log_path)

    pdf_src = work_dir / "main_flat.pdf"
    if not pdf_src.exists():
        record["status"] = "compile_failed"
        record["error"] = log_text[-4000:] if log_text else "pdflatex failed and main_flat.pdf not found"
        if not KEEP_TEMP:
            shutil.rmtree(work_dir, ignore_errors=True)
        return record

    try:
        pdf_root.mkdir(parents=True, exist_ok=True)
        extract_pages_between_markers(pdf_src, pdf_path, marker=MARKER)
        record["status"] = "compiled"
        if not ok:
            record["compile_warning"] = "pdflatex reported errors but PDF was generated and cropped successfully"
            record["compile_warning_excerpt"] = log_text[-4000:] if log_text else ""
    except Exception as exc:
        record["status"] = "crop_failed"
        record["error"] = repr(exc)
        return record

    if not KEEP_TEMP:
        shutil.rmtree(work_dir, ignore_errors=True)

    return record


def compile_element_for_model(model: str, element: str, element_data: dict, gt_data: dict):
    model_dir = OUTPUT_DIR / model
    temp_root = model_dir / f"{element}_temp"
    pdf_root = model_dir / f"{element}_pdf"
    summary_path = model_dir / f"{element}_compile_summary.json"

    if temp_root.exists():
        shutil.rmtree(temp_root, ignore_errors=True)
    if pdf_root.exists():
        shutil.rmtree(pdf_root, ignore_errors=True)

    temp_root.mkdir(parents=True, exist_ok=True)
    pdf_root.mkdir(parents=True, exist_ok=True)

    data_keys = set(gt_data.keys())
    page_keys = sorted(page_key for page_key in element_data.keys() if page_key in data_keys)
    if LIMIT_PAGES is not None:
        page_keys = page_keys[:LIMIT_PAGES]

    per_page = {}
    futures = {}
    page_with_element_count = 0
    block_total = 0
    start_time = time.perf_counter()

    print(f"[{model}][{element}] start | pages={len(page_keys)} | workers={MAX_WORKERS}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, int(MAX_WORKERS))) as ex:
        for page_key in page_keys:
            item = element_data.get(page_key)
            blocks = extract_blocks_from_element_item(item, element)
            if not blocks:
                per_page[page_key] = build_empty_page_result(page_key, element)
                continue

            gt_item = gt_data.get(page_key)
            if not isinstance(gt_item, dict):
                records = []
                for index, _ in enumerate(blocks):
                    records.append(
                        {
                            "page_key": page_key,
                            "element": element,
                            "index": index,
                            "status": "missing_gt_item",
                            "error": f"{page_key} not found in data.json",
                        }
                    )
                per_page[page_key] = build_empty_page_result(
                    page_key,
                    element,
                    records=records,
                    page_error=f"{page_key} not found in data.json",
                )
                per_page[page_key]["block_count"] = len(blocks)
                per_page[page_key]["compile_failed_count"] = len(blocks)
                page_with_element_count += 1
                block_total += len(blocks)
                continue

            insert_node = gt_item.get("insert_node")
            if insert_node is None:
                records = []
                for index, _ in enumerate(blocks):
                    records.append(
                        {
                            "page_key": page_key,
                            "element": element,
                            "index": index,
                            "status": "missing_insert_node",
                            "error": f"insert_node missing in data.json for {page_key}",
                        }
                    )
                per_page[page_key] = build_empty_page_result(
                    page_key,
                    element,
                    records=records,
                    page_error=f"insert_node missing in data.json for {page_key}",
                )
                per_page[page_key]["block_count"] = len(blocks)
                per_page[page_key]["compile_failed_count"] = len(blocks)
                page_with_element_count += 1
                block_total += len(blocks)
                continue

            page_with_element_count += 1
            block_total += len(blocks)
            per_page[page_key] = build_empty_page_result(page_key, element)
            per_page[page_key]["block_count"] = len(blocks)

            for index, block in enumerate(blocks):
                fut = ex.submit(
                    compile_one_block,
                    page_key,
                    element,
                    index,
                    block,
                    insert_node,
                    temp_root,
                    pdf_root,
                )
                futures[fut] = {
                    "page_key": page_key,
                    "index": index,
                }

        completed = 0
        total = len(futures)
        for fut in as_completed(futures):
            completed += 1
            meta = futures[fut]
            page_key = meta["page_key"]
            try:
                record = fut.result()
            except Exception as exc:
                record = {
                    "page_key": page_key,
                    "element": element,
                    "index": meta["index"],
                    "status": "worker_exception",
                    "error": repr(exc),
                }

            per_page[page_key]["records"].append(record)
            if record.get("status") == "compiled":
                per_page[page_key]["compile_success_count"] += 1
            else:
                per_page[page_key]["compile_failed_count"] += 1

            elapsed = time.perf_counter() - start_time
            print(
                f"[{model}][{element}] [{completed}/{total}] {page_key} #{record.get('index', -1)} {record.get('status')} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    ordered_page_keys = sorted(per_page.keys())
    ordered_results = {key: per_page[key] for key in ordered_page_keys}

    compile_success_total = sum(v.get("compile_success_count", 0) for v in ordered_results.values())
    compile_failed_total = sum(v.get("compile_failed_count", 0) for v in ordered_results.values())
    page_error_total = sum(1 for v in ordered_results.values() if v.get("page_error"))

    summary = {
        "model": model,
        "element": element,
        "source_json": str((OUTPUT_DIR / model / "element.json")),
        "gt_json": str(DATA_PATH),
        "temp_root": str(temp_root),
        "pdf_root": str(pdf_root),
        "requested_page_count": len(page_keys),
        "page_with_element_count": page_with_element_count,
        "block_total": block_total,
        "compile_success_total": compile_success_total,
        "compile_failed_total": compile_failed_total,
        "page_error_total": page_error_total,
        "records": ordered_results,
    }
    write_json(summary_path, summary)
    print(f"[{model}][{element}] summary saved: {summary_path}", flush=True)
    print(
        f"[{model}][{element}] success={compile_success_total} failed={compile_failed_total} pages_with_element={page_with_element_count}",
        flush=True,
    )
    shutil.rmtree(temp_root, ignore_errors=True)
    print(f"[{model}][{element}] temp removed: {temp_root}", flush=True)
    return summary


def run_for_model(model: str):
    model_dir = OUTPUT_DIR / model
    element_path = model_dir / "element.json"
    if not element_path.exists():
        print(f"[SKIP] missing element.json: {element_path}", flush=True)
        return None

    element_data = load_json(element_path)
    gt_data = load_json(DATA_PATH)

    model_summary = {
        "model": model,
        "element_json": str(element_path),
        "elements": {},
    }

    for element in ELEMENTS:
        model_summary["elements"][element] = compile_element_for_model(model, element, element_data, gt_data)

    combined_summary_path = model_dir / "element_compile_summary.json"
    write_json(combined_summary_path, model_summary)
    print(f"[{model}] combined summary saved: {combined_summary_path}", flush=True)
    return model_summary


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"data file not found: {DATA_PATH}")

    overview = {}
    for model in MODELS:
        try:
            result = run_for_model(model)
            if result is not None:
                overview[model] = result
        except Exception as exc:
            print(f"[MODEL FAILED] {model}: {exc}", flush=True)

    if overview:
        overview_path = OUTPUT_DIR / "element_compile_overview.json"
        write_json(overview_path, overview)
        print(f"[DONE] overview saved: {overview_path}", flush=True)


if __name__ == "__main__":
    main()
