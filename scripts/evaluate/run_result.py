import json
import re
import os
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import shutil
import logging
import warnings
import time
from PyPDF2 import PdfReader, PdfWriter
from .project_paths import CADP_DATA_DIR, CADP_DATA_JSON, OUTPUT_DIR

# ====== paths ======
MODELS = []


def resolve_model_paths(model: str):
    out_dir = OUTPUT_DIR / model
    result_json = out_dir / "llm_result.json"
    output_root = out_dir / "output_code"
    output_pdf_dir = out_dir / "output_pdf"
    return out_dir, result_json, output_root, output_pdf_dir

DATA_PATH = Path(CADP_DATA_JSON)
BASE_DIR = CADP_DATA_DIR

# Silence noisy PDF parser warnings such as:
# "Multiple definitions in dictionary at byte ... for key /Group"
warnings.filterwarnings(
    "ignore",
    message=r"Multiple definitions in dictionary at byte .* for key /Group",
)
logging.getLogger("PyPDF2").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ====== regex ======
PY_BLOCK_RE = re.compile(r"```python\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
TEX_BLOCK_RE = re.compile(r"```latex\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
PACKAGE_BLOCK_RE = re.compile(r"```package\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
FIG_LITERAL_RE = re.compile(r'(?P<q>["\'])(?P<name>fig\d+)(\.png)(?P=q)', re.IGNORECASE)
INCLUDEGRAPHICS_RE = re.compile(
    r"(\\includegraphics\*?(?:\[[^\]]*\])?\{)([^{}]+)(\})",
    re.IGNORECASE,
)
BEGIN_DOC_RE = re.compile(r"(?m)^[ \t]*\\begin\s*\{\s*document\s*\}", re.IGNORECASE)
END_DOC_RE   = re.compile(r"(?m)^[ \t]*\\end\s*\{\s*document\s*\}", re.IGNORECASE)
NO_CHART_SENTINEL_RE = re.compile(r"no\s+charts?\s+detected", re.IGNORECASE)

HEADLESS_PATCH = """
import matplotlib
matplotlib.use("Agg") 
"""
MARKER = "1111111111"
FIG_FALLBACK_SRC = Path(__file__).resolve().parents[1] / "fig.pdf"
FIG_FALLBACK_NAME = "fig.pdf"

FLOAT_CONFIG = r"""
\usepackage{stfloats}
\setcounter{dbltopnumber}{4}
\renewcommand{\dbltopfraction}{0.95}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.9}
\renewcommand{\dblfloatpagefraction}{0.9}
"""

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

    if len(marker_pages) < 2:
        raise ValueError(
            f"Less than 2 marker pages found in PDF. found={marker_pages}"
        )

    start = marker_pages[0] + 1
    end = marker_pages[1] 

    if start >= end:
        raise ValueError(
            f"No pages between first two marker pages. marker_pages={marker_pages[:2]}"
        )

    for i in range(start, end):
        writer.add_page(reader.pages[i])

    with open(dst_pdf, "wb") as f:
        writer.write(f)

def drop_first_n_pages(src_pdf: Path, dst_pdf: Path, n: int = 2):
    reader = PdfReader(str(src_pdf))
    writer = PdfWriter()

    total = len(reader.pages)
    start = min(n, total)

    for i in range(start, total):
        writer.add_page(reader.pages[i])

    with open(dst_pdf, "wb") as f:
        writer.write(f)

def inject_at_insert_node(base_tex: str, mid_tex: str, insert_node: str) -> str:
    if insert_node is None:
        raise ValueError("insert_pos is None")

    if isinstance(insert_node, str):
        try:
            insert_node = int(insert_node)
        except ValueError:
            raise TypeError(f"insert_pos must be an integer or a string that can be converted to an integer, but got {insert_node!r}")

    if not isinstance(insert_node, int):
        raise TypeError(f"insert_pos must be an int, got {type(insert_node).__name__}")

    if insert_node < 0 or insert_node > len(base_tex):
        raise ValueError(
            f"insert_pos out of range: {insert_node}, valid range is [0, {len(base_tex)}]"
        )

    return base_tex[:insert_node] + mid_tex + base_tex[insert_node:]

def wrap_with_clearpage(tex_snippet: str) -> str:
    tex_snippet = tex_snippet.strip()

    prefix = "1111\n\\clearpage\n1111111111\n\\clearpage\n"
    suffix = "\n\\clearpage\n1111111111\n\\clearpage\n"

    return prefix + tex_snippet + suffix

def redirect_fig_paths(py_code: str) -> str:
    def _repl(m: re.Match) -> str:
        q = m.group("q")
        name = m.group("name")
        return f'{q}{name}_gen.png{q}'

    return FIG_LITERAL_RE.sub(_repl, py_code)

def ensure_stfloats(tex_code: str) -> str:
    lines = tex_code.splitlines()

    for i, line in enumerate(lines):
        if r"\begin{document}" in line:
            lines.insert(i, FLOAT_CONFIG)
            return "\n".join(lines)

    for i, line in enumerate(lines):
        if r"\documentclass" in line:
            lines.insert(i + 1, FLOAT_CONFIG)
            return "\n".join(lines)

    return tex_code


def rewrite_latex_image_paths(tex_code: str) -> tuple[str, int]:
    replace_count = 0

    def _repl(match: re.Match) -> str:
        nonlocal replace_count
        replace_count += 1
        return f"{match.group(1)}{FIG_FALLBACK_NAME}{match.group(3)}"

    rewritten = INCLUDEGRAPHICS_RE.sub(_repl, tex_code or "")
    return rewritten, replace_count


def ensure_fallback_figure_in_workdir(page_dir: Path) -> tuple[bool, str | None]:
    dst = page_dir / FIG_FALLBACK_NAME
    try:
        if not FIG_FALLBACK_SRC.exists():
            return False, f"fallback figure missing: {FIG_FALLBACK_SRC}"
        shutil.copyfile(FIG_FALLBACK_SRC, dst)
        return True, None
    except Exception as exc:
        return False, f"copy fallback figure failed: {exc}"

def normalize_package_block(package_code: str | None) -> list[str]:
    if not isinstance(package_code, str):
        return []

    cleaned_lines = []
    seen = set()
    for raw_line in package_code.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Keep only valid latex command/comment lines from the package block.
        if not (line.startswith("\\") or line.startswith("%")):
            continue
        if line in seen:
            continue
        seen.add(line)
        cleaned_lines.append(line)

    return cleaned_lines

def inject_package_block_before_begin_document(tex_code: str, package_code: str | None) -> str:
    package_lines = normalize_package_block(package_code)
    if not package_lines:
        return tex_code

    existing = {line.strip() for line in tex_code.splitlines()}
    package_lines = [line for line in package_lines if line not in existing]
    if not package_lines:
        return tex_code

    package_block = "\n".join(package_lines).strip()
    if not package_block:
        return tex_code

    # Insert right before the exact "\begin{document}" token, not before
    # the whole line, to avoid accidentally injecting inside a preceding macro
    # argument like "\author{...}\begin{document}".
    begin_match = re.search(r"\\begin\s*\{\s*document\s*\}", tex_code, flags=re.IGNORECASE)
    if begin_match:
        insert_pos = begin_match.start()
        prefix = tex_code[:insert_pos]
        suffix = tex_code[insert_pos:]
        sep_before = "" if (not prefix or prefix.endswith("\n")) else "\n"
        return prefix + sep_before + package_block + "\n\n" + suffix

    # Fallback: if no begin{document}, insert after \documentclass line.
    docclass_match = re.search(r"(?m)^[ \t]*\\documentclass[^\n]*", tex_code)
    if docclass_match:
        insert_pos = docclass_match.end()
        prefix = tex_code[:insert_pos]
        suffix = tex_code[insert_pos:]
        sep_before = "" if prefix.endswith("\n") else "\n"
        sep_after = "" if (not suffix or suffix.startswith("\n")) else "\n"
        return prefix + sep_before + package_block + "\n\n" + sep_after + suffix

    return package_block + "\n\n" + tex_code



def safe_folder_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", name)

def copy_base_folder(base_dir: str, base_name: str, dst_dir: Path):
    src = Path(base_dir) / base_name
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"base folder not found: {src}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    shutil.copytree(src, dst_dir)

def _extract_longest_block(text: str, pattern: re.Pattern[str]) -> str | None:
    matches = [m.group(1) for m in pattern.finditer(text)]
    if not matches:
        return None

    # Keep the most content-rich block when the model emits multiple fenced blocks.
    candidate = max(matches, key=lambda s: len((s or "").strip()))
    candidate = (candidate or "").strip()
    return candidate or None


def extract_code_blocks(text: str):
    if not isinstance(text, str):
        return None, None, None
    py_block = _extract_longest_block(text, PY_BLOCK_RE)
    tex_block = _extract_longest_block(text, TEX_BLOCK_RE)
    package_block = _extract_longest_block(text, PACKAGE_BLOCK_RE)
    return py_block, tex_block, package_block

def _has_figure_from_item(item: dict) -> bool:
    if not isinstance(item, dict):
        return True

    figure_num = item.get("figure_num")
    if isinstance(figure_num, (int, float)):
        return figure_num > 0

    sample_types = item.get("type")
    if isinstance(sample_types, str):
        return sample_types.strip().lower() == "figure"
    if isinstance(sample_types, (list, tuple, set)):
        return any(str(t).strip().lower() == "figure" for t in sample_types)

    return True

def _is_no_chart_python(py_code: str) -> bool:
    if not isinstance(py_code, str):
        return False
    return bool(NO_CHART_SENTINEL_RE.search(py_code))

def run_cmd_capture_stderr(cmd, cwd: Path, timeout: int = 120):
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
        return (proc.returncode == 0), combined
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        err = e.stderr or ""
        combined = "===== TIMEOUT =====\n"
        if out:
            combined += "\n===== STDOUT =====\n" + out
        if err:
            combined += "\n===== STDERR =====\n" + err
        return False, combined
    except FileNotFoundError as e:
        return False, f"===== COMMAND NOT FOUND =====\n{e}"
    except Exception as e:
        return False, f"===== COMMAND FAILED BEFORE EXECUTION =====\n{repr(e)}"

def write_json(path: Path, info: dict):
    path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        encoding="utf-8",
        errors="replace",
    )

def run_python_stage(page_dir: Path, py_code: str):
    # py_code = redirect_fig_paths(py_code)
    patched_code = HEADLESS_PATCH + "\n" + py_code
    (page_dir / "gen_figs.py").write_text(patched_code, encoding="utf-8", errors="replace")
    ok, err = run_cmd_capture_stderr([sys.executable, "gen_figs.py"], cwd=page_dir, timeout=60)
    out = {"python_ok": ok}
    if not ok:
        out["python_error"] = err
    return out

def run_latex_stage(
    page_dir: Path,
    folder_name: str,
    tex_code: str,
    package_code: str | None,
    pdf_dir: Path,
    insert_node: str,
    use_fallback_figure: bool,
):
    base_path = page_dir / "main_flat.tex"
    if not base_path.exists():
        return {"latex_ok": False, "latex_error": f"base tex not found: {base_path}"}

    base_tex = base_path.read_text(encoding="utf-8", errors="replace")
    image_replaced_count = 0
    fallback_fig_ok = False
    fallback_fig_error = None
    if use_fallback_figure:
        tex_code, image_replaced_count = rewrite_latex_image_paths(tex_code)
        fallback_fig_ok, fallback_fig_error = ensure_fallback_figure_in_workdir(page_dir)

    mid = wrap_with_clearpage(tex_code)

    try:
        merged = inject_at_insert_node(base_tex, mid, insert_node)
    except Exception as e:
        return {"latex_ok": False, "latex_error": f"inject failed: {repr(e)}"}

    merged = ensure_stfloats(merged)
    merged = inject_package_block_before_begin_document(merged, package_code)

    (page_dir / "main_flat.tex").write_text(merged, encoding="utf-8", errors="replace")

    ok, err = run_cmd_capture_stderr(
        ["pdflatex", "-interaction=nonstopmode", "main_flat.tex"],
        cwd=page_dir,
        timeout=120,
    )

    out = {
        "latex_ok": False,
        "latex_fallback_used": bool(use_fallback_figure),
        "latex_image_replaced_count": image_replaced_count,
        "latex_fallback_figure_ready": fallback_fig_ok,
    }
    if fallback_fig_error:
        out["latex_fallback_figure_error"] = fallback_fig_error
    if not ok:
        out["latex_error"] = err
        return out

    pdf_src = page_dir / "main_flat.pdf"
    if not pdf_src.exists():
        out["latex_error"] = "pdflatex returned success but main_flat.pdf not found."
        return out

    pdf_dst = pdf_dir / f"{folder_name}.pdf"
    extract_pages_between_markers(pdf_src, pdf_dst, marker=MARKER)
    out["latex_ok"] = True
    return out

def process_one(page_key: str, content: str, output_root: Path, pdf_dir: Path, item):

    folder_name = safe_folder_name(page_key)
    page_dir = output_root / folder_name
    has_figure = _has_figure_from_item(item)

    record = {
        "page_key": str(page_key),
        "folder_name": folder_name,
        "python_ok": False,
        "latex_ok": False,
        "has_figure": has_figure,
        "python_expected_missing": False,
        "python_runtime_failed": False,
        "missing_latex_code": False,
        "missing_python_code": False,
    }

    try:
        copy_base_folder(BASE_DIR, safe_folder_name(page_key), page_dir)
    except Exception as e:
        page_dir.mkdir(parents=True, exist_ok=True)
        record["copy_error"] = repr(e)
        write_json(page_dir / "result.json", record)
        return page_key, record

    py_code, tex_code, package_code = extract_code_blocks(content)

    if (not isinstance(content, str)) or (isinstance(content, str) and content.startswith("ERROR:")):
        record["python_error"] = content if isinstance(content, str) else "model output not a string"
        write_json(page_dir / "result.json", record)
        return str(page_key), record

    if not tex_code:
        record["missing_latex_code"] = True
        record["latex_error"] = "missing latex code block in model output"

    # python: allow "no figure" pages to skip plotting stage
    if not py_code:
        if has_figure:
            record["missing_python_code"] = True
            record["python_expected_missing"] = True
            record["python_error"] = "missing python code block in model output"
        else:
            record["python_ok"] = True
            record["python_skipped_no_figure"] = True
    elif _is_no_chart_python(py_code):
        if has_figure:
            record["python_expected_missing"] = True
            record["python_warning"] = "model returned 'No charts detected' but metadata indicates figure exists"
            record["python_error"] = "python block indicates no charts, but metadata says figure exists"
        else:
            record["python_ok"] = True
            record["python_skipped_no_figure"] = True
    else:
        record.update(run_python_stage(page_dir, py_code))
        if not record["python_ok"]:
            record["python_runtime_failed"] = True

    insert_node = item.get("insert_node")
    # latex stage runs even when python is expected-missing.
    # If latex block is missing, keep the explicit latex error and stop here.
    if record["missing_latex_code"]:
        write_json(page_dir / "result.json", record)
        return str(page_key), record

    record.update(
        run_latex_stage(
            page_dir,
            folder_name,
            tex_code,
            package_code,
            pdf_dir,
            insert_node,
            use_fallback_figure=(
                record.get("has_figure") is True
                and record.get("python_ok") is not True
            ),
        )
    )
    write_json(page_dir / "result.json", record)
    return str(page_key), record

def summarize(all_records: dict, out_dir: Path):
    total = len(all_records)
    py_failed = sum(1 for r in all_records.values() if r.get("python_runtime_failed") is True)
    tex_ok = sum(1 for r in all_records.values() if r.get("latex_ok") is True)
    py_and_tex_ok = sum(
        1 for r in all_records.values()
        if r.get("python_ok") is True and r.get("latex_ok") is True
    )
    missing_latex_code_count = sum(1 for r in all_records.values() if r.get("missing_latex_code") is True)
    missing_python_code_count = sum(1 for r in all_records.values() if r.get("missing_python_code") is True)
    figure_total = sum(1 for r in all_records.values() if r.get("has_figure") is True)
    py_required_ok = sum(
        1
        for r in all_records.values()
        if r.get("has_figure") is True and r.get("python_ok") is True
    )
    py_required_rate = ((py_required_ok / figure_total) * 100) if figure_total else 0.0
    latex_denominator = total - py_failed
    py_and_tex_rate_excluding_py_errors = (
        (py_and_tex_ok / latex_denominator) * 100 if latex_denominator else 0.0
    )
    latex_rate_over_total = ((tex_ok / total) * 100) if total else 0.0
    latex_rate_excluding_py_errors = (
        (tex_ok / latex_denominator) * 100 if latex_denominator else 0.0
    )
    summary = {
        "python_success_over_need_python": (
            f"{py_required_ok}/{figure_total} ({py_required_rate:.2f}%)"
        ),
        "python_error_count": py_failed,
        "missing_latex_code_count": missing_latex_code_count,
        "missing_python_code_count": missing_python_code_count,
        "latex_success_count": tex_ok,
        "python_and_latex_success_count": py_and_tex_ok,
        "python_and_latex_success_over_total_minus_python_error": (
            f"{py_and_tex_ok}/{latex_denominator} ({py_and_tex_rate_excluding_py_errors:.2f}%)"
        ),
        "latex_success_over_total": (
            f"{tex_ok}/{total} ({latex_rate_over_total:.2f}%)"
        ),
        "latex_success_over_total_minus_python_error": (
            f"{tex_ok}/{latex_denominator} ({latex_rate_excluding_py_errors:.2f}%)"
        ),
        "records": all_records,  # per-page detailed result
    }
    write_json(out_dir / "exec_rate.json", summary)

def run_for_model(model: str):
    out_dir, result_json, output_root, output_pdf_dir = resolve_model_paths(model)
    if not result_json.exists():
        print(f"[SKIP] result file not found: {result_json}", flush=True)
        return
    output_root.mkdir(parents=True, exist_ok=True)
    output_pdf_dir.mkdir(parents=True, exist_ok=True)
    try:
        with open(result_json, "r", encoding="utf-8") as f:
            results = json.load(f)
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(results, dict):
            raise ValueError(f"{result_json} must be a dict: {{page_key: model_output}}")

        items = list(results.items())
        total_items = len(items)

        max_workers = min(12, os.cpu_count() or 1)
        all_records = {}
        run_start = time.perf_counter()
        done_count = 0

        print(f"========== START MODEL: {model} ==========", flush=True)
        print(f"result_json={result_json}", flush=True)
        print(f"output_root={output_root}", flush=True)
        print(f"output_pdf_dir={output_pdf_dir}", flush=True)
        print(f"total_items={total_items}, max_workers={max_workers}", flush=True)

        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            future_meta = {}
            for page_key, content in items:
                item_meta = data[page_key]
                has_figure_meta = _has_figure_from_item(item_meta)
                fut = ex.submit(
                    process_one,
                    str(page_key),
                    content,
                    output_root,
                    output_pdf_dir,
                    item_meta,
                )
                future_meta[fut] = {
                    "page_key": str(page_key),
                    "start_time": time.perf_counter(),
                    "has_figure": has_figure_meta,
                }

            for fut in as_completed(future_meta):
                done_count += 1
                meta = future_meta.get(fut, {})
                item_elapsed = time.perf_counter() - meta.get("start_time", run_start)
                total_elapsed = time.perf_counter() - run_start

                try:
                    page_key, record = fut.result()
                except Exception as e:
                    page_key = meta.get("page_key", "UNKNOWN")
                    record = {
                        "page_key": str(page_key),
                        "python_ok": False,
                        "latex_ok": False,
                        "has_figure": bool(meta.get("has_figure", True)),
                        "python_expected_missing": False,
                        "python_runtime_failed": False,
                        "worker_exception": repr(e),
                    }

                all_records[page_key] = record
                arxivid = str(page_key).split("_page")[0]
                print(
                    f"[{model}] [{done_count}/{total_items}] {arxivid} done | "
                    f"item_time={item_elapsed:.1f}s | total_time={total_elapsed:.1f}s",
                    flush=True,
                )

        summarize(all_records, out_dir)
        print(f"========== END MODEL: {model} ==========", flush=True)
    finally:
        if output_root.exists():
            shutil.rmtree(output_root)
            print(f"[CLEANUP] removed output_code for model={model}: {output_root}", flush=True)


def main():
    for model in MODELS:
        try:
            run_for_model(model)
        except Exception as e:
            print(f"[MODEL FAILED] {model}: {e}", flush=True)

if __name__ == "__main__":
    main()
