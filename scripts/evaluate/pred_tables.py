import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bs4 import BeautifulSoup

from .project_paths import LATEXML_LOG_DIR, LATEXML_TMP_ROOT, model_dir, model_element_path, model_pred_tables_path

MODELS = ["kimi-k2.5"]
def resolve_model_paths(model: str):
    resolved_model_dir = model_dir(model)
    json_path = model_element_path(model)
    out_json_path = model_pred_tables_path(model)
    return resolved_model_dir, json_path, out_json_path


TMP_ROOT = Path(LATEXML_TMP_ROOT) / "pred_tables"
LOG_DIR = Path(LATEXML_LOG_DIR) / "pred_tables"

MAX_WORKERS = 64
TIMEOUT = 120


def prepare_work_dirs():
    if TMP_ROOT.exists():
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    if LOG_DIR.exists():
        shutil.rmtree(LOG_DIR, ignore_errors=True)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_work_dirs():
    shutil.rmtree(TMP_ROOT, ignore_errors=True)
    shutil.rmtree(LOG_DIR, ignore_errors=True)


def wrap_table(table_block):
    return rf"""
\documentclass{{article}}
\usepackage{{booktabs}}
\usepackage{{xcolor}}
\usepackage{{adjustbox}}
\usepackage{{array}}
\usepackage{{multirow}}
\usepackage{{multicol}}
\usepackage{{tabularx}}
\usepackage{{longtable}}
\usepackage{{graphicx}}
\usepackage{{caption}}
\usepackage{{float}}
\usepackage{{wrapfig}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{makecell}}
\usepackage{{amsmath}}

\begin{{document}}

{table_block}

\end{{document}}
""".strip()


def merge_tables_vertical(table_html_list, caption_text=None):
    soup = BeautifulSoup("", "html.parser")
    table = soup.new_tag("table")

    if caption_text:
        cap = soup.new_tag("caption")
        cap.string = caption_text
        table.append(cap)

    tbody = soup.new_tag("tbody")

    for html in table_html_list:
        frag = BeautifulSoup(html, "html.parser")
        sub = frag.find("table")
        if sub is None:
            continue

        sub_thead = sub.find("thead")
        if sub_thead:
            for tr in sub_thead.find_all("tr", recursive=False):
                tbody.append(tr)

        sub_tbody = sub.find("tbody")
        if sub_tbody:
            for tr in sub_tbody.find_all("tr", recursive=False):
                tbody.append(tr)
        else:
            for tr in sub.find_all("tr", recursive=False):
                tbody.append(tr)

    table.append(tbody)
    return str(table)


def convert_ltx_tabular_to_html_table(tabular_tag):
    soup = BeautifulSoup("", "html.parser")
    table = soup.new_tag("table")

    thead_src = None
    tbody_src = None

    for ch in tabular_tag.children:
        if not getattr(ch, "attrs", None):
            continue
        classes = ch.get("class", [])
        if "ltx_thead" in classes:
            thead_src = ch
        elif "ltx_tbody" in classes:
            tbody_src = ch

    def build_rows(src, container_name):
        container = soup.new_tag(container_name)
        for tr_src in src.children:
            if not getattr(tr_src, "attrs", None):
                continue
            if "ltx_tr" not in tr_src.get("class", []):
                continue

            tr = soup.new_tag("tr")

            for cell_src in tr_src.children:
                if not getattr(cell_src, "attrs", None):
                    continue
                classes = cell_src.get("class", [])
                if "ltx_td" not in classes and "ltx_th" not in classes:
                    continue

                tag_name = "th" if (
                    "ltx_th" in classes or
                    "ltx_th_column" in classes or
                    "ltx_th_row" in classes
                ) else "td"

                cell = soup.new_tag(tag_name)

                if cell_src.has_attr("rowspan"):
                    cell["rowspan"] = cell_src["rowspan"]
                if cell_src.has_attr("colspan"):
                    cell["colspan"] = cell_src["colspan"]

                frag = BeautifulSoup("".join(str(x) for x in cell_src.contents), "html.parser")
                for x in frag.contents:
                    cell.append(x)

                tr.append(cell)

            container.append(tr)

        return container

    if thead_src is not None:
        table.append(build_rows(thead_src, "thead"))

    if tbody_src is not None:
        table.append(build_rows(tbody_src, "tbody"))

    if thead_src is None and tbody_src is None:
        tbody = soup.new_tag("tbody")
        for tr_src in tabular_tag.children:
            if not getattr(tr_src, "attrs", None):
                continue
            if "ltx_tr" not in tr_src.get("class", []):
                continue

            tr = soup.new_tag("tr")

            for cell_src in tr_src.children:
                if not getattr(cell_src, "attrs", None):
                    continue
                classes = cell_src.get("class", [])
                if "ltx_td" not in classes and "ltx_th" not in classes:
                    continue

                tag_name = "th" if (
                    "ltx_th" in classes or
                    "ltx_th_column" in classes or
                    "ltx_th_row" in classes
                ) else "td"

                cell = soup.new_tag(tag_name)

                if cell_src.has_attr("rowspan"):
                    cell["rowspan"] = cell_src["rowspan"]
                if cell_src.has_attr("colspan"):
                    cell["colspan"] = cell_src["colspan"]

                frag = BeautifulSoup("".join(str(x) for x in cell_src.contents), "html.parser")
                for x in frag.contents:
                    cell.append(x)

                tr.append(cell)

            tbody.append(tr)

        table.append(tbody)

    return str(table)


def extract_tables_from_html(html):
    soup = BeautifulSoup(html, "html.parser")
    results = []

    def nearest_ltx_table_figure(tag):
        p = tag
        while p is not None:
            if getattr(p, "name", None) in ("figure", "div") and "ltx_table" in p.get("class", []):
                return p
            p = p.parent
        return None

    def caption_of_figure(fig):
        cap = fig.find(["figcaption", "caption"], class_="ltx_caption")
        if cap is None:
            cap = fig.find(["figcaption", "caption"])
        return cap.get_text(" ", strip=True) if cap else None

    figures = soup.select("figure.ltx_table, div.ltx_table")

    for fig in figures:
        cap = caption_of_figure(fig)

        direct_tables = []
        for t in fig.find_all("table"):
            if nearest_ltx_table_figure(t) is not fig:
                continue
            if t.find_parent("table") is not None:
                continue
            direct_tables.append(str(t))

        if direct_tables:
            merged = merge_tables_vertical(direct_tables, cap)
            if merged:
                results.append(merged)
            continue

        direct_tabulars = []
        for tab in fig.select(".ltx_tabular"):
            if nearest_ltx_table_figure(tab) is not fig:
                continue
            if tab.find_parent("table") is not None:
                continue
            direct_tabulars.append(convert_ltx_tabular_to_html_table(tab))

        merged = merge_tables_vertical(direct_tabulars, cap)
        if merged:
            results.append(merged)

    for t in soup.find_all("table"):
        if nearest_ltx_table_figure(t) is None and t.find_parent("table") is None:
            results.append(str(t))

    for tab in soup.select(".ltx_tabular"):
        if nearest_ltx_table_figure(tab) is None and tab.find_parent("table") is None:
            results.append(convert_ltx_tabular_to_html_table(tab))

    return results


def worker(pagekey, item):
    table_list = item.get("table", [])

    if not table_list:
        print(f"{pagekey} 没有 table，跳过")
        return pagekey, None, [], True   # errors=[], skipped=True

    all_tables = []
    error_indices = []

    for idx, table_block in enumerate(table_list):
        tmp_dir = TMP_ROOT / f"{pagekey}__table_{idx}"
        tex_path = tmp_dir / "main.tex"
        html_path = tmp_dir / "out.html"
        log_path = LOG_DIR / f"{pagekey}__table_{idx}.log"

        try:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            wrapped = wrap_table(table_block)

            with tex_path.open("w", encoding="utf-8") as f:
                f.write(wrapped)

            with log_path.open("w", encoding="utf-8") as logf:
                p = subprocess.run(
                    ["latexmlc", "main.tex", "--dest", "out.html"],
                    cwd=str(tmp_dir),
                    stdout=logf,
                    stderr=logf,
                    timeout=TIMEOUT
                )

            if p.returncode != 0:
                raise RuntimeError(f"{pagekey} 第{idx}个table转换失败，详见日志: {log_path}")

            with html_path.open("r", encoding="utf-8") as f:
                html = f.read()

            tables = extract_tables_from_html(html)

            if len(tables) == 0:
                raise RuntimeError(f"{pagekey} 第{idx}个table没有提取出HTML table")

            # 保证一个输入 table 对应一个输出位置
            # 正常取第一个；如果返回多个，拼成一个字符串存进去
            if len(tables) == 1:
                all_tables.append(tables[0])
            else:
                all_tables.append("\n".join(tables))

        except Exception as e:
            print(f"{pagekey} 第{idx}个table报错: {e}")
            all_tables.append("")   # 报错占位
            error_indices.append(idx)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return pagekey, all_tables, error_indices, False


def run_for_model(model: str):
    model_dir, json_path, out_json_path = resolve_model_paths(model)

    if not json_path.exists():
        print(f"[SKIP] model={model} missing element.json: {json_path}")
        return

    prepare_work_dirs()
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        model_dir.mkdir(parents=True, exist_ok=True)

        new_data = {}
        kept = 0
        skipped = 0

        failed_table_count = 0
        failed_page_ids = []

        print(f"========== START MODEL: {model} ==========")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [
                ex.submit(worker, pagekey, item)
                for pagekey, item in data.items()
            ]

            for fut in as_completed(futs):
                pagekey, tables, error_indices, is_skipped = fut.result()

                if is_skipped:
                    skipped += 1
                    print(f"[{model}] {pagekey} skipped")
                    continue

                new_data[pagekey] = tables
                kept += 1

                if error_indices:
                    failed_table_count += len(error_indices)
                    failed_page_ids.append(pagekey)
                    print(f"[{model}] {pagekey} done, but failed table idx: {error_indices}")
                else:
                    print(f"[{model}] {pagekey} done")

        with out_json_path.open("w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)

        print(f"\n[{model}] summary: kept={kept}, skipped={skipped}")
        print(f"[{model}] failed table count: {failed_table_count}")
        print(f"[{model}] failed page ids ({len(failed_page_ids)}): {failed_page_ids}")
        print(f"========== END MODEL: {model} ==========")
    finally:
        cleanup_work_dirs()

def main():
    for model in MODELS:
        try:
            run_for_model(model)
        except Exception as e:
            print(f"[MODEL FAILED] {model}: {e}")


if __name__ == "__main__":
    main()
