from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from .project_paths import OUTPUT_DIR


LATEX_BLOCK_RE = re.compile(r"```latex\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

FIGURE_ENVS = ("figure", "wrapfigure")
TABLE_ENVS = ("table", "wraptable")
ALGORITHM_ENVS = ("algorithm", "algorithmic", "algorithm2e", "procedure", "algorithmic2e")
EQUATION_ENVS = ("equation", "align", "gather", "multline", "flalign", "eqnarray")

MODELS = []
MAX_WORKERS = 12


def extract_longest_latex_block(content: str) -> str:
    if not isinstance(content, str):
        return ""
    blocks = [match.group(1).strip() for match in LATEX_BLOCK_RE.finditer(content)]
    if not blocks:
        return ""
    return max(blocks, key=len)


def _extract_env_blocks(latex: str, envs: tuple[str, ...]) -> list[str]:
    text = latex or ""
    output: list[str] = []
    for env in envs:
        pattern = re.compile(
            rf"\\begin\s*\{{\s*{re.escape(env)}\*?\s*\}}.*?\\end\s*\{{\s*{re.escape(env)}\*?\s*\}}",
            flags=re.IGNORECASE | re.DOTALL,
        )
        output.extend(match.group(0) for match in pattern.finditer(text))
    return output


def _extract_env_blocks_with_span(latex: str, envs: tuple[str, ...]) -> list[tuple[int, int, str]]:
    text = latex or ""
    output: list[tuple[int, int, str]] = []
    for env in envs:
        pattern = re.compile(
            rf"\\begin\s*\{{\s*{re.escape(env)}\*?\s*\}}.*?\\end\s*\{{\s*{re.escape(env)}\*?\s*\}}",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for match in pattern.finditer(text):
            output.append((match.start(), match.end(), match.group(0)))
    return output


def _dedupe_nested_algorithm_blocks(blocks: list[tuple[int, int, str]]) -> list[str]:
    seen_text = set()
    deduped: list[tuple[int, int, str]] = []
    for start, end, text in blocks:
        key = text.strip()
        if not key or key in seen_text:
            continue
        seen_text.add(key)
        deduped.append((start, end, text))

    deduped.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    kept: list[tuple[int, int, str]] = []
    for start, end, text in deduped:
        contained = any(start >= keep_start and end <= keep_end for keep_start, keep_end, _ in kept)
        if not contained:
            kept.append((start, end, text))

    kept.sort(key=lambda item: item[0])
    return [text for _, _, text in kept]


def _extract_equation_math_blocks(latex: str) -> list[str]:
    text = latex or ""
    blocks: list[str] = []
    blocks.extend(_extract_display_math_blocks_scan(text))
    blocks.extend(match.group(0) for match in re.finditer(r"\\\[.*?\\\]", text, flags=re.DOTALL))
    return blocks


def _is_escaped(text: str, idx: int) -> bool:
    backslash_count = 0
    pos = idx - 1
    while pos >= 0 and text[pos] == "\\":
        backslash_count += 1
        pos -= 1
    return (backslash_count % 2) == 1


def _extract_display_math_blocks_scan(text: str) -> list[str]:
    blocks: list[str] = []
    n = len(text)
    i = 0
    single_open = False
    double_start: int | None = None

    while i < n:
        ch = text[i]
        if ch != "$" or _is_escaped(text, i):
            i += 1
            continue

        next_is_dollar = i + 1 < n and text[i + 1] == "$" and not _is_escaped(text, i + 1)

        if double_start is not None:
            if next_is_dollar:
                block = text[double_start : i + 2]
                inner = block[2:-2]
                if inner and inner.strip():
                    blocks.append(block)
                double_start = None
                i += 2
            else:
                i += 1
            continue

        if single_open:
            single_open = False
            i += 1
            continue

        if next_is_dollar:
            double_start = i
            i += 2
        else:
            single_open = True
            i += 1

    return blocks


def extract_elements(latex: str) -> dict[str, list[str]]:
    figure_blocks = _extract_env_blocks(latex, FIGURE_ENVS)
    table_blocks = _extract_env_blocks(latex, TABLE_ENVS)
    algorithm_blocks_raw = _extract_env_blocks_with_span(latex, ALGORITHM_ENVS)
    algorithm_blocks = _dedupe_nested_algorithm_blocks(algorithm_blocks_raw)
    equation_blocks = _extract_env_blocks(latex, EQUATION_ENVS) + _extract_equation_math_blocks(latex)
    return {
        "figure": figure_blocks,
        "table": table_blocks,
        "algorithm": algorithm_blocks,
        "equation": equation_blocks,
    }


def process_one(page_key: str, content: str) -> tuple[str, dict[str, list[str]]]:
    latex = extract_longest_latex_block(content)
    elements = extract_elements(latex)
    return page_key, elements


def run_for_model(model: str) -> None:
    model = str(model or "").strip()
    if not model:
        print("[process_pred] skip empty model")
        return

    out_dir = OUTPUT_DIR / model
    llm_json = out_dir / "llm_result.json"
    element_json = out_dir / "element.json"

    if not llm_json.exists():
        print(f"[process_pred] skip model={model}, missing llm_result: {llm_json}")
        return

    data = json.loads(llm_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"llm result must be dict, got {type(data)}")

    target_keys = list(data.keys())
    workers = max(1, int(MAX_WORKERS))
    elements_out: dict[str, dict[str, list[str]]] = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_one, page_key, content): page_key
            for page_key, content in data.items()
            if page_key in target_keys
        }
        for future in as_completed(futures):
            page_key, elements = future.result()
            elements_out[page_key] = elements

    ordered_elements = {
        key: elements_out.get(key, {"figure": [], "table": [], "algorithm": [], "equation": []})
        for key in target_keys
    }

    algorithm_total = sum(len(item.get("algorithm", [])) for item in ordered_elements.values())
    algorithm_page_count = sum(1 for item in ordered_elements.values() if len(item.get("algorithm", [])) > 0)

    element_json.parent.mkdir(parents=True, exist_ok=True)
    element_json.write_text(json.dumps(ordered_elements, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"done. model={model}")
    print(f"llm_json={llm_json}")
    print(f"element_json={element_json}")
    print(f"total_llm={len(data)}")
    print(f"total_output={len(target_keys)}")
    print(f"algorithm_total={algorithm_total}")
    print(f"algorithm_page_count={algorithm_page_count}")


def main() -> None:
    for model in MODELS:
        try:
            run_for_model(model)
        except Exception as exc:
            print(f"[process_pred] model failed: {model} | error={exc}")


if __name__ == "__main__":
    main()
