import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from openai import OpenAI
from .project_paths import CADP_DATA_DIR, CADP_DATA_JSON, IMG_DATA_DIR, OUTPUT_DIR
import base64

def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

MODELS = []
BASE_URL = ""
API_KEY = ""


PAGE_SUFFIX_RE = re.compile(r"(.*)_page\d+$", re.IGNORECASE)

PROMPT_TEMPLATE = r"""I will provide a screenshot of a single-page academic paper. Please convert it according to the following requirements.

[General Rules]
- You may output a brief thinking process, but you must output three code blocks in this fixed order: Python first, then a package block, then LaTeX.
- If there are no charts in the screenshot, the Python code block should contain only a single comment line: # No charts detected.
- The overall LaTeX format template has been provided externally. I will compile it using pdflatex. Determine whether any additional packages are needed to reliably reproduce the page content. If needed, output them in a package block. Try to use existing packages whenever possible.
- The LaTeX code block must contain only the body content between \begin{document} and \end{document}. It is strictly forbidden to output the LaTeX preamble in the LaTeX code block (such as \documentclass or \usepackage).
- Any additional packages, if needed, must be placed only in the package block, not in the LaTeX code block.
- Do not output \begin{document} or \end{document} themselves. Ignore headers, footers, page numbers, and similar information. Don't add any extra content. Don't use multi-column formatting in the main text code.

Figure:
* First determine whether there are any charts in the screenshot. If so, convert all figures/subfigures appearing in the screenshot into Python code for reproduction.
* If the data or parameters in a figure are not fully specified, reasonable approximations may be made.
* The code should use savefig to save the images to the current directory.
* File names should be fig1.pdf, fig2.pdf, ... (in the order they appear in the screenshot: top to bottom, left to right).
* If the original figure contains multiple subfigures within one Figure, you may choose:
    * Option A: save each subfigure separately as one fig{i}.pdf
    * Option B: reproduce them in Python as one combined figure with multiple subplots, and save it as one fig{i}.pdf
    * The chosen option must be explained in the Thinking Process, and the LaTeX figure inclusion must correspond to it.

All content other than figures (layout, text, tables, pseudo-code, formulas, etc.):
* Convert it into LaTeX code, preserving the original structure, hierarchy, and layout as much as possible.
* Use standard LaTeX math environments for mathematical formulas, and reproduce algorithms (pseudo-code).
* Use LaTeX table environments for tables, preserving alignment, borders, and captions as much as possible.
* The LaTeX must include code for inserting the images, and the paths and file names must exactly match the Python output.

The following packages are included in the template:
<<<USEPACKAGE_BLOCK>>>

Output format:
(Thinking Process)

```python
# Complete runnable Python code
```

(Thinking Process)

```package
% Leave this block empty if no additional packages are needed.
\usepackage{package_name}
```

```latex
% LaTeX body code
```
"""


def print_now(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def infer_arxiv_id(key: str, value: dict) -> str:
    arxiv_id = str(value.get("arxivid", "")).strip()
    if arxiv_id:
        return arxiv_id
    m = PAGE_SUFFIX_RE.match(key)
    return m.group(1) if m else key


def extract_usepackages_from_mainflat(mainflat_path: Path) -> str:
    if not mainflat_path.exists():
        return ""

    text = mainflat_path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = text.replace("\n", " ")

    pattern = re.compile(
        r"\\(?:usepackage|RequirePackage|documentclass)\s*(?:\[[^\]]*?\]\s*)?\{[^{}]*?\}",
        re.DOTALL,
    )

    seen = set()
    out = []
    for m in pattern.finditer(text):
        s = " ".join(m.group(0).split())
        if s not in seen:
            seen.add(s)
            out.append(s)

    return "\n".join(out)

def call_model(client: OpenAI, model: str, image_path: Path, prompt_text: str) -> str:
    img_b64 = encode_image_to_base64(str(image_path))

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}"
                    },
                },
            ],
        }
    ]

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    try:
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"empty content; raw response={resp}")
        return content
    except Exception as e:
        raise RuntimeError(f"response parse failed: {e}; raw response={resp}")



@dataclass
class Task:
    key: str
    arxiv_id: str
    image_path: Path
    prompt: str


def run_one(task: Task, api_key: str, base_url: str, model: str) -> tuple[str, str, bool, str]:
    client = OpenAI(
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        timeout=600,
        max_retries=1,
    )

    try:
        content = call_model(
            client=client,
            model=model,
            image_path=task.image_path,
            prompt_text=task.prompt,
        )
        return task.key, task.arxiv_id, True, content or ""
    except Exception as e:
        return task.key, task.arxiv_id, False, f"ERROR: {e}"


def run_for_model(model: str, api_key: str, base_url: str, data: dict, max_workers: int = 128) -> None:
    out_dir = Path(OUTPUT_DIR) / model
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "llm_result.json"

    existing_results: dict[str, str] = {}
    if out_path.exists():
        try:
            existing_results = json.loads(out_path.read_text(encoding="utf-8"))
            if not isinstance(existing_results, dict):
                existing_results = {}
        except Exception:
            existing_results = {}

    pending_tasks: list[Task] = []
    missing_images = 0
    single_type_skipped = 0
    cached_skipped = 0
    retry_error_count = 0

    for key, value in data.items():
        if not isinstance(value, dict):
            continue

        sample_types = value.get("type")
        if isinstance(sample_types, (list, tuple, set)) and len(sample_types) == 1:
            single_type_skipped += 1
            continue

        old_result = existing_results.get(key)
        if isinstance(old_result, str):
            should_rerun = (old_result == "") or old_result.startswith("ERROR:")
            if should_rerun:
                retry_error_count += 1
            else:
                cached_skipped += 1
                continue

        page_path = str(value.get("page_path", "")).strip()
        if not page_path:
            continue

        image_name = Path(page_path).with_suffix(".png").name
        image_path = (Path(IMG_DATA_DIR) / image_name).resolve()
        if not image_path.exists():
            missing_images += 1
            continue

        arxiv_id = infer_arxiv_id(key, value)
        usepkgs = extract_usepackages_from_mainflat(Path(CADP_DATA_DIR) / key / "main_flat.tex")
        prompt = PROMPT_TEMPLATE.replace("<<<USEPACKAGE_BLOCK>>>", usepkgs)
        pending_tasks.append(
            Task(key=key, arxiv_id=arxiv_id, image_path=image_path, prompt=prompt)
        )
    
    tasks = pending_tasks
    total_pending = len(tasks)

    print_now(
        f"Model={model}, pending_all={len(pending_tasks)}, "
        f"single_type_skipped={single_type_skipped}, missing_images={missing_images}, "
        f"run_first={total_pending}, max_workers={max_workers}"
    )
    results: dict[str, str] = dict(existing_results)
    arxiv_total = Counter(t.arxiv_id for t in tasks)
    done_by_arxiv = Counter()
    finished_arxiv = set()
    completed = 0

    def maybe_mark_arxiv_done(arxiv_id: str) -> None:
        if arxiv_id not in finished_arxiv and done_by_arxiv[arxiv_id] >= arxiv_total[arxiv_id]:
            finished_arxiv.add(arxiv_id)
            print_now(f"[ARXIV DONE][{model}] {arxiv_id}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(run_one, t, api_key, base_url, model) for t in tasks]
        for fut in as_completed(futs):
            key, arxiv_id, ok, text = fut.result()
            results[key] = text
            completed += 1
            done_by_arxiv[arxiv_id] += 1
            status = "SUCCESS" if ok else "FAILED"
            print_now(f"[{model}][{status}] {key} ({completed}/{total_pending})")
            maybe_mark_arxiv_done(arxiv_id)

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_now(f"[{model}] Done. Output: {out_path}")


def main() -> None:
    max_workers = 64
    models = MODELS
    data = json.loads(Path(CADP_DATA_JSON).read_text(encoding="utf-8"))

    for model in models:
        print_now(f"========== START MODEL: {model} ==========")
        run_for_model(
            model=model,
            api_key=API_KEY,
            base_url=BASE_URL,
            data=data,
            max_workers=max_workers,
        )
        print_now(f"========== END MODEL: {model} ==========")


if __name__ == "__main__":
    main()
