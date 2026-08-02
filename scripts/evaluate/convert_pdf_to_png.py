from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz

from .project_paths import IMG_DATA_DIR, PDF_DATA_DIR


def render_first_page(pdf_path: Path, png_path: Path, dpi: int) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_path) as doc:
        if doc.page_count < 1:
            raise RuntimeError("PDF has no pages")
        page = doc.load_page(0)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(str(png_path))


def convert_one(pdf_path: Path, out_dir: Path, dpi: int, overwrite: bool) -> tuple[str, str]:
    png_path = out_dir / f"{pdf_path.stem}.png"
    if png_path.exists() and not overwrite:
        return ("skipped", pdf_path.name)
    render_first_page(pdf_path, png_path, dpi)
    return ("converted", pdf_path.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert first page of PDF files to PNG")
    parser.add_argument("--dpi", type=int, default=200, help="PNG render DPI")
    parser.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 8)))
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG files")
    parser.add_argument("--limit", type=int, default=0, help="Convert only first N PDFs (0=all)")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DATA_DIR, help="Source PDF directory")
    parser.add_argument("--img-dir", type=Path, default=IMG_DATA_DIR, help="Output PNG directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdf_dir: Path = args.pdf_dir
    img_dir: Path = args.img_dir
    dpi: int = args.dpi
    workers: int = max(1, args.workers)
    overwrite: bool = args.overwrite
    limit: int = max(0, args.limit)

    if not pdf_dir.exists():
        raise RuntimeError(f"PDF directory not found: {pdf_dir}")
    img_dir.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if limit > 0:
        pdf_paths = pdf_paths[:limit]
    total = len(pdf_paths)
    print(f"start: total={total}, workers={workers}, dpi={dpi}, overwrite={overwrite}")
    if total == 0:
        return

    converted = 0
    skipped = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_to_path = {pool.submit(convert_one, p, img_dir, dpi, overwrite): p for p in pdf_paths}
        for idx, fut in enumerate(as_completed(fut_to_path), start=1):
            try:
                status, name = fut.result()
                if status == "converted":
                    converted += 1
                else:
                    skipped += 1
            except Exception as exc:
                failed += 1
                name = fut_to_path[fut].name
                print(f"failed: {name}, error={exc}")
            if idx % 50 == 0 or idx == total:
                print(
                    f"progress {idx}/{total} | converted={converted}, skipped={skipped}, failed={failed}"
                )

    print(f"done: total={total}, converted={converted}, skipped={skipped}, failed={failed}")


if __name__ == "__main__":
    main()
