import time
import zipfile
from pathlib import Path

import requests

from .project_paths import PDF_DATA_DIR, PDF_MINERU_DIR

TOKEN = ""
API_BASE = "https://mineru.net/api/v4"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json",
}
BATCH_SIZE = 30
POLL_INTERVAL = 10
MAX_RETRY_ROUNDS = 5
KEEP_ZIPS = False


def list_pdfs(input_dir: Path):
    return sorted(path.name for path in input_dir.glob("*.pdf"))


def has_result_artifact(output_dir: Path, pdf_name: str):
    stem = Path(pdf_name).stem
    zip_path = output_dir / f"{stem}.zip"
    extracted_dir = output_dir / stem
    return zip_path.exists() or extracted_dir.exists()


def count_ready_pdfs(input_dir: Path, output_dir: Path):
    return sum(
        1
        for name in list_pdfs(input_dir)
        if has_result_artifact(output_dir, name)
    )


def get_pending_pdfs(input_dir: Path, output_dir: Path):
    pending = []
    for name in list_pdfs(input_dir):
        if has_result_artifact(output_dir, name):
            continue
        pending.append(name)
    return pending


def apply_upload_urls(filenames):
    payload = {
        "enable_formula": True,
        "enable_table": True,
        "language": "en",
        "model_version": "pipeline",
        "files": [{"name": name, "is_ocr": False} for name in filenames],
    }
    response = requests.post(f"{API_BASE}/file-urls/batch", headers=HEADERS, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    if data.get("code") != 0:
        raise RuntimeError(f"apply_upload_urls failed: {data}")
    batch = data["data"]
    return batch["batch_id"], batch["file_urls"]


def upload_file(put_url, file_path: Path):
    with file_path.open("rb") as handle:
        response = requests.put(put_url, data=handle, timeout=300)
    if response.status_code not in (200, 201):
        raise RuntimeError(f"upload_file failed: {file_path}")


def poll_batch_result(batch_id, expected_count, poll_interval, total_count: int, base_done: int):
    url = f"{API_BASE}/extract-results/batch/{batch_id}"
    while True:
        response = requests.get(url, headers=HEADERS, timeout=120)
        if response.status_code != 200:
            time.sleep(poll_interval)
            continue

        data = response.json()
        if data.get("code") != 0:
            time.sleep(poll_interval)
            continue

        results = data["data"]["extract_result"]
        done = [item for item in results if item["state"] == "done"]
        failed = [item for item in results if item["state"] == "failed"]
        running = [
            item for item in results
            if item["state"] in ("running", "pending", "waiting-file", "converting")
        ]

        progress = base_done + len(done) + len(failed)
        print(
            f"[gt-mineru] progress={progress}/{total_count} "
            f"(current_batch: done={len(done)} failed={len(failed)} running={len(running)})"
        )

        if len(done) + len(failed) >= expected_count:
            return results

        time.sleep(poll_interval)


def download_result_zip(zip_url, output_path: Path):
    response = requests.get(zip_url, stream=True, timeout=300)
    response.raise_for_status()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                handle.write(chunk)


def unzip_all(output_dir: Path, keep_zips: bool):
    zip_files = sorted(output_dir.glob("*.zip"))
    for zip_path in zip_files:
        target_dir = output_dir / zip_path.stem
        if target_dir.exists():
            print(f"skip unzip existing: {target_dir}")
            continue
        with zipfile.ZipFile(zip_path, "r") as handle:
            handle.extractall(target_dir)
        if not keep_zips:
            zip_path.unlink()
        print(f"unzipped {zip_path.name} -> {target_dir.name}")


def process_batch(batch_files, input_dir: Path, output_dir: Path, poll_interval: int, total_count: int):
    batch_id, file_urls = apply_upload_urls(batch_files)
    for name, put_url in zip(batch_files, file_urls):
        upload_file(put_url, input_dir / name)

    base_done = count_ready_pdfs(input_dir, output_dir)
    results = poll_batch_result(
        batch_id=batch_id,
        expected_count=len(batch_files),
        poll_interval=poll_interval,
        total_count=total_count,
        base_done=base_done,
    )

    name_to_result = {item["file_name"]: item for item in results}
    failed = []

    for name in batch_files:
        result = name_to_result.get(name)
        if not result or result.get("state") != "done":
            failed.append(name)
            continue

        zip_url = result.get("full_zip_url")
        if not zip_url:
            failed.append(name)
            continue

        output_zip = output_dir / f"{Path(name).stem}.zip"
        download_result_zip(zip_url, output_zip)
        print(f"[gt-mineru] saved {output_zip}")

    return failed


def ensure_all_results(
    input_dir: Path,
    output_dir: Path,
    batch_size: int,
    poll_interval: int,
    max_retry_rounds: int,
    keep_zips: bool,
):
    if not input_dir.exists():
        raise FileNotFoundError(f"missing input dir: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    all_pdfs = list_pdfs(input_dir)
    if not all_pdfs:
        print(f"no pdf files found in {input_dir}")
        return

    total_count = len(all_pdfs)
    retry_round = 0
    while retry_round < max_retry_rounds:
        pending = get_pending_pdfs(input_dir, output_dir)
        if not pending:
            break

        retry_round += 1
        ready_now = count_ready_pdfs(input_dir, output_dir)
        print(
            f"[gt-mineru] retry round {retry_round}/{max_retry_rounds}, "
            f"progress={ready_now}/{total_count}, pending={len(pending)}"
        )

        failed_this_round = []
        for index in range(0, len(pending), batch_size):
            batch = pending[index:index + batch_size]
            try:
                failed_this_round.extend(
                    process_batch(
                        batch_files=batch,
                        input_dir=input_dir,
                        output_dir=output_dir,
                        poll_interval=poll_interval,
                        total_count=total_count,
                    )
                )
            except Exception as exc:
                failed_this_round.extend(batch)
                print(f"[gt-mineru] batch failed: {batch} error={exc}")

        still_pending = get_pending_pdfs(input_dir, output_dir)
        if still_pending and set(still_pending) == set(failed_this_round):
            print(f"[gt-mineru] unresolved after round {retry_round}: {len(still_pending)}")

    pending = get_pending_pdfs(input_dir, output_dir)
    if pending:
        raise RuntimeError(
            "missing MinerU results after retries: "
            f"{len(pending)} files. sample={pending[:5]}"
        )

    unzip_all(output_dir, keep_zips=keep_zips)
    print(f"[gt-mineru] all MinerU results ready in {output_dir}")


def main():
    print(f"[gt-mineru] input_dir={PDF_DATA_DIR} output_dir={PDF_MINERU_DIR}")
    ensure_all_results(
        input_dir=PDF_DATA_DIR,
        output_dir=PDF_MINERU_DIR,
        batch_size=BATCH_SIZE,
        poll_interval=POLL_INTERVAL,
        max_retry_rounds=MAX_RETRY_ROUNDS,
        keep_zips=KEEP_ZIPS,
    )


if __name__ == "__main__":
    main()
