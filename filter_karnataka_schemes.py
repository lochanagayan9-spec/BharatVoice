"""Filter Karnataka government schemes from a Hugging Face MyScheme bucket."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import pymupdf
from huggingface_hub import sync_bucket

DEFAULT_BUCKET = "naviya48/gov_myscheme-bucket"
ORDERED_SECTIONS = [
    "Details",
    "Benefits",
    "Eligibility",
    "Exclusions",
    "Application Process",
    "Documents Required",
    "Frequently Asked Questions",
    "Sources And References",
]
UI_NOISE_END_MARKERS = (
    "OkWas this\nhelpful?",
    "OkWas this helpful?",
    "Was this helpful?",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\u200b", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_nav_sections(raw_text: str) -> list[str]:
    """Read the ordered section tabs listed in the MyScheme header bar."""
    head = raw_text.split("Feedback", 1)[0]
    back_idx = head.find("Back")
    if back_idx == -1:
        return [s for s in ORDERED_SECTIONS if s in raw_text]
    nav = re.sub(r"\s+", " ", head[back_idx + 4 :])
    return [sec for sec in ORDERED_SECTIONS if sec in nav]


def find_section_heading(body: str, heading: str, start_pos: int) -> int:
    """Locate the next standalone section heading in body starting at start_pos."""
    pos = start_pos
    while True:
        idx = body.find(heading, pos)
        if idx == -1:
            return -1
        after = body[idx + len(heading) : idx + len(heading) + 12]
        # Avoid matching prose occurrences like "Details of", "Benefits under", etc.
        if re.match(r"^\s+(of|for|under|to|in|and|are|is|have|will|may|can|from|regarding)\b", after, re.I):
            pos = idx + len(heading)
            continue
        return idx


def parse_karnataka_pdf(pdf_path: Path, raw_bytes: bytes) -> dict | None:
    """Return structured scheme data if the PDF belongs to Karnataka, else None."""
    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    raw_text = "\n".join(page.get_text() for page in doc).replace("\ufeff", "").replace("\u200b", "")

    elig_marker = "Check Eligibility"
    elig_idx = raw_text.find(elig_marker)
    if elig_idx == -1:
        return None

    after_marker = raw_text[elig_idx + len(elig_marker) :].lstrip()
    if not after_marker.startswith("Karnataka"):
        return None

    scheme_name = raw_text.split("Are you sure you want to sign out?", 1)[0].strip()
    scheme_name = re.sub(r"\s+", " ", scheme_name)

    body = after_marker
    for end_marker in UI_NOISE_END_MARKERS:
        if end_marker in body:
            body = body.split(end_marker, 1)[0]
            break

    nav_sections = extract_nav_sections(raw_text) or ORDERED_SECTIONS

    # Find ordered section offsets starting from the first section ("Details").
    section_positions: list[tuple[str, int]] = []
    cursor = 0
    for sec in nav_sections:
        idx = find_section_heading(body, sec, cursor)
        if idx != -1:
            section_positions.append((sec, idx))
            cursor = idx + len(sec)

    # Extract header tags sitting between "Karnataka<SchemeName>" and the first section.
    first_sec_idx = section_positions[0][1] if section_positions else len(body)
    header_chunk = re.sub(r"\s+", " ", body[len("Karnataka") : first_sec_idx]).strip()
    tags_str = header_chunk
    if header_chunk.lower().startswith(scheme_name.lower()):
        tags_str = header_chunk[len(scheme_name) :].strip()
    if tags_str.endswith("Sign in to apply"):
        tags_str = tags_str[: -len("Sign in to apply")].strip()

    sections: dict[str, str] = {}
    for i, (sec_name, start_idx) in enumerate(section_positions):
        content_start = start_idx + len(sec_name)
        content_end = section_positions[i + 1][1] if i + 1 < len(section_positions) else len(body)
        content = normalize_text(body[content_start:content_end])
        key = sec_name.lower().replace(" ", "_")
        sections[key] = content

    clean_full_text = "\n\n".join(
        f"## {sec.replace('_', ' ').title()}\n{txt}" for sec, txt in sections.items() if txt
    )

    return {
        "scheme_name": scheme_name,
        "slug": pdf_path.stem,
        "source_file": f"text_data/{pdf_path.name}",
        "state": "Karnataka",
        "tags": tags_str,
        "page_count": len(doc),
        "sha256": sha256_bytes(raw_bytes),
        "details": sections.get("details", ""),
        "benefits": sections.get("benefits", ""),
        "eligibility": sections.get("eligibility", ""),
        "exclusions": sections.get("exclusions", ""),
        "application_process": sections.get("application_process", ""),
        "documents_required": sections.get("documents_required", ""),
        "frequently_asked_questions": sections.get("frequently_asked_questions", ""),
        "sources_and_references": sections.get("sources_and_references", ""),
        "full_text": clean_full_text,
    }


def prefer_canonical_filename(name_a: str, name_b: str) -> str:
    """Prefer filenames without '(1)' or ' copy' suffixes when deduplicating."""
    def score(name: str) -> tuple[int, int, str]:
        has_copy = int(" copy" in name.lower())
        has_num = int(bool(re.search(r"\(\d+\)", name)))
        return (has_copy, has_num, len(name), name)

    return min(name_a, name_b, key=score)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Karnataka schemes from a HF bucket.")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="Hugging Face bucket ID (owner/name)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Optional HF token for private buckets")
    parser.add_argument("--source-dir", type=Path, default=None, help="Existing synced bucket directory (skips sync)")
    parser.add_argument("--work-dir", type=Path, default=Path("bucket_cache"), help="Local sync cache directory")
    parser.add_argument("--out-dir", type=Path, default=Path("karnataka_schemes"), help="Filtered output directory")
    args = parser.parse_args()

    if args.source_dir is not None:
        bucket_dir = args.source_dir
    else:
        bucket_dir = args.work_dir
        bucket_dir.mkdir(parents=True, exist_ok=True)
        sync_bucket(
            f"hf://buckets/{args.bucket}",
            str(bucket_dir),
            exclude=["* copy.pdf"],
            token=args.token,
        )

    pdf_dir = bucket_dir / "text_data"
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"Expected text_data folder in {bucket_dir}")

    by_hash: dict[str, tuple[Path, dict]] = {}
    alias_files: dict[str, list[str]] = {}

    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        raw_bytes = pdf_path.read_bytes()
        parsed = parse_karnataka_pdf(pdf_path, raw_bytes)
        if parsed is None:
            continue
        file_hash = parsed["sha256"]
        alias_files.setdefault(file_hash, []).append(parsed["source_file"])
        if file_hash not in by_hash:
            by_hash[file_hash] = (pdf_path, parsed)
        else:
            existing_path, existing_data = by_hash[file_hash]
            chosen = prefer_canonical_filename(existing_path.name, pdf_path.name)
            if chosen == pdf_path.name:
                by_hash[file_hash] = (pdf_path, parsed)

    out_dir = args.out_dir
    out_pdfs = out_dir / "pdfs"
    out_pdfs.mkdir(parents=True, exist_ok=True)

    schemes: list[dict] = []
    for file_hash, (pdf_path, record) in sorted(by_hash.items(), key=lambda kv: kv[1][1]["scheme_name"].lower()):
        dest_pdf = out_pdfs / pdf_path.name
        shutil.copy2(pdf_path, dest_pdf)
        record["bucket_url"] = f"https://huggingface.co/buckets/{args.bucket}/resolve/{record['source_file']}"
        record["duplicate_files"] = [f for f in alias_files[file_hash] if f != record["source_file"]]
        record["local_pdf"] = str(dest_pdf).replace("\\", "/")
        schemes.append(record)

    json_path = out_dir / "karnataka_schemes.json"
    json_path.write_text(json.dumps(schemes, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "scheme_name",
        "slug",
        "state",
        "tags",
        "details",
        "benefits",
        "eligibility",
        "exclusions",
        "application_process",
        "documents_required",
        "frequently_asked_questions",
        "sources_and_references",
        "source_file",
        "bucket_url",
        "local_pdf",
    ]
    csv_path = out_dir / "karnataka_schemes.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for s in schemes:
            writer.writerow({k: s.get(k, "") for k in csv_fields})

    print(f"Filtered {len(schemes)} unique Karnataka schemes -> {out_dir}")


if __name__ == "__main__":
    main()
