
import json
import re
import hashlib

import pandas as pd
import pymupdf

from pathlib import Path
from collections import Counter

from .config import DATA_DIR, PROCESSED_DATA_DIR


PAPERS_DIR = DATA_DIR / "papers"

EXTRACTED_DIR = (
    PROCESSED_DATA_DIR / "extracted_papers"
)


def clean_text(text):

    text = text.replace("\x00", "")

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


def extract_paper(pdf_path):

    pages = []
    empty_pages = []

    document_id = hashlib.sha256(
        str(
            pdf_path.relative_to(PAPERS_DIR)
        ).encode("utf-8")
    ).hexdigest()[:16]

    with pymupdf.open(pdf_path) as document:

        metadata = document.metadata or {}

        for page_index, page in enumerate(document):

            text = clean_text(
                page.get_text(
                    "text",
                    sort=True
                )
            )

            page_number = page_index + 1

            if not text:
                empty_pages.append(page_number)

            pages.append({
                "page": page_number,
                "text": text,
                "word_count": len(text.split()),
                "character_count": len(text)
            })

    total_words = sum(
        page["word_count"]
        for page in pages
    )

    total_characters = sum(
        page["character_count"]
        for page in pages
    )

    return {
        "document_id": document_id,

        "filename": pdf_path.name,

        "relative_path": str(
            pdf_path.relative_to(PAPERS_DIR)
        ),

        "metadata_title": metadata.get("title"),

        "metadata_author": metadata.get("author"),

        "file_size_mb": round(
            pdf_path.stat().st_size / (1024 ** 2),
            3
        ),

        "page_count": len(pages),

        "total_words": total_words,

        "total_characters": total_characters,

        "empty_pages": empty_pages,

        "extraction_status": (
            "success"
            if total_words > 0
            else "no_text"
        ),

        "pages": pages
    }


def save_document(record):

    output_path = EXTRACTED_DIR / (
        f"{record['document_id']}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            record,
            file,
            indent=2,
            ensure_ascii=False
        )

    return output_path


def process_collection():

    if not PAPERS_DIR.exists():

        raise FileNotFoundError(
            f"PDF directory not found: {PAPERS_DIR}"
        )

    EXTRACTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pdf_files = sorted([
        path for path in PAPERS_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    ])

    if not pdf_files:
        raise ValueError("No PDF files found.")

    print("=" * 70)
    print("SCIENTIFIC DOCUMENT COLLECTION")
    print("=" * 70)

    print("PDF files found:", len(pdf_files))

    print()

    inventory = []

    for index, pdf_path in enumerate(
        pdf_files,
        start=1
    ):

        try:

            record = extract_paper(pdf_path)

            output_path = save_document(record)

            inventory.append({
                key: value
                for key, value in record.items()
                if key != "pages"
            } | {
                "extracted_file": output_path.name
            })

            print(
                f"[{index}/{len(pdf_files)}] "
                f"{pdf_path.name} | "
                f"{record['page_count']} pages | "
                f"{record['total_words']} words | "
                f"{record['extraction_status']}"
            )

        except Exception as exc:

            inventory.append({
                "filename": pdf_path.name,
                "relative_path": str(
                    pdf_path.relative_to(PAPERS_DIR)
                ),
                "extraction_status": "failed",
                "error": type(exc).__name__
            })

            print(
                f"[{index}/{len(pdf_files)}] "
                f"{pdf_path.name} | FAILED | "
                f"{type(exc).__name__}"
            )

    # Save the complete document inventory

    inventory_path = (
        PROCESSED_DATA_DIR /
        "document_inventory.json"
    )

    with open(
        inventory_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            inventory,
            file,
            indent=2,
            ensure_ascii=False
        )

    df = pd.DataFrame(inventory)

    df.to_csv(
        PROCESSED_DATA_DIR /
        "document_inventory.csv",
        index=False,
        encoding="utf-8-sig"
    )

    successful = [
        item for item in inventory
        if item["extraction_status"] == "success"
    ]

    print("\n" + "=" * 70)
    print("DOCUMENT COLLECTION SUMMARY")
    print("=" * 70)

    print("Total PDF files:", len(pdf_files))

    for status, count in Counter(
        item["extraction_status"]
        for item in inventory
    ).items():

        print(f"{status}: {count}")

    print(
        "Total extracted pages:",
        sum(
            item["page_count"]
            for item in successful
        )
    )

    print(
        "Total extracted words:",
        sum(
            item["total_words"]
            for item in successful
        )
    )

    print(
        "Documents with empty pages:",
        sum(
            bool(item["empty_pages"])
            for item in successful
        )
    )

    filename_counts = Counter(
        item["filename"]
        for item in inventory
    )

    print(
        "Duplicate filenames:",
        sum(
            count > 1
            for count in filename_counts.values()
        )
    )

    print("\nInventory saved:", inventory_path)

    print(
        "Extracted documents:",
        EXTRACTED_DIR
    )

    return inventory


if __name__ == "__main__":
    process_collection()
