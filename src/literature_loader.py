
import pandas as pd
import json

from .config import DATA_DIR, PROCESSED_DATA_DIR


LITERATURE_PATH = DATA_DIR / "AI Engineering Literature.xlsx"


def load_literature(path=LITERATURE_PATH):

    # The first Excel row contains the document heading.
    # The second row contains the actual column names.

    df = pd.read_excel(
        path,
        sheet_name="Sheet1",
        header=1,
        engine="openpyxl"
    )

    # Standardize column names
    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    df = df.rename(columns={
        "num": "paper_id"
    })

    required_columns = [
        "paper_id",
        "title",
        "url",
        "category"
    ]

    df = df[required_columns].copy()

    # Remove incomplete records
    df = df.dropna(
        subset=required_columns
    )

    # Standardize data types
    df["paper_id"] = pd.to_numeric(
        df["paper_id"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["paper_id"]
    )

    df["paper_id"] = df["paper_id"].astype(int)

    # Remove leading and trailing whitespace
    for column in ["title", "url", "category"]:

        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
        )

    # Remove empty strings
    for column in ["title", "url", "category"]:

        df = df[df[column] != ""]

    # Normalized title for duplicate detection
    df["normalized_title"] = (
        df["title"]
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    return df.reset_index(drop=True)


def analyze_literature(df):

    print("=" * 60)
    print("LITERATURE DATASET ANALYSIS")
    print("=" * 60)

    print("Total literature entries:", len(df))

    print(
        "Unique paper titles:",
        df["normalized_title"].nunique()
    )

    print(
        "Unique paper IDs:",
        df["paper_id"].nunique()
    )

    print(
        "Number of categories:",
        df["category"].nunique()
    )

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 60)

    print(df["category"].value_counts().to_string())

    # Detect duplicated paper titles
    duplicate_titles = df[
        df.duplicated(
            subset=["normalized_title"],
            keep=False
        )
    ]

    print("\nDUPLICATED PAPER TITLES")
    print("-" * 60)

    if duplicate_titles.empty:

        print("No duplicated titles.")

    else:

        print(
            duplicate_titles[
                ["paper_id", "title", "category"]
            ].to_string(index=False)
        )

    # Detect duplicated numeric IDs
    duplicate_ids = df[
        df.duplicated(
            subset=["paper_id"],
            keep=False
        )
    ]

    print("\nDUPLICATED PAPER IDs")
    print("-" * 60)

    if duplicate_ids.empty:

        print("No duplicated IDs.")

    else:

        print(
            duplicate_ids[
                ["paper_id", "title"]
            ].to_string(index=False)
        )


def prepare_unique_catalogue(df):

    # Preserve category memberships of papers
    # appearing in more than one category.

    catalogue = []

    for _, group in df.groupby(
        "normalized_title",
        sort=False
    ):

        first = group.iloc[0]

        record = {
            "paper_id": int(first["paper_id"]),

            "paper_ids": [
                int(value)
                for value in group["paper_id"].unique()
            ],

            "title": first["title"],

            "url": first["url"],

            "urls": group["url"].unique().tolist(),

            "categories": (
                group["category"]
                .unique()
                .tolist()
            )
        }

        catalogue.append(record)

    return catalogue


def save_catalogue(df, catalogue):

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        PROCESSED_DATA_DIR /
        "literature_catalogue.csv"
    )

    json_path = (
        PROCESSED_DATA_DIR /
        "literature_catalogue.json"
    )

    df.drop(
        columns=["normalized_title"]
    ).to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            catalogue,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nCatalogue saved successfully.")

    print("CSV:", csv_path)
    print("JSON:", json_path)


def main():

    df = load_literature()

    analyze_literature(df)

    catalogue = prepare_unique_catalogue(df)

    save_catalogue(df, catalogue)

    print("\nUnique catalogue records:", len(catalogue))


if __name__ == "__main__":
    main()
