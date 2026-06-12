"""
Download and convert Chinese evaluation datasets to JSONL format.

Zero-shot (NLU Track):
  - ZhoBLiMP (chinese-babylm-org/zhoblimp): Chinese minimal pairs
  - XCOMPS-ZH (chinese-babylm-org/xcomps-zh): Chinese conceptual property
    minimal pairs

Zero-shot (Hanzi Track):
  - hanzi-structure (chinese-babylm-org/hanzi-structure): open
    character structure minimal pairs
  - hanzi-pinyin (chinese-babylm-org/hanzi-pinyin): open character
    phonology minimal pairs
  - hanzi-final (chinese-babylm-org/hanzi-final): hidden character
    structure and phonology minimal pairs

Cog Track:
  - CogBench fMRI (zhiheng-qian/cogbench): fMRI brain data for ridge regression

Fine-tuning (CLUE):
  - AFQMC: sentence similarity
  - OCNLI: natural language inference
  - TNEWS: news topic classification
  - CLUEWSC2020: pronoun disambiguation
    - C3: multiple-choice reading comprehension
    - diagnostic_nli: OCNLI-trained NLI evaluated on hidden NLI diagnostics

Usage:
    python prepare_chinese_data.py [--output_dir evaluation_data]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import tarfile
import unicodedata

from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files


def write_jsonl(data: list[dict], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(data)} examples to {path}")


# ──────────────────────────────────────────────
# ZhoBLiMP  (NLU Track)
# ──────────────────────────────────────────────

def prepare_zhoblimp(output_dir: pathlib.Path) -> None:
    """Download ZhoBLiMP from HuggingFace and extract each paradigm as a JSONL file."""
    print("=== ZhoBLiMP ===")
    full_dir = output_dir / "full_eval" / "zhoblimp"
    fast_dir = output_dir / "fast_eval" / "zhoblimp"

    repo_id = "chinese-babylm-org/zhoblimp"
    print(f"  Loading from {repo_id} ...")
    paradigm_count = 0

    for filename in list_repo_files(repo_id, repo_type="dataset"):
        if not filename.endswith(".jsonl"):
            continue
        paradigm_name = pathlib.Path(filename).stem
        local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")

        rows = []
        with open(local_path, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                rows.append({
                    "sentence_good": item["sentence_good"],
                    "sentence_bad": item["sentence_bad"],
                    "UID": item.get("UID", paradigm_name),
                    "phenomenon": item.get("phenomenon", paradigm_name),
                })

        write_jsonl(rows, full_dir / f"{paradigm_name}.jsonl")
        write_jsonl(rows[:100], fast_dir / f"{paradigm_name}.jsonl")
        paradigm_count += 1

    print(f"  Processed {paradigm_count} paradigms")


# ──────────────────────────────────────────────
# XCOMPS-ZH  (NLU Track)
# ──────────────────────────────────────────────

def _suffix_after_prefix(sentence: str, prefix: str, fallback: str) -> str:
    """Return the sentence suffix after *prefix*, preserving punctuation."""
    if sentence.startswith(prefix):
        suffix = sentence[len(prefix):]
        if suffix:
            return suffix
    return fallback


def prepare_xcomps_zh(output_dir: pathlib.Path) -> None:
    """Download XCOMPS-ZH from HuggingFace and write as JSONL."""
    print("=== XCOMPS-ZH ===")
    full_dir = output_dir / "full_eval" / "xcomps_zh"
    fast_dir = output_dir / "fast_eval" / "xcomps_zh"

    repo_id = "chinese-babylm-org/xcomps-zh"
    print(f"  Loading from {repo_id} ...")
    parquet_path = hf_hub_download(
        repo_id=repo_id,
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    ds = load_dataset("parquet", data_files={"train": parquet_path}, split="train")

    rows = []
    for item in ds:
        acceptable_sent = item["acceptable_sent"]
        unacceptable_sent = item["unacceptable_sent"]
        acceptable_concept = item["acceptable_concept"]
        unacceptable_concept = item["unacceptable_concept"]
        prop = item["property"]
        rows.append({
            "sentence_good": acceptable_sent,
            "sentence_bad": unacceptable_sent,
            "completion_good": _suffix_after_prefix(
                acceptable_sent, acceptable_concept, prop,
            ),
            "completion_bad": _suffix_after_prefix(
                unacceptable_sent, unacceptable_concept, prop,
            ),
            "prefix_good": acceptable_concept,
            "prefix_bad": unacceptable_concept,
            "acceptable_concept": acceptable_concept,
            "unacceptable_concept": unacceptable_concept,
            "property": prop,
            "negative_sample_type": item.get("negative_sample_type", "xcomps_zh"),
            "similarity": item.get("similarity"),
            "UID": item.get("negative_sample_type", "xcomps_zh"),
            "phenomenon": "xcomps_zh",
        })

    write_jsonl(rows, full_dir / "xcomps_zh.jsonl")
    write_jsonl(rows[:100], fast_dir / "xcomps_zh.jsonl")


# ──────────────────────────────────────────────
# Hanzi Track
# ──────────────────────────────────────────────

def prepare_hanzi_structure(output_dir: pathlib.Path) -> None:
    """Download open hanzi-structure data from HuggingFace and write as JSONL."""
    print("=== Hanzi Structure ===")
    full_dir = output_dir / "full_eval" / "hanzi_structure"
    fast_dir = output_dir / "fast_eval" / "hanzi_structure"

    repo_id = "chinese-babylm-org/hanzi-structure"
    print(f"  Loading from {repo_id} ...")
    path = hf_hub_download(
        repo_id=repo_id,
        filename="hanzi_structure_open.jsonl",
        repo_type="dataset",
    )
    with open(path, encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]

    rows = []
    for item in raw:
        rows.append({
            "sentence_good": item["sentence_good"],
            "sentence_bad": item["sentence_bad"],
            "UID": item["task"],
            "phenomenon": item["meta_structure"],
        })

    write_jsonl(rows, full_dir / "hanzi_structure.jsonl")
    write_jsonl(rows[:100], fast_dir / "hanzi_structure.jsonl")


def prepare_hanzi_pinyin(output_dir: pathlib.Path) -> None:
    """Download open hanzi-pinyin data from HuggingFace and write as JSONL."""
    print("=== Hanzi Pinyin ===")
    full_dir = output_dir / "full_eval" / "hanzi_pinyin"
    fast_dir = output_dir / "fast_eval" / "hanzi_pinyin"

    repo_id = "chinese-babylm-org/hanzi-pinyin"
    print(f"  Loading from {repo_id} ...")
    path = hf_hub_download(
        repo_id=repo_id,
        filename="hanzi_pinyin_open_2000.jsonl",
        repo_type="dataset",
    )
    with open(path, encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]

    rows = []
    for item in raw:
        rows.append({
            "sentence_good": item["sentence_good"],
            "sentence_bad": item["sentence_bad"],
            "UID": item["condition"],
            "phenomenon": item["condition"],
        })

    write_jsonl(rows, full_dir / "hanzi_pinyin.jsonl")
    write_jsonl(rows[:100], fast_dir / "hanzi_pinyin.jsonl")


def prepare_hanzi_structure_hidden(output_dir: pathlib.Path) -> None:
    """Download hidden hanzi-structure data from HuggingFace and write as JSONL."""
    print("=== Hanzi Structure Hidden ===")
    full_dir = output_dir / "full_eval" / "hanzi_structure_hidden"
    fast_dir = output_dir / "fast_eval" / "hanzi_structure_hidden"

    repo_id = "chinese-babylm-org/hanzi-final"
    print(f"  Loading from {repo_id} ...")
    path = hf_hub_download(
        repo_id=repo_id,
        filename="hanzi_structure_hidden.jsonl",
        repo_type="dataset",
    )
    with open(path, encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]

    rows = []
    for item in raw:
        rows.append({
            "sentence_good": item["sentence_good"],
            "sentence_bad": item["sentence_bad"],
            "UID": item["task"],
            "phenomenon": item["meta_structure"],
        })

    write_jsonl(rows, full_dir / "hanzi_structure_hidden.jsonl")
    write_jsonl(rows[:100], fast_dir / "hanzi_structure_hidden.jsonl")


def prepare_hanzi_pinyin_hidden(output_dir: pathlib.Path) -> None:
    """Download hidden hanzi-pinyin data from HuggingFace and write as JSONL."""
    print("=== Hanzi Pinyin Hidden ===")
    full_dir = output_dir / "full_eval" / "hanzi_pinyin_hidden"
    fast_dir = output_dir / "fast_eval" / "hanzi_pinyin_hidden"

    repo_id = "chinese-babylm-org/hanzi-final"
    print(f"  Loading from {repo_id} ...")
    path = hf_hub_download(
        repo_id=repo_id,
        filename="hanzi_pinyin_hidden_2000.jsonl",
        repo_type="dataset",
    )
    with open(path, encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]

    rows = []
    for item in raw:
        rows.append({
            "sentence_good": item["sentence_good"],
            "sentence_bad": item["sentence_bad"],
            "UID": item["condition"],
            "phenomenon": item["condition"],
        })

    write_jsonl(rows, full_dir / "hanzi_pinyin_hidden.jsonl")
    write_jsonl(rows[:100], fast_dir / "hanzi_pinyin_hidden.jsonl")


# ──────────────────────────────────────────────
# CogBench  (Cog Track)
# ──────────────────────────────────────────────

COGBENCH_REPO = "chinese-babylm-org/cogbench-full"
COGBENCH_DIR = "cogbench-fmri-final"
COGBENCH_ARCHIVE = "cogbench-fmri-full.tar.gz"
COGBENCH_ARCHIVE_ROOT = "cogbench-fmri-full"
COGBENCH_SPLITS = ("train", "dev", "test")


def _cogbench_split_ready(split_dir: pathlib.Path) -> bool:
    if not split_dir.is_dir():
        return False
    if not (split_dir / "word").is_dir():
        return False
    if not (split_dir / "word_fmri").is_dir():
        return False
    return (split_dir / "fmri").is_dir() or (split_dir / "fmri-selected").is_dir()


def _normalize_cogbench_layout(dest_dir: pathlib.Path) -> None:
    for split_name in COGBENCH_SPLITS:
        split_dir = dest_dir / split_name
        legacy_fmri_dir = split_dir / "fmri-selected"
        fmri_dir = split_dir / "fmri"
        if legacy_fmri_dir.is_dir() and not fmri_dir.exists():
            legacy_fmri_dir.rename(fmri_dir)


def _has_prepared_cogbench_layout(dest_dir: pathlib.Path) -> bool:
    required_splits = ("train", "dev")
    return all(_cogbench_split_ready(dest_dir / split_name) for split_name in required_splits)


def prepare_cogbench(output_dir: pathlib.Path) -> None:
    """Download CogBench archive from HuggingFace and normalize its layout."""
    print("=== CogBench ===")
    dest_dir = output_dir / COGBENCH_DIR

    _normalize_cogbench_layout(dest_dir)
    if _has_prepared_cogbench_layout(dest_dir):
        print(f"  {dest_dir} already exists, skipping download.")
        return

    print(f"  Downloading archive {COGBENCH_ARCHIVE} from {COGBENCH_REPO} ...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = hf_hub_download(
        repo_id=COGBENCH_REPO,
        filename=COGBENCH_ARCHIVE,
        repo_type="dataset",
    )
    print(f"  Extracting {COGBENCH_ARCHIVE} into {dest_dir} ...")
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.name == COGBENCH_ARCHIVE_ROOT:
                continue
            member.name = member.name.removeprefix(f"{COGBENCH_ARCHIVE_ROOT}/")
            archive.extract(member, dest_dir)
    _normalize_cogbench_layout(dest_dir)

    if not _has_prepared_cogbench_layout(dest_dir):
        raise FileNotFoundError(
            f"Downloaded CogBench data is missing required split directories under {dest_dir}"
        )

    print(f"  Done: {dest_dir}")


# ──────────────────────────────────────────────
# CLUE fine-tuning tasks
# ──────────────────────────────────────────────

def prepare_afqmc(output_dir: pathlib.Path) -> None:
    """AFQMC: sentence similarity, 2 labels."""
    print("=== AFQMC ===")
    clue_dir = output_dir / "full_eval" / "clue"

    for split_name, out_name in [("train", "afqmc.train"), ("validation", "afqmc.valid")]:
        ds = load_dataset("clue", "afqmc", split=split_name)
        rows = []
        for item in ds:
            rows.append({
                "sentence1": item["sentence1"],
                "sentence2": item["sentence2"],
                "label": item["label"],
            })
        write_jsonl(rows, clue_dir / f"{out_name}.jsonl")


def prepare_ocnli(output_dir: pathlib.Path) -> None:
    """OCNLI: NLI, 3 labels (0=neutral, 1=entailment, 2=contradiction)."""
    print("=== OCNLI ===")
    clue_dir = output_dir / "full_eval" / "clue"

    for split_name, out_name in [("train", "ocnli.train"), ("validation", "ocnli.valid")]:
        ds = load_dataset("clue", "ocnli", split=split_name)
        rows = []
        for item in ds:
            # Skip examples with label -1 (unlabeled)
            if item["label"] == -1:
                continue
            rows.append({
                "sentence1": item["sentence1"],
                "sentence2": item["sentence2"],
                "label": item["label"],
            })
        write_jsonl(rows, clue_dir / f"{out_name}.jsonl")


NLI_LABEL_MAP = {
    "neutral": 0,
    "entailment": 1,
    "contradiction": 2,
}

DIAGNOSTIC_NLI_REPO = "chinese-babylm-org/NLI-hidden"
DIAGNOSTIC_NLI_FILE = "diagnostics-new-with-categories.json"


def _load_hf_json_records(repo_id: str, filename: str) -> list[dict]:
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    payload = pathlib.Path(path).read_text(encoding="utf-8")

    stripped = payload.lstrip()
    if stripped.startswith("["):
        data = json.loads(payload)
        return data if isinstance(data, list) else [data]

    records = []
    for line in payload.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _normalize_nli_label(label: str | int) -> int:
    if isinstance(label, int):
        return label
    return NLI_LABEL_MAP[label.strip().lower()]


def prepare_diagnostic_nli(output_dir: pathlib.Path) -> None:
    """Diagnostic NLI: train on OCNLI train, evaluate on hidden NLI diagnostics."""
    print("=== Diagnostic NLI ===")
    clue_dir = output_dir / "full_eval" / "clue"

    train_rows = []
    for item in load_dataset("clue", "ocnli", split="train"):
        if item["label"] == -1:
            continue
        train_rows.append({
            "sentence1": item["sentence1"],
            "sentence2": item["sentence2"],
            "label": item["label"],
        })
    write_jsonl(train_rows, clue_dir / "diagnostic_nli.train.jsonl")

    valid_rows = []
    for item in _load_hf_json_records(DIAGNOSTIC_NLI_REPO, DIAGNOSTIC_NLI_FILE):
        valid_rows.append({
            "sentence1": item["sentence1"],
            "sentence2": item["sentence2"],
            "label": _normalize_nli_label(item["label"]),
            "phenomenon": item.get("phenomenon"),
            "source": item.get("source"),
            "seed_word": item.get("seed_word"),
        })
    write_jsonl(valid_rows, clue_dir / "diagnostic_nli.valid.jsonl")


def prepare_tnews(output_dir: pathlib.Path) -> None:
    """TNEWS: news topic classification, 15 labels."""
    print("=== TNEWS ===")
    clue_dir = output_dir / "full_eval" / "clue"

    for split_name, out_name in [("train", "tnews.train"), ("validation", "tnews.valid")]:
        ds = load_dataset("clue", "tnews", split=split_name)
        # Build a mapping from original label codes to 0-indexed labels
        label_set = sorted(set(item["label"] for item in ds))
        label_map = {orig: idx for idx, orig in enumerate(label_set)}
        rows = []
        for item in ds:
            rows.append({
                "sentence": item["sentence"],
                "label": label_map[item["label"]],
            })
        write_jsonl(rows, clue_dir / f"{out_name}.jsonl")


def prepare_cluewsc2020(output_dir: pathlib.Path) -> None:
    """CLUEWSC2020: pronoun disambiguation, 2 labels.
    Flattens nested target dict to top-level span fields.
    """
    print("=== CLUEWSC2020 ===")
    clue_dir = output_dir / "full_eval" / "clue"

    for split_name, out_name in [("train", "cluewsc2020.train"), ("validation", "cluewsc2020.valid")]:
        ds = load_dataset("clue", "cluewsc2020", split=split_name)
        rows = []
        for item in ds:
            target = item["target"]
            rows.append({
                "text": item["text"],
                "span1_text": target["span1_text"],
                "span2_text": target["span2_text"],
                "label": item["label"],
            })
        write_jsonl(rows, clue_dir / f"{out_name}.jsonl")


def _normalize_c3_label(item: dict) -> int:
    label = item.get("label", item.get("answer"))
    if isinstance(label, int):
        return label
    if isinstance(label, str):
        label = label.strip()
        choices = item.get("choice", [])
        if label in choices:
            return choices.index(label)
        if label.isdigit():
            try:
                return int(label)
            except ValueError:
                if len(label) == 1:
                    numeric_value = unicodedata.numeric(label, None)
                    if numeric_value is not None and numeric_value.is_integer():
                        return int(numeric_value) - 1
        if len(label) == 1 and label.upper() in "ABCD":
            return ord(label.upper()) - ord("A")
    raise ValueError(f"Unsupported C3 label format: {label!r}")


def prepare_c3(output_dir: pathlib.Path) -> None:
    """C3: 4-way multiple-choice reading comprehension.
    Flattens each example into a single prompt plus a 0-indexed label.
    """
    print("=== C3 ===")
    clue_dir = output_dir / "full_eval" / "clue"

    for split_name, out_name in [("train", "c3.train"), ("validation", "c3.valid")]:
        ds = load_dataset("clue", "c3", split=split_name)
        rows = []
        for item in ds:
            context = item.get("context", "")
            if isinstance(context, list):
                context = "\n".join(part.strip() for part in context if part and part.strip())

            choices = item.get("choice", [])
            choice_lines = []
            for index, choice in enumerate(choices):
                option_name = chr(ord("A") + index)
                choice_lines.append(f"{option_name}. {choice}")

            rows.append({
                "context": context,
                "question": item["question"],
                "choice_text": " ".join(choice_lines),
                "label": _normalize_c3_label(item),
            })
        write_jsonl(rows, clue_dir / f"{out_name}.jsonl")


def main():
    parser = argparse.ArgumentParser(description="Prepare Chinese evaluation data")
    parser.add_argument("--output_dir", type=pathlib.Path, default=pathlib.Path("evaluation_data"))
    args = parser.parse_args()

    prepare_zhoblimp(args.output_dir)
    prepare_xcomps_zh(args.output_dir)
    prepare_hanzi_structure(args.output_dir)
    prepare_hanzi_pinyin(args.output_dir)
    prepare_hanzi_structure_hidden(args.output_dir)
    prepare_hanzi_pinyin_hidden(args.output_dir)
    prepare_cogbench(args.output_dir)
    prepare_afqmc(args.output_dir)
    prepare_ocnli(args.output_dir)
    prepare_tnews(args.output_dir)
    prepare_cluewsc2020(args.output_dir)
    prepare_c3(args.output_dir)
    prepare_diagnostic_nli(args.output_dir)

    print("\nDone! All Chinese evaluation data has been prepared.")


if __name__ == "__main__":
    main()
