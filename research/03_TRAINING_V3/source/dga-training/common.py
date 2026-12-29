"""Offline helpers; preserve the production encoder without importing its services."""
import ast
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
PROJECT = WORKSPACE / "Hcriffin-main_wDGAv1" / "Hcriffin-main"
SOURCE_DIR = PROJECT / "scripts"
INFERENCE = PROJECT / "containers-data" / "DGA" / "predictDGA.py"
MODEL = INFERENCE.with_name("trained_model_7_2_1.h5")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def encoder_contract(path=INFERENCE):
    wanted = {"CHAR2IDX", "MAX_DOMAIN_LENGTH", "SCORE_THRESHOLD"}
    values = {}
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    values[target.id] = ast.literal_eval(node.value)
    if set(values) != wanted:
        raise ValueError("Could not extract all production encoding constants")
    return values


def normalize(domain):
    # Matches normalize_domain in predictDGA.py, including trailing-dot removal.
    return domain.strip().lower().rstrip(".")


def compatible(domain, contract):
    return bool(domain) and "." in domain and len(domain) <= contract["MAX_DOMAIN_LENGTH"] and all(
        char in contract["CHAR2IDX"] for char in domain
    )


def encode(records, contract):
    import numpy as np
    # Production inference uses zero-filled, right-padded sequences. In its
    # vocabulary zero also represents '-'; do not shift IDs for this baseline.
    result = np.zeros((len(records), contract["MAX_DOMAIN_LENGTH"]), dtype=np.int32)
    for row, record in enumerate(records):
        domain = record["domain"]
        if not compatible(domain, contract):
            raise ValueError(f"Unsupported domain: {domain!r}")
        for column, char in enumerate(domain):
            result[row, column] = contract["CHAR2IDX"][char]
    return result


def sample_records(records, size, rng):
    if size > len(records):
        raise ValueError(f"Requested {size} samples but only {len(records)} are eligible")
    return rng.sample(records, size)


def split_records(records, rng):
    """Split one source stratum at 70/15/15 before combining strata."""
    records = list(records)
    rng.shuffle(records)
    train_end = len(records) * 70 // 100
    validation_end = train_end + len(records) * 15 // 100
    return {"train": records[:train_end], "validation": records[train_end:validation_end],
            "test": records[validation_end:]}


def verify_splits(splits):
    seen = set()
    for name, records in splits.items():
        domains = [record["domain"] for record in records]
        if len(domains) != len(set(domains)):
            raise ValueError(f"Duplicate domain within {name}")
        if seen.intersection(domains):
            raise ValueError(f"Domain leakage involving {name}")
        if any(record["label"] not in (0, 1) for record in records):
            raise ValueError("Invalid binary label")
        seen.update(domains)


def split_counts(records):
    return {"rows": len(records),
            "labels": dict(Counter(str(row["label"]) for row in records)),
            "families": dict(Counter(row["family"] for row in records))}


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_jsonl(path, records):
    with Path(path).open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
