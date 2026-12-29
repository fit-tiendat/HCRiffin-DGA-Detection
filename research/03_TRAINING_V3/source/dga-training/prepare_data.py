"""Build a reproducible pilot dataset. Never edit downloaded sources or models."""
import argparse
import csv
import io
import json
import random
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import (SOURCE_DIR, INFERENCE, MODEL, compatible, digest, encode,
                    encoder_contract, normalize, sample_records, split_counts,
                    split_records, verify_splits, write_json, write_jsonl)

FAMILIES = {
    "matsnu": ("matsnu_1000000.txt", "dictionary"),
    "suppobox_1": ("suppobox_1_10000.txt", "dictionary"),
    "gozi_rfc4343": ("gozi_rfc4343_10000.txt", "dictionary"),
    "alureon": ("alureon_10000.txt", "character"),
    "cryptolocker": ("cryptolocker_10000.txt", "character"),
}
TRANCO_FILE = "tranco_8PX5V-1m.csv.zip"
LIMITATIONS = [
    "Tranco supplies assumed non-DGA/popularity labels, not verified safe websites.",
    "UMUDGA contains generated names; this does not prove each name is currently malicious or registered.",
    "Exact-domain conflicts are quarantined from both classes; no source is declared automatically correct.",
    "Within-known-family random splits do not measure unseen-family or future-date generalization.",
    "Deduplication is at full hostname level, not public-suffix/registrable-domain or shared-word group level.",
    "Original model training data are unavailable; overlap with its historic training set cannot be excluded.",
    "The 50/50 pilot class balance is not a real-network prevalence estimate.",
    "Production character IDs and zero-padding are preserved, including zero also representing a hyphen.",
]


def read_family(path, contract):
    domains = set()
    stats = Counter()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            stats["raw_rows"] += 1
            domain = normalize(line)
            if not domain:
                stats["blank"] += 1
            elif not compatible(domain, contract):
                stats["incompatible"] += 1
            elif domain in domains:
                stats["duplicate"] += 1
            else:
                domains.add(domain)
    stats["unique_compatible"] = len(domains)
    return domains, dict(stats)


def read_tranco(path, contract):
    domains = {}
    ranks = set()
    stats = Counter()
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected exactly one CSV inside the Tranco ZIP")
        with archive.open(members[0]) as raw:
            for line_number, row in enumerate(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig")), 1):
                if len(row) != 2 or not row[0].isdigit() or int(row[0]) < 1:
                    raise ValueError(f"Malformed Tranco record at line {line_number}")
                rank = int(row[0])
                if rank in ranks:
                    raise ValueError("Duplicate Tranco rank")
                ranks.add(rank)
                stats["raw_rows"] += 1
                domain = normalize(row[1])
                if not compatible(domain, contract):
                    stats["incompatible"] += 1
                elif domain in domains:
                    stats["duplicate"] += 1
                else:
                    domains[domain] = rank
    stats["unique_compatible"] = len(domains)
    stats["max_rank"] = max(ranks)
    stats["zip_member"] = members[0]
    return domains, dict(stats)


def prepare(source_dir, output_dir, per_family=5000, seed=20261011):
    if per_family < 20 or per_family % 20:
        raise ValueError("Use a per-family count divisible by 20 for exact 70/15/15 splits")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    contract = encoder_contract()
    source_paths = [source_dir / filename for filename, _ in FAMILIES.values()] + [source_dir / TRANCO_FILE]
    source_hashes = {str(path): digest(path) for path in source_paths}
    model_hash = digest(MODEL)
    groups, source_stats = {}, {}
    for family, (filename, _) in FAMILIES.items():
        groups[family], source_stats[family] = read_family(source_dir / filename, contract)
    tranco, source_stats["tranco"] = read_tranco(source_dir / TRANCO_FILE, contract)
    all_dga = set().union(*groups.values())
    label_conflicts = all_dga.intersection(tranco)
    family_counts = Counter(domain for domains in groups.values() for domain in domains)
    family_conflicts = {domain for domain, count in family_counts.items() if count > 1}
    quarantined = label_conflicts | family_conflicts
    quarantine_records = [{"domain": domain,
                           "reason": "cross_label" if domain in label_conflicts else "multiple_dga_families",
                           "dga_families": [family for family, domains in groups.items() if domain in domains],
                           "tranco_rank": tranco.get(domain)} for domain in sorted(quarantined)]
    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    sampling = {}
    for family, domains in groups.items():
        filename, kind = FAMILIES[family]
        pool = sorted(domains - quarantined)
        selected = [{"domain": domain, "label": 1, "family": family, "kind": kind,
                     "source_file": filename} for domain in sample_records(pool, per_family, rng)]
        sampling[family] = {"eligible": len(pool), "selected": len(selected)}
        for name, records in split_records(selected, rng).items():
            splits[name].extend(records)
    # Sample the negative class over five rank bands, rather than only popular top entries.
    width = (source_stats["tranco"]["max_rank"] + 4) // 5
    buckets = [[] for _ in range(5)]
    for domain, rank in sorted(tranco.items(), key=lambda item: item[1]):
        if domain in quarantined:
            continue
        bucket = min(4, (rank - 1) // width)
        buckets[bucket].append((domain, rank))
    for bucket, pool in enumerate(buckets, 1):
        selected = [{"domain": domain, "label": 0, "family": "tranco",
                     "kind": "non_dga_proxy", "source_file": TRANCO_FILE,
                     "rank": rank, "rank_band": bucket}
                    for domain, rank in sample_records(pool, per_family, rng)]
        sampling[f"tranco_rank_band_{bucket}"] = {"eligible": len(pool), "selected": len(selected)}
        for name, records in split_records(selected, rng).items():
            splits[name].extend(records)
    for records in splits.values():
        rng.shuffle(records)
    verify_splits(splits)
    for path in source_paths:
        if digest(path) != source_hashes[str(path)]:
            raise RuntimeError("A source changed during preparation")
    if digest(MODEL) != model_hash:
        raise RuntimeError("Original model changed during preparation")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "split_seed": seed,
        "per_dga_family": per_family, "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "label_meaning": {"0": "Tranco non-DGA proxy", "1": "UMUDGA generated-domain label"},
        "sources": {"umudga": "https://data.mendeley.com/datasets/y8ph45msv8/1",
                    "tranco": "https://tranco-list.eu/list/8PX5V/1000000"},
        "source_sha256": source_hashes, "source_stats": source_stats, "sampling": sampling,
        "quarantine": {"cross_label": len(label_conflicts), "multiple_dga_families": len(family_conflicts),
                       "unique_total": len(quarantined)},
        "encoder": contract, "inference_path": str(INFERENCE), "inference_sha256": digest(INFERENCE),
        "original_model_path": str(MODEL), "original_model_sha256": model_hash,
        "splits": {name: split_counts(records) for name, records in splits.items()},
        "limitations": LIMITATIONS, "files": {},
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    import numpy as np
    for name, records in splits.items():
        jsonl = output_dir / f"{name}.jsonl"
        write_jsonl(jsonl, records)
        npz = output_dir / f"{name}.npz"
        with npz.open("xb") as stream:
            np.savez_compressed(stream, x=encode(records, contract),
                                y=np.array([row["label"] for row in records], dtype=np.int8))
        manifest["files"][jsonl.name] = digest(jsonl)
        manifest["files"][npz.name] = digest(npz)
    write_jsonl(output_dir / "quarantine.jsonl", quarantine_records)
    manifest["files"]["quarantine.jsonl"] = digest(output_dir / "quarantine.jsonl")
    write_json(output_dir / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "data" / "pilot-v1")
    parser.add_argument("--per-family", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261011)
    args = parser.parse_args()
    manifest = prepare(args.source_dir, args.output_dir, args.per_family, args.seed)
    print(json.dumps({"output": str(args.output_dir), "splits": manifest["splits"],
                      "quarantine": manifest["quarantine"]}, indent=2), flush=True)
