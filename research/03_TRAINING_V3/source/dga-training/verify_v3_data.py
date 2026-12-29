"""Independently recheck stored V3 rows and upstream generation; no inference."""
import argparse
import csv
import json
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3

from common import digest, write_json
from v3_data import (PSL, audited_namespace, freeze_sources, historical_sets,
                     intersects, validate_psl_vectors, valid_hostname, verify_split_rows,
                     gozi_role, crypto_role, hash_role)


def verify(data, sources, preflight, report):
    if report.exists():
        raise FileExistsError("Never overwrite an existing verification report")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    hashes = json.loads((data / "checksums.json").read_text())
    for name, expected in hashes.items():
        if digest(data / name) != expected:
            raise ValueError("Dataset checksum mismatch: " + name)
    for name, expected in manifest["files"].items():
        if digest(data / name) != expected:
            raise ValueError("Manifest checksum mismatch: " + name)
    freeze_sources(sources, preflight)
    if digest(sources / "source_manifest.json") != manifest["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    contract = manifest["encoder"]
    psl = PSL((sources / "psl/public_suffix_list.dat").read_text(encoding="utf-8"))
    psl_vectors = validate_psl_vectors(sources, psl)
    ledger = preflight / "historical_exclusions.sqlite"
    if digest(ledger) != manifest["historical_ledger_sha256"]:
        raise ValueError("Historical ledger changed")
    with closing(sqlite3.connect("file:" + ledger.resolve().as_posix() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Ledger integrity failure")
        blocked = historical_sets(db, psl)
        forbidden = historical_sets(db, psl, forbidden_only=True)
    v2train = Path(__file__).resolve().parent / "data/expanded-v2/train.jsonl"
    if digest(v2train) != manifest["historical_v2_train_sha256"]:
        raise ValueError("Replay source changed")
    original = {}
    with v2train.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            original[row["domain"]] = (row["label"], row["kind"], row["family"])
    # All source operations below are offline. Audited definitions only, no CLI.
    def offline(event, args):
        if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
            raise RuntimeError("Network/process execution forbidden")
    sys.addaudithook(offline)
    modules = {name: audited_namespace(sources, relative) for name, relative in {
        "suppobox": "bader/suppobox/dga.py", "gozi": "bader/gozi/dga.py",
        "dnschanger": "bader/dnschanger/dga.py", "crypto": "collection/dgacollection/Cryptolocker.py"}.items()}
    expected_groups = {}
    splits = {}
    positive_verified, negative_selected = 0, {}
    replay_count = 0
    for role in ("train", "dev", "policy_validation", "locked_holdout"):
        rows = []
        with (data / f"{role}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                rows.append(row)
                domain = row["domain"]
                if row["split"] != role or not valid_hostname(domain, contract):
                    raise ValueError("Wrong split/invalid hostname")
                if psl.parts(domain) != (row["registrable_domain"], row["host_without_psl_suffix"]):
                    raise ValueError("Stored PSL metadata differs")
                if row["origin"] == "historical_train_replay":
                    if role != "train" or intersects(domain, psl, forbidden):
                        raise ValueError("Historical evaluation/manual/quarantine leaked to training")
                    if original.get(domain) != (row["label"], row["kind"], row["family"]):
                        raise ValueError("Replay row altered its label/kind/family")
                    replay_count += 1
                    continue
                if intersects(domain, psl, blocked):
                    raise ValueError("Fresh row overlaps known historical domain/alias")
                if row["label"] == 0:
                    rank = row["rank"]
                    if rank in negative_selected or row["source_id"] != "tranco_8PXYV":
                        raise ValueError("Duplicate rank/unknown negative source")
                    if role != hash_role("negative_reg:" + row["registrable_domain"]):
                        raise ValueError("Negative split differs from frozen hash rule")
                    if row["rank_band"] != min(5, (rank - 1) // 200000 + 1):
                        raise ValueError("Wrong rank band")
                    negative_selected[rank] = domain
                    continue
                p = row["parameters"]
                group = row["generation_group_id"]
                if group not in expected_groups:
                    if row["family"].startswith("suppobox_"):
                        variant = int(row["family"].rsplit("_", 1)[1])
                        state = p["effective_state_mod32768"]
                        start = state - p["offset"]
                        expected_group = f"suppobox:{variant}:state_block:{start // 85}"
                        if start % 85 or p["initial_seed"] % 32768 != start or p["timestamp_utc"] != p["initial_seed"] * 512:
                            raise ValueError("Suppobox seed metadata does not reproduce canonical block")
                        module = modules["suppobox"]
                        module["captured_output"].clear()
                        module["generate_domains"](p["timestamp_utc"], variant)
                        values = list(module["captured_output"])
                        index = p["offset"]
                        expected_role = hash_role(expected_group)
                    elif row["family"].startswith("gozi_"):
                        variant = row["family"][5:]
                        date = datetime.strptime(p["date"], "%Y-%m-%d")
                        divisor = modules["gozi"]["seeds"][variant]["div"]
                        bucket = (date - datetime(2015, 1, 1)).days // divisor
                        expected_group = f"gozi:{variant}:time_bucket:{bucket}"
                        if p["time_bucket"] != bucket or p["days_divisor"] != divisor or p["initial_seed_u32"] != ((1 << 16) + bucket - 306607824) & 0xFFFFFFFF:
                            raise ValueError("Gozi seed metadata differs")
                        values = list(modules["gozi"]["dga"](date, variant))
                        index = p["index"]
                        expected_role = gozi_role(date)
                    elif row["family"] == "alureon":
                        seed = p["seed_u32"]
                        expected_group = f"dnschanger:seed_u32:{seed}"
                        generator = modules["dnschanger"]["Rand"]()
                        generator.srand(seed)
                        values = [modules["dnschanger"]["dga"](generator) for _ in range(5)]
                        index = p["index"]
                        expected_role = hash_role(expected_group)
                    elif row["family"] == "cryptolocker":
                        date = datetime.strptime(p["date"], "%Y-%m-%d")
                        expected_group = "cryptolocker:date:" + p["date"]
                        values = modules["crypto"]["Cryptolocker"].domainsFor(date)
                        index = p["index"]
                        expected_role = crypto_role(date)
                    else:
                        raise ValueError("Unknown fresh generator family")
                    if group != expected_group or role != expected_role:
                        raise ValueError("Positive group/split differs from frozen metadata")
                    expected_groups[group] = (values, expected_role)
                values, expected_role = expected_groups[group]
                index = p.get("offset", p.get("index"))
                if expected_role != role or not 0 <= index < len(values) or values[index].strip().lower().rstrip(".") != domain:
                    raise ValueError("Generated domain does not match upstream implementation")
                if row["family"] == "cryptolocker" and p["effective_seed_year"] != int(p["date"][:4]) + p["index"]:
                    raise ValueError("CryptoLocker effective seed metadata changed")
                positive_verified += 1
        observed = {"rows": len(rows), "labels": dict(Counter(str(r["label"]) for r in rows)),
                    "kinds": dict(Counter(r["kind"] for r in rows)),
                    "families": dict(Counter(r["family"] for r in rows)),
                    "origins": dict(Counter(r["origin"] for r in rows)),
                    "known_generation_groups": len({r["generation_group_id"] for r in rows if r.get("generation_group_id")})}
        if observed != manifest["counts"][role]:
            raise ValueError("Stored counts differ from actual rows")
        splits[role] = rows
    negatives_verified = 0
    with (sources / "tranco/top-1m.csv").open(encoding="utf-8-sig", newline="") as stream:
        for rank, fields in enumerate(csv.reader(stream), 1):
            if len(fields) != 2 or int(fields[0]) != rank:
                raise ValueError("Tranco raw source rank mismatch")
            if rank in negative_selected:
                if fields[1].strip().lower().rstrip(".") != negative_selected[rank]:
                    raise ValueError("Negative row differs from pinned ranking")
                negatives_verified += 1
    if negatives_verified != len(negative_selected):
        raise ValueError("Missing selected Tranco records")
    checks = verify_split_rows(splits, psl)
    result = {"status": "PASS", "created_utc": datetime.utcnow().isoformat() + "Z",
        "manifest_sha256": digest(data / "manifest.json"), "checksum_files_verified": len(hashes),
        "fresh_positive_rows_reproduced": positive_verified,
        "fresh_negative_rows_matched_to_raw_rank": negatives_verified,
        "historical_train_rows_verified": replay_count, "generation_groups_reproduced": len(expected_groups),
        "psl_upstream_vectors": psl_vectors, "leakage_checks": checks,
        "training_started": False, "inference_performed": False, "script_sha256": digest(__file__)}
    write_json(report, result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "sources", "preflight", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.sources, args.preflight, args.report)
