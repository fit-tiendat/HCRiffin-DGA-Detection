# Checking group boundaries after selection

> Redacted source excerpt for technical review.

A random row split could place related names on both sides of a comparison. The V3 builder assigns roles by group first. For hash-based groups the same group identifier always receives the same split under the fixed seed.

From [v3_data_public.py.txt](../../publication/derived/v3_data_public.py.txt), lines 40–47.

```python
def stable(value):
    return hashlib.sha256(f"{SEED}|{value}".encode()).hexdigest()


def hash_role(group):
    bucket = int(stable(group)[:8], 16) % 10000
    return "train" if bucket < 7000 else "dev" if bucket < 8000 else (
        "policy_validation" if bucket < 9000 else "locked_holdout")
```

The final validation pass checks every selected row. It keeps a separate owner map for each key, so a name that differs only by suffix can still trigger a collision. The last key is the generation group when known.

From the [same reviewed copy](../../publication/derived/v3_data_public.py.txt), lines 259–282.

```python
def verify_split_rows(splits, psl):
    owners = [dict() for _ in range(5)]
    labels = [dict() for _ in range(4)]
    for role, rows in splits.items():
        exact = set()
        for row in rows:
            domain = row["domain"]
            if domain in exact:
                raise ValueError("Duplicate full domain in " + role)
            exact.add(domain)
            reg, sig = psl.parts(domain)
            if not reg:
                raise ValueError("No registrable domain")
            keys = (domain, group_key(domain), reg, sig, row.get("generation_group_id"))
            for index, key in enumerate(keys):
                if key is None:
                    continue  # Legacy replay generation metadata explicitly unknown.
                if key in owners[index] and owners[index][key] != role:
                    raise ValueError(f"Cross-split leakage at dimension {index}")
                owners[index][key] = role
                if index < 4:
                    if key in labels[index] and labels[index][key] != row["label"]:
                        raise ValueError(f"Cross-label alias at dimension {index}")
                    labels[index][key] = row["label"]
```

The four name keys are the exact name, the name without its last label, the registrable domain and the name without the full public suffix. The validator also checks for conflicting labels on these keys. A missing historical generation group skips only that dimension. It does not prove the groups are distinct.

These fragments omit the surrounding workflow and depend on private inputs. The full review copy withholds known-answer examples and cannot run as a replacement for the original.

[Historical exclusions](data-preparation.md) · [Dataset design](../dataset.md)
