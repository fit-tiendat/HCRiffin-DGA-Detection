# How the historical exclusion ledger works

> Redacted source excerpt for technical review.

A name can have more than one history entry. If an old training name later appeared in evaluation, replaying it would risk leakage. The code combines flags across both the exact name and a broader name group.

From [prepare_v3_public.py.txt](../../publication/derived/prepare_v3_public.py.txt), lines 25–27 and 42–49.

```python
def group_key(domain):
    """Conservative final-suffix stripping; deliberately NOT PSL/eTLD+1."""
    return domain.rsplit(".", 1)[0]

def reject_historical(db, domain, replay=False):
    """Only explicitly tagged old TRAIN replay is eligible; evaluated wins."""
    values = []
    for table, key in (("domains", domain), ("host_groups", group_key(domain))):
        row = db.execute(f"SELECT flags FROM {table} WHERE name=?", (key,)).fetchone()
        values.append(row[0] if row else 0)
    flags = values[0] | values[1]
    return bool(flags & (EVALUATED | QUARANTINED | MANUAL) or (flags & TRAIN and not replay))
```

The bitwise OR keeps evidence from either key. Setting `replay=True` relaxes only the training flag. Evaluation, quarantine and manual checks still block the row. The caller controls eligibility for historical replay.

Removing the last label is a coarse grouping rule. The [dataset builder](dataset-construction.md) also handles multi-label public suffixes. The reviewed copy omits private manual entries, and the historical ledger is unavailable here. These excerpts cannot recreate the dataset.

[Return to the split design](../dataset.md)
