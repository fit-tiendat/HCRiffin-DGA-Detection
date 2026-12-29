"""Check the local curated HCRiffin payload with the standard library.

No model loading, imports from research, Git actions, network calls or writes.
The local manifest is a consistency check. Compare its SHA-256 with a trusted
detached receipt to detect replacement of the manifest itself.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import sys
import unicodedata

MANIFEST = "publication/PUBLIC_MANIFEST_SHA256.csv"
MAP = "publication/PUBLIC_SOURCE_MAP.csv"
COLUMNS = ["artifact_id", "relative_path", "bytes", "sha256", "artifact_type", "expected_git_mode"]
MAP_COLUMNS = ["artifact_id", "public_path", "artifact_type", "origin", "source_id",
               "manifest_row", "source_relative_path", "source_sha256", "transformation", "license_scope"]
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
FORBIDDEN = set("""
.h5 .hdf5 .keras .ckpt .pb .pbtxt .onnx .pt .pth .pkl .pickle .joblib .safetensors .npz .npy
.tflite .hdf .bin .model .weights .params .state .rds .sav .mar .mlmodel .tfl .data .index
.xml .caffemodel .torchscript .xgb .ubj .msgpack .ipynb .db .sqlite .sqlite3 .mdb .parquet
.arrow .feather .tsv .ndjson .jsonlines .pcap .pcapng .har .log .pem .key .pfx .p12 .env
.zip .tar .gz .tgz .bz2 .7z .rar .xz .zst .lz4 .bak .old .cache .tmp .pyc .dll .exe
""".split())
PRIVATE_NAMES = re.compile(
    r"(^|[._-])(dataset|datasets|data|train|training|dev|development|test|validation|policy_validation|"
    r"locked_holdout|holdout|diagnostic|records|domains|corpus|replay|scores|predictions|wordlist|"
    r"raw|tranco|events|samples|capture|eve|logs|ledger|checkpoint|optimizer|variables|saved_model)"
    r"([._-]|$)", re.I)
PRIVATE_KEYS = {"domain", "fqdn", "hostname", "rrname", "raw_query", "client_ip", "password",
                "private_key", "token", "api_key", "per_sample", "weight_values", "tensor_content",
                "sample_scores", "predictions", "operational_bindings", "host_mem_available_bytes",
                "model_path", "cgroup", "cluster_uuid", "machine_id"}
MAGICS = (b"\x89HDF", b"\x93NUMPY", b"PK\x03\x04", b"\x1f\x8b", b"\x80\x04",
          b"\x80\x05", b"SQLite format 3", b"PAR1", b"\x7fELF", b"Rar!")
TEXT_ALERTS = {
    "private IP": r"(?<![\w.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2}(?![\w.])",
    "local path": r"(?i)(?<![a-z])(?:[a-z]:[\\/](?!/)|/(?:home|users|root|var|live|opt|mnt)/[\w.-]+)",
    "private key": r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "token": r"\b(?:gh[pousr]_[A-Za-z0-9]{28,}|github_pat_[\w]{30,}|AKIA[0-9A-Z]{16}|sk-[\w-]{24,})",
    "account": r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
    "credential": r"(?i)\b(?:password|passwd|api_key|client_secret|access_token)\s*[:=]\s*['\x22][^\s'\x22]{5,}",
    "encoded binary": r"(?:[A-Za-z0-9+/]{512,}={0,2}|(?:\\x[0-9a-fA-F]{2}){32,})",
    "numeric array": r"(?:[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?[,\s\[\]]+){64}",
}
def check(ok, code, path=""):
    if not ok:
        raise ValueError(f"{code} {path}".strip())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def safe_path(name):
    parts = name.split("/")
    check(name and "\\" not in name and not PureWindowsPath(name).drive
          and all(p not in ("", ".", "..") and p == p.rstrip(" .")
                  and p.casefold() != ".git" and not any(ord(c)<32 or c in '<>:"|?*' for c in p)
                  and not re.fullmatch(r"(?i)(con|aux|prn|nul|com[1-9]|lpt[1-9])(?:\..*)?", p)
                  for p in parts), "INVALID_PATH", name)
    return unicodedata.normalize("NFC", name).casefold()

def new_path(name, seen):
    folded = safe_path(name)
    if folded in seen:
        check(False, "DUPLICATE" if name == seen[folded] else "CASE_COLLISION", name)
    seen[folded] = name

def plain(path):
    info = path.lstat()
    check(not stat.S_ISLNK(info.st_mode) and not getattr(info,"st_file_attributes",0)&1024,
          "LINK_OR_REPARSE", path.name)
    if stat.S_ISREG(info.st_mode):
        check(getattr(info,"st_nlink",1)==1, "HARDLINK", path.name)
    else:
        check(stat.S_ISDIR(info.st_mode), "SPECIAL_FILE", path.name)
    return info

def inventory(root):
    for ancestor in [*reversed(root.parents),root]:
        plain(ancestor)
    files, seen, todo = {}, {}, [root]
    while todo:
        folder = todo.pop()
        for p in folder.iterdir():
            info = plain(p)
            if folder == root and p.name == ".git" and stat.S_ISDIR(info.st_mode):
                continue
            name = p.relative_to(root).as_posix()
            new_path(name,seen)
            if stat.S_ISDIR(info.st_mode):
                check(p.name.lower() not in {"__pycache__", ".venv", ".cache", "checkpoints",
                      "raw", "datasets", "variables", "secrets", "node_modules"}, "FORBIDDEN_DIR", name)
                todo.append(p)
            else:
                files[name] = p
    return files

def inspect_json(obj,path):
    if isinstance(obj, dict):
        for key, val in obj.items():
            check(key.casefold() not in PRIVATE_KEYS, "PRIVATE_FIELD", path)
            inspect_json(val,path)
    elif isinstance(obj,list):
        check(len(obj)<256 and not (len(obj)>24 and all(type(x) in (float,int) for x in obj)),
              "ARRAY_OR_RECORDS",path)
        for item in obj:
            inspect_json(item,path)


# Publication assets are closed over exact paths and reviewed binary digests.
# Keep the renderer self-contained. Only the primitives used by these charts
# are accepted. No CSS, linked content, event handlers or navigation.
ASSET_DIGESTS = {
    "assets/charts/additional-benchmark.svg": "c4cdb7e32d1a73af2f67842269b3cadd02e4cb11a78fdc53aab473dfb76a4291",
    "assets/charts/dataset-distribution.svg": "45f52148813509a3c9eb295e17da4ba47464c15d03dd606968b4fc3811d4d905",
    "assets/charts/locked-holdout-confusion-matrix.svg": "4d39d5aa7dfa4c1eb229c1d5982324a62f9078ca954bab48d59b9f92d60e4ac5",
    "assets/architecture/ml-pipeline.svg": "109425dabb7146a71be186a266efc987a2c577dbf0b89e770ce979eef3ce7357",
    "assets/charts/model-comparison.svg": "f1fc814f499f1c83c5bf8d607a406e7c876d937d016935f5c92a39570c425bec",
    "assets/architecture/model-lineage.svg": "63c53ebc82a263d06b4cfe5ca12280669f074b215c80465377adc4315c96d96f",
    "assets/architecture/system-architecture.svg": "407db56475caadd9415e2ffe6ed33cfc9926591f8ae572924dcea8ab8e87fea3",
    "assets/technology.svg": "0acc45a3d439cfc50c3f41bb631c0b1518b27f414d2e878806c0c95b2112d359",
    "assets/charts/training-history.svg": "6301af929ca289389990f4432434afc91c0b4fd81dbe4558c3f0b5c22d90171c",
    "assets/charts/v3-candidate-comparison.svg": "a1c865ed4326b9434abc489c8718b90ee1001d3243ba3c3885f4e92100982a5b",
    "assets/screenshots/kibana-discover.png": "34462830546ec4a0c50bac615664ad8141d47edcc2f5c9a79e23cfb35a42b30f",
    "assets/screenshots/manual-model-control.png": "ceded0e1f3211f1b2204f7bfbb985f1179658ded60e1bd18427176f4c3174760"
}
CAPTURES = {
    "assets/screenshots/kibana-discover.png": [
        "CAP01",
        "29ed11bbbd3d0daed22538520b3918a75065504004ee8a5149b0afb9b28d01b3",
        1489,
        230
    ],
    "assets/screenshots/manual-model-control.png": [
        "CAP02",
        "ce96e954ad2b8aa5823b9499119b85d5cb8eaf28ad9444fcc3dfbfdf25791f00",
        1543,
        121
    ]
}
SVG_NS = "{http://www.w3.org/2000/svg}"
SVG_ATTR = {
    "svg": {"viewBox","width","height","role","font-family"},
    "title": set(), "desc": set(),
    "path": {"d","fill","stroke","stroke-width","stroke-linecap","stroke-linejoin"},
    "circle": {"cx","cy","r","fill"},
    "rect": {"x","y","width","height","rx","fill","stroke","stroke-width"},
    "text": {"x","y","fill","font-size","font-weight","text-anchor"},
}

def static_svg(text,path):
    import xml.etree.ElementTree as ET
    check(not re.search(r"<!|<\?|url\s*\(|(?:data|javascript|file):|@import|https?://(?!www\.w3\.org/2000/svg\x22)",text,re.I),
          "ACTIVE_SVG",path)
    try:
        root=ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("SVG_XML "+path) from exc
    check(root.tag==SVG_NS+"svg" and len(root)>2 and root[0].tag==SVG_NS+"title"
          and root[1].tag==SVG_NS+"desc","SVG_ROOT",path)
    for e in root.iter():
        name=e.tag.removeprefix(SVG_NS)
        check(e.tag.startswith(SVG_NS) and name in SVG_ATTR and set(e.attrib)<=SVG_ATTR[name],
              "SVG_ELEMENT",path)
        check((e is root or (name!="svg" and len(e)==0)) and not (e.tail or "").strip(),
              "SVG_NESTING",path)
        check(name in ("text","title","desc") or not (e.text or "").strip(),"SVG_TEXT",path)
        for attr,val in e.attrib.items():
            if attr in ("fill","stroke"):
                check(re.fullmatch(r"none|#[\da-fA-F]{6}",val),"SVG_COLOR",path)
            elif attr=="d":
                check(re.fullmatch(r"[MLZ0-9.\s-]+",val),"SVG_PATH",path)
            else:
                check(re.fullmatch(r"[\w., -]+",val,re.ASCII),"SVG_ATTRIBUTE",path)

def capture_png(raw,path):
    import zlib
    check(path in CAPTURES and raw.startswith(b"\x89PNG\r\n\x1a\n"),"PNG_HEADER",path)
    width,height=CAPTURES[path][2:]
    chunks=[]
    pos=8
    while pos<len(raw):
        check(pos+12<=len(raw),"PNG_LENGTH",path)
        n=int.from_bytes(raw[pos:pos+4],"big")
        tag=raw[pos+4:pos+8]
        block=raw[pos+8:pos+8+n]
        check(tag in (b"IHDR",b"IDAT",b"pHYs",b"IEND"),"PNG_METADATA",path)
        check(len(block)==n and pos+12+n<=len(raw) and
              zlib.crc32(tag+block)==int.from_bytes(raw[pos+8+n:pos+12+n],"big"),"PNG_CRC",path)
        if tag==b"IHDR":
            check(not chunks and block==width.to_bytes(4,"big")+height.to_bytes(4,"big")+b"\x08\x02\x00\x00\x00",
                  "PNG_FORMAT",path)
        elif tag==b"IEND":
            check(n==0 and pos+12==len(raw),"PNG_END",path)
        elif tag==b"pHYs":
            check(n==9,"PNG_PHYS",path)
        chunks.append(tag)
        pos+=n+12
    check(chunks and chunks[0]==b"IHDR" and chunks[-1]==b"IEND" and b"IDAT" in chunks,"PNG_STRUCTURE",path)

# Pin each approved Markdown contact line without copying the address into code.
# Moving, changing, or duplicating the link requires explicit review.
CONTACT_LINES = {
    "README.md": (61, "357661e4006814941a8a095b19b13201d30a01dc788fc30acef1a7d5a62a95ae"),
    "docs/access-requests.md": (5, "1dd1aea18ee7925e4552aa2c3fd4482ea12b6cbadf85675e6760b047faff976b"),
}
LICENSE_SHA256 = "e86cfb1f5ab6f26ab48df48ebe8f2ef89692318e86d5cb25b4eb7f618021c710"

def check_accounts(path, text):
    approved = CONTACT_LINES.get(path)
    if approved is None:
        check(not re.search(TEXT_ALERTS["account"], text), "SCAN_ACCOUNT", path)
        return
    number, expected = approved
    lines = text.split("\n")
    check(len(lines) >= number and digest(lines[number - 1].encode("utf-8")) == expected,
          "CONTACT_LINE", path)
    for pos, line in enumerate(lines, 1):
        if pos != number:
            check(not re.search(TEXT_ALERTS["account"], line), "SCAN_ACCOUNT", path)

def check_payload(path, raw):
    """Defense in depth. Exact file selection and reviewed hashes remain essential."""
    safe_path(path)
    name = path.split("/")[-1].lower()
    ext = Path(name).suffix
    check(not (set(Path(name).suffixes) & FORBIDDEN or name.startswith(".env") or
          name.startswith(("saved_model.","variables.","checkpoint.")) or ".ckpt-" in name),
          "FORBIDDEN_ARTIFACT",path)
    if ext in {".svg",".png"}:
        check(path in ASSET_DIGESTS and len(raw)<=200_000,"UNREVIEWED_ASSET",path)
        if ext==".png":
            capture_png(raw,path)
            check(digest(raw)==ASSET_DIGESTS[path],"ASSET_DIGEST",path)
            return
        static_svg(raw.decode("utf-8"),path)
        check(digest(raw)==ASSET_DIGESTS[path],"ASSET_DIGEST",path)
    check(ext in {".svg",".py",".json",".jsonl",".csv",".md",".txt"} or path in {".gitignore",".gitattributes"},
          "UNREVIEWED_FORMAT",path)
    if ext in {".json",".csv",".txt",".jsonl"}:
        check(not PRIVATE_NAMES.search(name) or name in {
            "holdout_metrics.json","holdout_protocol_v3.json","data_protocol.json",
            "training_protocol_v3.json","training_summary.json","dataset_counts_public.json",
            "prepare_v3_public.py.txt","v3_data_public.py.txt"}, "FORBIDDEN_DATASET",path)
    check(len(raw)<=2_000_000 and b"\x00" not in raw and not raw.startswith(MAGICS),
          "BINARY_OR_OVERSIZE",path)
    text=raw.decode("utf-8-sig")
    check(not any(ord(c)<32 and c not in "\r\n\t" for c in text), "BINARY_CONTROL",path)
    if path == "LICENSE.md":
        check(digest(raw) == LICENSE_SHA256, "LICENSE_DIGEST", path)
    check_accounts(path, text)
    for label,rx in TEXT_ALERTS.items():
        if label == "account":
            continue
        check(not re.search(rx,text), "SCAN_"+label.upper().replace(" ","_"), path)
    if ext==".json":
        doc=json.loads(text)
        check(isinstance(doc,dict),"RAW_RECORDS",path)
        inspect_json(doc,path)
    if ext==".jsonl":
        check(name=="epoch_log.jsonl","FORBIDDEN_DATASET",path)
        logs=text.splitlines()
        check(0<len(logs)<=15,"EPOCH_LIMIT",path)
        for num,line in enumerate(logs,1):
            event=json.loads(line)
            check(set(event)=={"epoch","seconds","loss","val_loss","checkpoint","checkpoint_sha256"}
                  and event["epoch"]==num and DIGEST.fullmatch(event["checkpoint_sha256"])
                  and re.fullmatch(r"epoch-\d{2}\.h5",event["checkpoint"])
                  and all(type(event[key]) in (float,int) for key in ("seconds","loss","val_loss")),
                  "EPOCH_SCHEMA",path)
    if ext==".csv" and path not in {MAP,MANIFEST}:
        records=list(csv.reader(io.StringIO(text)))
        check(name=="metrics_by_variant.csv" and len(records)==7 and records[0]==
              "source_variant,total,scored,TP,FN,FP,TN,positive_denominator_scored,negative_denominator_scored,recall,fpr_proxy".split(",")
              and all(len(row)==11 and re.fullmatch(r"[\w]+",row[0]) and
                      all(re.fullmatch(r"[0-9.]*",cell) for cell in row[1:]) for row in records[1:]),
              "UNREVIEWED_TABLE",path)
    if ext in {".txt",".md",".py"}:
        check(not re.search(r"(?im)^\s*(?:domain|fqdn|rrname)[,\t](?:label|score|class)\b",text),
              "DATA_TABLE",path)
        check(not re.search(r"(?im)(?:^[a-z0-9-]+(?:\.[a-z0-9-]+)+[ \t]*\r?\n){3}",text),
              "DOMAIN_LIST",path)

def table(raw,cols):
    stream=csv.DictReader(io.StringIO(raw.decode("utf-8"),newline=""),strict=True)
    check(stream.fieldnames==cols,"CSV_HEADER")
    for row in stream:
        check(None not in row and None not in row.values(),"CSV_ROW")
        yield row

def verify(root,expected=None):
    files=inventory(root)
    check(MANIFEST in files,"MISSING_MANIFEST")
    raw=files[MANIFEST].read_bytes()
    check(len(raw)<=2_000_000,"MANIFEST_OVERSIZE")
    mh=digest(raw)
    if expected is not None:
        check(expected==mh,"DETACHED_DIGEST")
    index,seen,ids={},{},set()
    for row in table(raw,COLUMNS):
        rel=row["relative_path"]
        new_path(rel,seen)
        key=row["artifact_id"]
        check(key and key not in ids and rel!=MANIFEST,"ID_OR_SELF",rel)
        ids.add(key)
        check(row["artifact_type"] in {"ORIGINAL","DERIVED","NEW"} and row["expected_git_mode"]=="100644"
              and DIGEST.fullmatch(row["sha256"]) and re.fullmatch(r"0|[1-9][0-9]*",row["bytes"]),
              "MANIFEST_SCHEMA",rel)
        index[rel]=row
    check_payload(MANIFEST,raw)
    check(MAP in index and index[MAP]["artifact_type"]=="NEW","MISSING_SOURCE_MAP")
    for p in sorted(set(index)-set(files)):
        check(False,"MISSING",p)
    for p in sorted(set(files)-set(index)-{MANIFEST}):
        check(False,"UNEXPECTED",p)
    total=0
    for rel,item in index.items():
        content=files[rel].read_bytes()
        check(len(content)==int(item["bytes"]),"SIZE",rel)
        check(digest(content)==item["sha256"],"HASH",rel)
        check_payload(rel,content)
        total+=len(content)
    mapped={}
    for row in table(files[MAP].read_bytes(),MAP_COLUMNS):
        rel=row["public_path"]
        new_path(rel,mapped)
        check(rel in index and rel!=MAP,"SOURCE_MAP_PATH",rel)
        entry=index[rel]
        kind=row["artifact_type"]
        check(entry["artifact_id"]==row["artifact_id"] and entry["artifact_type"]==kind,"SOURCE_MAP_TYPE",rel)
        orig=row["source_relative_path"]
        if rel in CAPTURES:
            ident,source_hash,_,_=CAPTURES[rel]
            check(kind=="DERIVED" and row["origin"]=="Historical capture" and
                  row["source_id"]==ident and entry["artifact_id"]==ident
                  and row["source_sha256"]==source_hash and not row["manifest_row"]
                  and not orig and row["transformation"],"CAPTURE_ORIGIN",rel)
        elif kind=="NEW":
            check(not any(row[k] for k in ("source_id","manifest_row","source_relative_path","source_sha256"))
                  and row["origin"]=="Publication","NEW_PROVENANCE",rel)
        else:
            safe_path(orig)
            check(row["origin"]=="Rev2" and row["source_id"] and row["manifest_row"].isdigit()
                  and DIGEST.fullmatch(row["source_sha256"]),"ORIGIN",rel)
            if kind=="ORIGINAL":
                check(rel==(orig if orig.startswith("LICENSES/") else "research/"+orig)
                      and row["source_sha256"]==entry["sha256"],"ORIGINAL_MAPPING",rel)
            else:
                check(rel.startswith("publication/derived/") and row["transformation"]
                      and row["source_sha256"]!=entry["sha256"],"DERIVATION",rel)
    check(set(mapped.values())==set(index)-{MAP},"MAP_COVERAGE")
    if Path(root).resolve()==Path(__file__).resolve().parent:
        check(set(ASSET_DIGESTS)<=set(index),"ASSET_COVERAGE")
        check(set(CONTACT_LINES) | {"LICENSE.md"} <= set(index), "RELEASE_COVERAGE")
    return {"status":"PASS","listed_files":len(index),"listed_bytes":total,
            "manifest_sha256":mh,"external_digest_checked":expected is not None}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-manifest-sha256",help="Trusted SHA-256 obtained separately")
    args=parser.parse_args()
    try:
        print(json.dumps(verify(Path(__file__).absolute().parent,args.expected_manifest_sha256),indent=2))
    except (OSError,ValueError,KeyError,TypeError,csv.Error,RecursionError) as exc:
        print("FAIL",str(exc),file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
