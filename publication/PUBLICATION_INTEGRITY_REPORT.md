# Verifying the HCRiffin research selection

**Publication manifest revision 6**

This revision combines a byte-preserved research selection with documentation, figures and two cropped lab captures. It does not replace the original submission manifest or recreate a runnable bundle.

## Verify the files

From the package root, run the verifier with Python 3.11 or later.

```console
python -I -B -S VERIFY_PUBLIC_PACKAGE.py
```

It uses the standard library, reads local files and prints a JSON result. A passing check means the listed paths, file sizes, hashes and source mappings agree with this selection. It does not run the research code or access a trained model.

The selection contains 89 files including the manifest. The [public manifest](PUBLIC_MANIFEST_SHA256.csv) lists every approved file except itself. The [source map](PUBLIC_SOURCE_MAP.csv) covers all other files except the manifest and the map itself. The manifest hashes the map. A separate private receipt hashes the manifest. To compare against a digest obtained independently, pass `--expected-manifest-sha256` followed by that digest.

Use a trusted verifier and receipt for independent comparison. Someone able to replace both the verifier and manifest could otherwise substitute an entirely different package. The receipt is a checksum, not a signature.

## Reading the source map

| Type | Scope | Evidence |
| --- | --- | --- |
| ORIGINAL | 47 files | The submission file, Rev2 manifest entry, local copy and subsequent source check agreed byte for byte. The IDs also include submission helpers and the upstream MIT notice. |
| DERIVED · Rev2 | 7 files | Four field-limited JSON extracts, two text excerpts with marked omissions and the encoder constants. Retained numeric fields were compared using decimal parsing. |
| DERIVED · Historical capture | 2 files | Rectangular pixel extractions from historical lab screenshots. Source IDs and digests refer to the privately held captures. Source paths and record rows are withheld. |
| NEW | 33 files | Documentation, original diagrams and charts, technology labels, the project license, packaging controls and verification tools. See [figure sources](../docs/research-evidence.md). |

A Rev2 manifest row uses one-based line numbers including the header. File identity establishes provenance, not authorship or public redistribution rights. [Component notices](../THIRD_PARTY_NOTICES.txt) explain attribution.

## Historical reference digests

| Artifact | SHA-256 |
| --- | --- |
| Submission ZIP | `df2d71b91ed6ac705dd6f72b7167e36778adf5d49d4a896c15a4a10f0f15060e` |
| Submission manifest | `3abe178378c6a57fea9975ddd5d96581f63aa5bebb9e7a3fc3ce009a9e45c70c` |
| V3 checkpoint, withheld | `918d5d14792a508033f0f22d1acc0ce35da1caba58aae0e28d85acf1ce51a1a2` |
| Encoder source, withheld | `92705ef08c11c7c6283b7dad84ff87a9a3adce4dff86ed83dbee1c5eb23f9cd9` |
| Canonical encoder constants | `e141d56f74641ec77f4b44ec2615428dc3213c7fdfb2d860e0a6e18e7268753a` |

The canonical digest covers compact, key-sorted JSON for the character map and maximum length. The [constant excerpt](derived/encoder_constants_public.py) has the same constant digest but a different Python file digest. Neither it nor the [policy extract](derived/winner_policy_public.json) can replace the original pinned files.

## Boundaries

The verifier checks path safety, case collisions, missing and unexpected files, links, restricted formats and selected content patterns. It permits only the exact reviewed image paths and digests. It checks static SVG elements and PNG structure. It skips a normal Git metadata directory at the package root, if present. Empty directories carry no payload. The manifest records the expected Git mode for each file. Git object and mode checks are separate from the Python verifier.

Content checks are heuristic. They cannot prove the absence of every private value or encoded object. The verifier pins the approved [license](../LICENSE.md) by digest. It permits the contact link only on the two approved lines in the [README](../README.md) and [access guide](../docs/access-requests.md). It does not run inference, repeat the evaluation, deploy services or contact GitHub. See the [reproducibility guide](../docs/reproducibility.md).
