# Reproducibility and missing inputs

**Available here** — Inspect source, check package integrity and review [saved aggregate results](research-evidence.md). Full model inference, training and deployment require restricted inputs or infrastructure. Locked holdout reevaluation is not provided.

From the package root, run the following command with Python 3.11 or later.

```console
python -I -B -S VERIFY_PUBLIC_PACKAGE.py
```

No TensorFlow installation is needed for this check. The [integrity guide](../publication/PUBLICATION_INTEGRITY_REPORT.md) explains what a passing result establishes and how to supply a trusted digest. A hash identifies a file, but cannot reconstruct missing data.

| Task | What can be reviewed here | What is still required |
| --- | --- | --- |
| Source inspection | Historical training, policy and evaluation source, protocols and selected integration modules | Use the source map to identify extracts. The two data preparation excerpts deliberately omit literal values. |
| Byte verification | Public manifest, source map, standard-library verifier | An independently trusted manifest digest to detect replacement of the entire manifest. Original source files are needed for an independent comparison to historical bytes. |
| Unit testing | Historical evidence reports 140 passes and 3 Windows symlink skips across three research suites. A separate suite recorded 14 passes with a mocked worker. | No research suite was run for this selection. The demo tests require a complete bundle, including the H5. |
| Offline inference | Adapter, isolated worker, CLI source, metadata and pins | Private authenticated model bundle including the exact encoder source, Linux CPU, libseccomp and compatible Python packages. Even check-only reads the model file. |
| Evaluation | Aggregate results, confusion counts and selection criteria | Restricted inputs and the historical workspace are absent. Respect the single-access holdout policy. Use a separately approved protocol and independent data for any new evaluation. |
| Training | Trainer, three configuration recipes and epoch histories | Historical source tree, datasets, exclusion ledger, pinned inputs, checkpoints and authorized environment. |
| Deployment | Selected scheduler and health logic and historical lab evidence | Full service source, images, fresh provisioned configuration, access controls and a separate lab acceptance test. |

## Read the environment records separately

The historical V3 records name Python 3.11.9, TensorFlow 2.13.1, Keras 2.13.1, NumPy 1.24.3 and h5py 3.8.0. The candidate requirements preserve four ML pins. The baseline record also identifies scikit-learn 1.4.2. The V3 preparation manifest records idna 3.20, the benchmark preparation record gives 3.3 and an application image lists 3.19. These belong to different tasks. No combined lockfile or fresh installation has been validated.

## Historical layout

The common helper resolves a sibling Legacy project. The V3 trainer derives a workspace from the experiment directory, verifies pinned files and compares the recorded source location. The V2 pipeline protects an additional historical evaluator and several previous inputs. The current tree intentionally lacks those paths. The original data verifier can read restricted splits and write reports. Use the [public verifier](../VERIFY_PUBLIC_PACKAGE.py) for package checks.

## Inference boundary

The trained model weights are intentionally excluded from this repository.

Inference requires separately authorized model artifacts and compatible dependencies.

The [constant excerpt](../publication/derived/encoder_constants_public.py) reproduces the character map and input length for review. Its Python file digest differs from the pinned source. Neither this excerpt nor the [policy extract](../publication/derived/winner_policy_public.json) can substitute for a bundle component. The archived checksum list is reference metadata. The required files are deliberately absent. The worker retains its isolation guard. No prediction or downloadable model is offered here.
