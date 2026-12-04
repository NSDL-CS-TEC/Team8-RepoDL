# Reproducibility Assessment Report

## Repository assessed

- **Archive:** `Team8-RepoDL-main.zip`
- **Project:** *Decoding a subject-relative state from pre-event EEG: time-frequency images vs. raw signal*
- **Assessment scope:** static inspection of the submitted archive, including documentation, configuration, entry points, source scripts, result artifacts, and logs. The full data-preparation and training workflow was **not executed** because the 18 GB dataset is intentionally not bundled.
- **Overall rating:** **Substantially reproducible, with material provenance and environment gaps**

## Executive assessment

The repository is substantially stronger than a minimal reproducible experiment bundle. It contains the expected top-level structure (`README.md`, `config.yaml`, `train.py`, `evaluate.py`, `requirements.txt`, `src/`, `results/`, `figures/`, and `report/`), a central run configuration, documented commands, committed numerical outputs, evaluation scripts, and a defined policy for large artifacts.

A reviewer can reproduce the **reported statistical summaries and figures that depend only on committed outputs** by executing `python evaluate.py` and the figure-generation scripts from a clean checkout. Reproducing the **complete data-preparation and training workflow** remains conditional on manually acquiring the external EEG dataset and recreating a close-enough software/hardware environment. The repository does not yet provide machine-verifiable dataset integrity metadata, an executable environment specification beyond pip pins, complete provenance of the supplied snapshot, or a formal software license.

## Bundle-completeness check

| Required component | Status | Evidence and assessment |
|---|---:|---|
| `README.md` | Present | Documents research question, dataset acquisition, experiment details, commands, results, hardware, and storage policy. |
| `config.yaml` | Present | Central configuration for preparation, experiments, primary comparison, protocol constants, and evaluation settings. |
| `train.py` | Present | Orchestrates preparation and training stages from `config.yaml`. |
| `evaluate.py` | Present | Regenerates summaries, learning-rate selection, permutation testing, and paired bootstrap analyses from `results/`. |
| `requirements.txt` or `environment.yml` | Present, partial | Exact pip package pins are provided; no `environment.yml`, lockfile, hashes, or platform-specific environment definition is included. |
| `src/` | Present | Contains scripts for inventory, preprocessing, folds, image construction, model training, diagnostics, analyses, and report figures. |
| `results/` | Present | Includes CSV/NPZ predictions, statistical outputs, and logs needed for post-hoc evaluation. |
| `figures/` | Present | Contains report and diagnostic PNG/PDF figures. |
| `report/` | Present | Includes final report, presentation, summary, and an archive folder. |
| Dataset files | Intentionally absent | `data/` contains only `.gitkeep`; README specifies external acquisition and states the data volume is approximately 18 GB. |

## Documented reproducibility dimensions

| Requirement | Coverage | Evidence |
|---|---:|---|
| Dataset source and version | Complete | DOI, Figshare v2, licence, citation, recording details, duplicate-session treatment, and expected placement under `data/` are documented. |
| Preprocessing and augmentation | Complete | Continuous-recording band-pass filtering, decimation, window timing, session/channel normalization, artifact exclusion, labels, and explicit absence of augmentation are described. |
| Data split | Complete | Five subject-wise folds, fixed seeds `0, 1, 2`, separate internal validation subjects, and a test-fold isolation statement are documented. Fold assignments are stored in `results/folds.csv`. |
| Architectures and parameter counts | Complete | EEGNet and ResNet18 inputs, configuration, parameter counts, pretraining, and a logistic-regression baseline are specified. |
| Objective | Complete | Class-weighted binary cross-entropy on slow-class logits is stated. |
| Optimizer and schedule | Complete | AdamW, learning rates, weight decay, constant-rate policy, early stopping, and patience are documented. |
| Batch size and epochs | Complete | Batch sizes, 80-epoch maximum for the primary models, early stopping, and quick-mode settings are given. |
| Hardware | Good | RTX 3080/CUDA mixed precision and Apple M1 Pro/MPS float32 are described, including indicative runtimes. |
| Random seeds | Good | Training/fold seeds and fixed resampling seeds are documented and implemented. |
| Evaluation protocol | Complete | Primary and secondary metrics, threshold, subject-level eligibility, bootstrap confidence intervals, permutation procedure, and ablations are described. |
| Reproduction commands | Complete | Setup, smoke-test, preparation, main experiments, all-experiment, evaluation, and figure-generation commands are provided. |
| Storage policy | Complete | Large data, regenerated windows/images, checkpoints, committed compact outputs, and retention rationale are stated. |

## Positive reproducibility practices

1. **Single configuration entry point.** `config.yaml` exposes experiment selection, key hyperparameters, seeds, folds, training limits, primary comparison, and evaluation settings. `train.py` translates these settings into the `EEG_*` variables consumed by stage scripts.

2. **Clear staged workflow.** The README maps pipeline stages to concrete source scripts and expected outputs, which makes the workflow inspectable and easier to rerun incrementally.

3. **Meaningful smoke-test path.** `python train.py <experiment> --quick` runs one fold for three epochs and writes `_quick` outputs, reducing the risk of overwriting full results.

4. **Strong result-level reproducibility.** The repository retains compact fold-level CSVs, per-subject metrics, NPZ prediction scores, summary inputs, and logs. `evaluate.py` is explicitly designed to operate without the dataset when re-evaluating versioned results.

5. **Appropriate evaluation design.** The primary metric, subject-wise cross-validation, held-out validation subjects, paired comparison, and fixed-seed bootstrap/permutation procedures are all documented. The final log records the evaluation configuration and the number of permutations used.

6. **Explicit artifact policy.** Generated windows, image tensors, and most checkpoints are excluded because of size but are identified as regenerable. The Grad-CAM checkpoint is the documented exception.

7. **Environment version pins.** The package list uses exact versions and names Python 3.13 as the target interpreter, rather than leaving package versions unconstrained.

## Gaps preventing a fully reproducible and fully documented release

### High priority

1. **No machine-verifiable data provenance or integrity manifest**
   - The repository identifies the Figshare DOI and version, but it does not provide expected archive names, checksums, a manifest of expected `.set` files, or checksums for the source files.
   - The README notes a duplicate-session decision and says files differ by SHA-256, yet the actual hashes and a reproducible verification command are not published.
   - **Impact:** A reviewer cannot automatically verify that the downloaded and extracted data exactly match the data used for the reported experiments.
   - **Recommendation:** Add `data/MANIFEST.md` (or `data_manifest.csv`) with original archive filename, DOI/version, retrieval date, extraction layout, included/excluded session filenames, per-file SHA-256 values, and an expected final inventory: 61 sessions and 26 subjects. Add `python src/verify_data.py --data-dir data` to validate the manifest before preparation.

2. **No fully portable environment definition**
   - `requirements.txt` pins Python packages, but it does not capture OS, Python build, pip resolver output, CUDA toolkit/driver, PyTorch backend, MPS version, or package hashes.
   - The instructions tell CUDA users to install Torch separately for their CUDA version, which necessarily permits a different environment from the reported MPS configuration.
   - **Impact:** A new run can differ due to PyTorch backend and hardware behavior, and a reviewer cannot recreate the exact reported software stack from a single command on all platforms.
   - **Recommendation:** Provide at least one `environment.yml` or a platform-specific requirements set, such as `requirements-macos-mps.txt` and `requirements-cuda.txt`; add `pip freeze`/`conda env export --from-history` output, OS version, `python --version`, PyTorch version, backend availability, and CUDA driver/runtime details to an environment manifest.

3. **No end-to-end automated verification target**
   - The quick mode is useful, but the repository has no documented CI workflow, Makefile, task runner, or automated test that checks a fresh environment, configuration validity, data manifest, smoke run, and evaluation outputs.
   - **Impact:** Regressions in script interoperability, assumptions about working directories, or dependency changes may remain undetected.
   - **Recommendation:** Add a `Makefile` (or equivalent) with `make setup`, `make verify-data`, `make smoke`, `make evaluate`, and `make figures`; add CI that at least performs syntax checks, `python train.py --list`, configuration parsing, and a lightweight synthetic-data smoke test.

### Medium priority

4. **Snapshot lacks Git provenance**
   - The supplied ZIP expands without a `.git/` directory. No commit SHA, release tag, branch, or archival checksum is recorded in the README or results log.
   - **Impact:** The exact code version that generated the committed results cannot be uniquely identified beyond this archive.
   - **Recommendation:** Publish a tagged release; include the commit SHA and release date in `README.md`, `results/run_manifest.json`, and the report. Generate a checksum for the release archive.

5. **Missing formal licence and reuse terms for repository code**
   - The data licence is stated as CC BY 4.0, but the repository does not contain a root-level `LICENSE` file or explicit code licence.
   - **Impact:** Reuse, modification, and redistribution rights for the software and generated artifacts are unclear.
   - **Recommendation:** Add an appropriate code licence (for example, MIT, BSD-3-Clause, or Apache-2.0, as chosen by the authors) and distinguish it from the dataset licence and any third-party model-weight terms.

6. **Incomplete report-source provenance**
   - `report/README.md` states that LaTeX source files, report-number generation script, and report figure copies are kept locally rather than versioned. The final PDFs are present.
   - **Impact:** The PDFs can be read, and many root figures can be regenerated, but a reviewer cannot fully rebuild the submitted report document from repository sources.
   - **Recommendation:** Version the LaTeX/Markdown source, bibliography, and number-generation script, or provide a documented build procedure and a release artifact that packages all report sources.

7. **Training determinism is not fully specified or enforced**
   - The model scripts seed Torch per fold/seed and use NumPy generators for fold assignment, validation selection, and resampling. However, the repository does not state a deterministic-algorithm policy, set all relevant backend deterministic flags, or record backend nondeterminism caveats.
   - **Impact:** Numerical outputs may differ, especially across CUDA/MPS backends, even when nominal seeds match.
   - **Recommendation:** Document expected tolerance rather than bitwise identity; record `torch.use_deterministic_algorithms` status and backend flags; seed Python's `random` module if used later; record seed-to-fold/validation-subject assignments in a run manifest.

8. **Primary-run provenance is distributed across documentation and results**
   - The README identifies the primary models and the configuration identifies the primary pair, but no single machine-readable manifest links each reported table/figure to command, configuration hash, data manifest hash, host, runtime, and output files.
   - **Impact:** Auditing the exact origin of each central result requires manual interpretation.
   - **Recommendation:** Write `results/run_manifest.json` at the start of each run containing command line, Git SHA, config hash, data-manifest hash, timestamps, selected experiment, seeds, device, hardware/backend metadata, and generated file hashes.

9. **No explicit expected runtime, storage, and failure-recovery table for full reruns**
   - The README provides selected epoch durations and identifies large artifacts, but not expected total time, free-disk requirement, RAM/VRAM requirement, or recovery behavior if an intermediate stage fails.
   - **Impact:** Reviewers cannot plan a full rerun or distinguish a stalled execution from an expected long-running job.
   - **Recommendation:** Add an operational table with estimated duration per pipeline stage, required storage before/after preparation, tested RAM/VRAM, and commands for resuming or safely regenerating artifacts.

### Low priority

10. **No citation metadata file**
    - The data citation is documented, but the repository has no `CITATION.cff` or equivalent software citation record.
    - **Recommendation:** Add `CITATION.cff` with project title, authors, release tag/DOI if available, data citation, and preferred citation format.

11. **Configuration/code duplication can drift**
    - The `protocol` section is explicitly documentation-only, while several training constants remain in `src/`. This is acknowledged in comments, but it creates two locations that must remain synchronized.
    - **Recommendation:** Move all executable hyperparameters and protocol constants into a schema-validated configuration file, then generate documentation from it or validate equality in a test.

12. **Document a compatibility and expected-variance policy**
    - The README correctly warns that CUDA and MPS are not bitwise identical. It would be stronger to define acceptance criteria for reproduced metrics (for example, allowed deviation in balanced accuracy and AUROC) and identify which outputs should be exact versus approximate.

## Reproduction status by reviewer scenario

| Scenario | Expected status | Preconditions |
|---|---|---|
| Recompute summaries and statistics from committed results | Reproducible | Install dependencies; execute `python evaluate.py`. Results directory must remain intact. |
| Regenerate most report figures | Reproducible | Install dependencies; execute `python src/figuras_reporte.py` and `python src/figura_pipeline.py`. Two representation-dependent figures additionally require prepared artifacts. |
| Run a lightweight training smoke test | Partially reproducible | Dataset acquisition and preparation are required; use `--quick`. No automated test asserts expected smoke-test outputs. |
| Recreate full training results | Partially reproducible | External 18 GB dataset, correct extraction layout, compatible backend, substantial compute/storage, and manual environment recreation are required. Exact numerical matching is not guaranteed across MPS/CUDA. |
| Rebuild final report PDF from source | Not fully reproducible | PDF is available, but the report’s source/build inputs are intentionally absent. |

## Recommended remediation sequence

1. Add a data manifest with SHA-256 hashes, download/extraction instructions, expected file inventory, and a validation script.
2. Add a release tag, repository `LICENSE`, `CITATION.cff`, release-archive checksum, and commit identifier in the documentation/results manifest.
3. Provide portable environment files and a tested-platform matrix covering macOS/MPS and CUDA.
4. Add a machine-readable run manifest that captures configuration, data, code, environment, device, and artifact hashes.
5. Add an end-to-end smoke-test target and CI checks.
6. Version the report source and automated report-build inputs.
7. Publish a resource budget and tolerance policy for cross-platform reruns.

## Final conclusion

The submission meets the requested **minimal reproducible experiment bundle structure** and documents nearly all core methodological dimensions: data source/version, preprocessing, labels, split, architectures and parameter counts, objective, optimizer, schedule policy, batch size, epoch limits, hardware, seeds, evaluation protocol, commands, and artifact storage. Its retained result files also make post-hoc evaluation particularly auditable.

The principal limitations concern reproducibility **from raw external data to trained models** rather than reproducibility of the supplied analyses: data integrity is not machine-verifiable, the runtime environment is not fully portable or archived, code provenance is not release-pinned in the delivered snapshot, report sources are incomplete, and no automated end-to-end verification is provided. Addressing the high-priority items would elevate the repository from a well-documented academic project to a robust, independently reproducible research release.
