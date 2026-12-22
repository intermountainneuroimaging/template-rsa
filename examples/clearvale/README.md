# Clearvale (CV) template RSA

Everything specific to the Clearvale study: the analysis configs, the scripts that turn the raw study
files into BIDS inputs, the Flywheel notebooks, and the record of data deviations. The analysis
itself is the core pipeline (`workflows/`), driven by the configs here.

```
examples/clearvale/
├── configs/
│   ├── config-cv-kim2020-denoised.json   # main analysis: motion confounds + censoring (first 10 vol, FD > 0.9 mm)
│   ├── config-cv-kim2020-raw.json        # identical, without confounds / censoring
│   └── config-cv-traditional-rdm.json    # sanity check: classic RDM of the localizer (no masks / weights)
├── scripts/
│   ├── fetch_bold.py                # Flywheel -> only the BOLD runs, motion files and aparc+aseg a subject needs
│   ├── make_events.py               # PsychoPy stim.csv -> BIDS events.tsv (all sessions with --all)
│   ├── export_events.py             # events.tsv -> Flywheel-style names, zip for the HPC, Flywheel upload
│   ├── audit_stim.py                # audit of every session's PsychoPy logs (feeds analysis_deviations.md)
│   ├── make_confounds.py            # motion parameters + framewise displacement for the GLMs / censoring
│   ├── make_brain_mask.py           # aparc+aseg brain mask on the BOLD grid (traditional RDM config only)
│   ├── fig_template_matching.py     # methods figure: how one item instance is matched to every template
│   └── compare_traditional_rdm.py   # template RSA vs. traditional RDM on one subject
├── notebooks/
│   ├── 01_download_from_flywheel.ipynb     # one subject's stim files + preprocessed outputs
│   ├── 02_methods_figures.ipynb            # methods figures for the report (sub-090)
│   ├── 03_download_all_stim.ipynb          # every session's PsychoPy files
│   ├── 04_run_lengths_from_flywheel.ipynb  # volumes per run from the DICOM metadata -> sourcedata/run_lengths.csv
│   ├── 05_wm_operations_posthoc.ipynb      # WM statistics on the group raw tables (removal, valence, fidelity, N+1)
│   └── 06_rsa_summary_figures.ipynb        # Kim et al. 2020-style summary figures and tables, saved as one PDF
└── analysis_deviations.md           # data deviations and how they are handled (for the report)
```

## Where the data lives

The data are not in git (`data/` is ignored). Everything here expects the Clearvale BIDS folder at
`<repo>/data/cv-bids`, so on the HPC make that a symlink:

```bash
mkdir -p data && ln -s /path/to/Clearvale/cv-bids data/cv-bids
```

The scripts and notebooks also honour `CV_BIDS=/path/to/cv-bids` instead. The configs use paths relative
to the repo root (`data/cv-bids/...`), so run the pipeline from the repo root. The folder holds:

```
data/cv-bids/
├── sub-<s>/ses-<S>/func/*_events.tsv                       # from make_events.py
├── sourcedata/stim/...  sourcedata/run_lengths.csv          # notebooks 03 and 04
├── derivatives/bids-hcp/sub-<s>/ses-<S>/func/*_bold.nii.gz   # fetch_bold.py (bids-hcp outputs)
├── derivatives/confounds/...                                # make_confounds.py
└── out/kim2020_denoised/ ...                                # pipeline outputs
```

### Events on Flywheel and the HPC

The events from `make_events.py` are also on Flywheel, in each BOLD acquisition, under Flywheel-style
names: `func-bold_task-loc_dir-pa_run-01_desc-rsainputs_events.tsv` (next to the original
`desc-stimulus` / `desc-blocks` files). For the HPC the same files are zipped under BIDS names, in
their folders (`sub-090/ses-A1/func/sub-090_ses-A1_task-loc_dir-pa_run-01_desc-rsainputs_events.tsv`).
`export_events.py` makes both (a dry run on Flywheel unless `--upload`); unzip into the cv-bids folder:

```bash
unzip cv-events-rsainputs.zip -d data/cv-bids
```

These match the configs' `events_glob` as they are. Keep only one copy of each run's events under
cv-bids (these or the plain `make_events.py` output), or the run is read twice. (Flywheel-style names
without `sub-` / `ses-` also work: the pipeline then takes subject and session from the folders.)

## Run order

Flywheel steps use the saved CLI login (`fw login` once) or, in notebooks 01 and 03, a hidden prompt; no key is ever stored in a file.

1. **Run lengths and stimulus files (once, all subjects):** notebooks 04 and 03.
2. **Events (once, all sessions):** `python examples/clearvale/scripts/make_events.py --all`, then
   `python examples/clearvale/scripts/audit_stim.py` to refresh the audit, and
   `python examples/clearvale/scripts/export_events.py --upload` to put them on Flywheel and zip them.
3. **Per subject:**
   ```bash
   python examples/clearvale/scripts/fetch_bold.py --subject 090      # needs the Flywheel SDK
   python examples/clearvale/scripts/make_confounds.py --subject 090 --session A1
   ```
4. **Analysis:** list the subjects in the config's `pipeline.subjects` (or set it to `null` to run every
   subject under `derivatives/bids-hcp`), then
   ```bash
   python workflows/run_pipeline.py --config examples/clearvale/configs/config-cv-kim2020-denoised.json
   ```
   or, on the cluster,
   ```bash
   bash slurm/0_submit_rsa_pipeline.sh examples/clearvale/configs/config-cv-kim2020-denoised.json
   ```
   Repeat with `config-cv-kim2020-raw.json` for the no-denoising comparison.

The pipeline runs the template stage (templates + `kim2020` and `cv` validation) and the fidelity stage
(WM timecourse and encoding fidelity against each image's own template), the group stages, and the
common report (`out/kim2020_denoised/group/rsa_report.pdf`; per subject with
`workflows/generate_report.py --subject 090`).

5. **Post-hoc statistics:** `notebooks/05_wm_operations_posthoc.ipynb` reads only the group raw tables,
   `group/fidelity/raw/roi-vvs_target-{wmtimecourse,encodingfidelity}_scores.csv`, so it runs on a laptop
   from the HPC's `group/` folder (unzip it into `data/cv-bids/out/hpc_kim2020/group/`). Settings in its
   configuration cell (or the environment variables in brackets):
   - `RESULTS_DIR` (`RSA_RESULTS_DIR`): the folder that holds `group/`; `None` uses the config's
     `pipeline.output_dir`.
   - `SUBJECTS` (`RSA_SUBJECTS`): the inclusion list, as a list, a comma-separated string or a text file
     with one subject per line (`#` comments allowed). `None` keeps every subject in the tables.
   - `BASELINE_MODE` (`RSA_BASELINE_MODE`): `none` (default, raw similarity), `subject` or `group`.
   - `CONFIG_PATH` (`RSA_CONFIG`), the ROI, the target-set names, and the timing in seconds.

   It writes `stats_and_figures.pdf`, one CSV per table and `run_settings.json` (with the subjects
   included) to `<RESULTS_DIR>/posthoc/clearvale/roi-vvs_level-item/`. Sections:
   - timecourses by operation
   - removal (operation minus maintain) in 3-TR bins with onsets
   - operation × valence
   - switch-target tracking, once the config scores `switch_category` / `switch_item` extra sets
   - encoding fidelity
   - trial N+1 proactive interference
   - the group template validation matrix (item instance × item instance, mean over subjects). Items are
     in presentation order when every included subject saw the localizer in the same order (checked from
     the events.tsv files); otherwise alphabetical within category > subcategory, with a note saying which
     runs and subjects differ. In Clearvale 15 of the 68 subjects differ (run 1, and run 3 for sub-065),
     so it is alphabetical.

## Summary figures (notebook 06)

`notebooks/06_rsa_summary_figures.ipynb` makes the figures and tables used to compare with Kim et al. (2020), saving
them to `<RESULTS_DIR>/posthoc/clearvale_summary_figures/` as one PDF (`rsa_summary_figures.pdf`), a PNG per figure and
a CSV per table:
1. localizer validation matrix, all subjects, alphabetical
2. the same matrix for the subjects with an identical localizer order (checked from the events.tsv files),
   alphabetical vs. presentation order; needs the per-subject `sub-*/templates/*_validation-pairs.csv` files
   (`PAIRS_DIR` / `RSA_PAIRS_DIR`), otherwise skipped
3. and 4. encoding fidelity (target / related / others) in nine groups (all, faces, places × all, negative,
   positive), with a Tukey–Kramer table
5. WM target-similarity timecourses by operation: raw, and baseline-corrected on the last 3 view TRs (each
   operation's curve gets its own baseline)
6. each operation minus maintain, raw and baseline-corrected, with FDR-corrected window tests under each panel
7. positive vs. negative trials for each category × operation, baseline-corrected and raw, with FDR-corrected
   window tests; 7c: positive vs. negative for each operation minus maintain, one figure each for all trials,
   faces and places (baseline-corrected and raw)
8. trial N+1 encoding fidelity (same vs. different category bars) by the operation on trial N, with a table of every
   comparison
9. WM encoding as an image × template matrix: group heat maps and the rank of each image's own template within its
   category (raw and template-centred). Needs `group/fidelity/encoding_matrix/` from the HPC encoding-matrix step;
   skipped without it
10. same-category N+1 trials across the operation on trial N: the nine-group violins with no covariate and with a
    random picture intercept, each also as maintain − operation
11. picture quality behind the N+1 comparisons: which localizer-ranked pictures are in each pool. Needs `PAIRS_DIR`
12. N+1 time courses, same vs. different by the operation on trial N, without and with a pooled baseline

Sections 10–12 come from `_interactive_notebooks/rsa_nplus1.py`. The localizer rank of a picture is its group-mean
localizer score (similarity between its own localizer showings) ranked within faces or places, 1–36.

Sections 5–7 use seven 1.38 s windows from the operation cue to the end of the plotted trial (2.76–12.42 s), and the
time-series plots end there; section 12 uses six 1.38 s windows from N+1 onset (its table adds the 4.6–7.36 s encoding window).
The data's "item" category (neutral objects) is labelled "objects" in the figures.

Settings (environment variables in brackets): `RESULTS_DIR` (`RSA_RESULTS_DIR`), `PAIRS_DIR` (`RSA_PAIRS_DIR`),
`SUBJECTS` (`RSA_SUBJECTS`), `OUTPUT_DIR` (`RSA_FIGURES_OUT`), `ENCODING_MATRIX_DIR` (`RSA_ENCODING_MATRIX_DIR`).

## Open decisions

See `analysis_deviations.md`: whether to model the 710- vs. 770-volume run-length cohorts, and the subject
inclusion list (sub-104 pilot, sub-023 with 5 of 8 WM runs).
