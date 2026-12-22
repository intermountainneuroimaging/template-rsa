# MindMem template RSA

Same analysis as Clearvale (`../clearvale`), on the MindMem study. Config:
[configs/config-mindmem-kim2020-denoised.json](configs/config-mindmem-kim2020-denoised.json).

| | Clearvale | MindMem |
|---|---|---|
| Operations | maintain, suppress, switch, clear | maintain, suppress, breath (redirect internal), track (redirect external) |
| Localizer | faces, places, neutral items | faces and places only: 72 images (18 per valence x category), once in each of 3 runs |
| Events | `make_events.py`, in the BIDS folder | `scripts/make_events.py`, in a separate folder (the BIDS folder is not changed) |
| Subjects | `pipeline.subjects` | the 59 in the MindMem MVPA subject list |
| Paths | relative (`data/cv-bids`) | absolute, `/pl/active/banich/studies/mindmem` |

Without the neutral items, each category's localizer mask is faces vs. places only, and `others` is the
other category only. Keep that in mind when comparing values with Clearvale.

## Running on the HPC

Everything the analysis writes goes under `/pl/active/banich/studies/mindmem/analysis/rsa_kim2020`. Run from the
repo root, with betaestimation cloned next to the repo.

```bash
STUDY=/pl/active/banich/studies/mindmem
RSA=$STUDY/analysis/rsa_kim2020
CONFIG=examples/mindmem/configs/config-mindmem-kim2020-denoised.json
```

**1. Check the inputs** (each should list files; 4001 is an example):

```bash
ls $STUDY/bids/sub-4001/ses-*/func/*_stim.csv
ls $STUDY/analysis/bids-hcp/sub-4001/ses-*/func/*_space-MNI152NLin6Asym_desc-preproc_bold.nii.gz
ls $STUDY/analysis/bids-hcp/sub-4001/ses-*/func/*_desc-confounds_timeseries.tsv
ls $STUDY/analysis/HCPPipe/sub-4001/ses-*/MNINonLinear/aparc+aseg.nii.gz
```

**2. Events and confounds** (once):

```bash
module load anaconda
conda activate incenv
python examples/mindmem/scripts/make_events.py --stim-root $STUDY/bids --out-root $RSA/events
for d in $STUDY/analysis/bids-hcp/sub-*/ses-*; do
  s=$(basename $(dirname $d)); e=$(basename $d)
  python examples/clearvale/scripts/make_confounds.py --subject ${s#sub-} --session ${e#ses-} \
      --in-root $STUDY/analysis/bids-hcp --out-root $RSA/confounds
done
```

`make_events.py` lists any run it could not convert. In the local archive two localizer logs are empty (0 bytes):
sub-4024 run 03 and sub-4038 run 01. The original PsychoPy files are intact, so if the HPC copies are empty too,
replace them before going on; otherwise those two subjects run with 2 localizer runs instead of 3.

To try one subject first, copy the config, set `pipeline.subjects` to `["4001"]` and change `kim2020_denoised` to
another folder name in `output_file` and `output_dir`.

**3. Submit** (three chained jobs: spreadsheet and validation, one array task per subject, group stages and report):

```bash
bash slurm/0_submit_rsa_pipeline.sh $CONFIG
```

**4. Follow it:** `squeue -u $USER`; logs are in `logs/`. If a stage fails, the later ones stay pending
(`DependencyNeverSatisfied`): `scancel` them, fix the cause, then resubmit everything or one stage:

```bash
sbatch slurm/1_sbatch_generate_master_spreadsheet.sh $CONFIG
sbatch --array=1-59 slurm/2_batch_run_rsa_workflow.sh $CONFIG
sbatch slurm/3_sbatch_generate_report.sh $CONFIG
```

Results: `$RSA/kim2020_denoised/group/rsa_report.pdf`, with the group tables next to it.
