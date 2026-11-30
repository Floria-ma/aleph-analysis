# Tracking-smearing stress test

This folder runs tracking-smearing inference and measures the change in jet-tag
efficiencies. Heatmaps are off by default.

Large ROOT files, model files, score files, and results are not stored in Git.

## 1. Setup

```bash
git clone https://github.com/andiewhitlow/R_b.git
cd R_b/evaluation/tracking_smearing_stress
python -m pip install -r requirements.txt
```

Check that inference supports tracking variations:

```bash
python ../inference.py -h
```

## 2. Run inference

Run this on a batch worker or interactive allocation. Do not run the full job on
a login node.

```bash
python run_stress_inference.py \
  --analysis-dir ../.. \
  --mc-dir /path/to/eventlevel/mc \
  --model /path/to/model.onnx \
  --preprocess /path/to/preprocess.json \
  --translation ../translations/translations.json \
  --output-dir /path/to/tracking_stress_scores \
  --strengths 100 200 300 \
  --workers 2
```

The three cards apply the standard, double, and triple tracking corrections.
The runner skips completed files, so the same command can be used to resume.
Progress is written to `inference_status.csv`.

## 3. Calculate efficiencies

This step creates CSV tables and the migration summary plot. It does not create
heatmaps unless `--make-heatmaps` is added.

```bash
python analyze_efficiencies.py \
  --mc-dir /path/to/eventlevel/mc \
  --nominal-score-dir /path/to/output_scores_model_20260305_withnewks_standardized \
  --stress-score-dir /path/to/tracking_stress_scores \
  --output-dir /path/to/tracking_stress_results
```

Thrust, the jet/event selections (`analysis/selections/*.json`, override with
`--objectselection` / `--eventselection`), the tag definitions and the efficiency
and rho calculation are all taken from `analysis/`, so they follow the Rb analysis.

Use `--limit-files 5` for a short test. To create the heatmaps later, add
`--make-heatmaps` to the command.

## Outputs

- `single_tag_efficiency_stress_scan.csv`: single-jet efficiencies and shifts
- `double_tag_efficiency_stress_scan.csv`: double-tag efficiencies and shifts
- `single_tag_migration_stress_scan.csv`: jets that changed tag
- `double_tag_migration_stress_scan.csv`: events that changed tag pair
- `selection_audit_by_file.csv`: event counts after each selection step
- `smearing_parameter_values.csv`: tracking parameters used in each variation
- `tracking_efficiency_shifts.json`: efficiency (relative) and rho (absolute)
  shifts per strength; input to `analysis/Rb_analysis.py --tracking_variation_json`
- `full_sample_migration_vs_smearing_strength.png`: migration summary

## Tag definitions

```text
Q: B > 0.855
S: 0.601 < B <= 0.855
L: 0.396 < B <= 0.601
C: B <= 0.396 and C > 0.605
X: B <= 0.396 and C <= 0.524
U: all remaining jets
```

Thrust is calculated from jet constituents before jet selection. Efficiencies
are calculated after requiring exactly two selected jets. UU events are removed
from the efficiency denominators, and categories containing U are not reported.

`oscar_job_template.sbatch` is a Slurm example. On lxplus, use the same Python
command inside the collaboration's normal HTCondor job.
