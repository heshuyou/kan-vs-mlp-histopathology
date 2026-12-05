# Do KAN Heads Outperform MLP Heads in Histopathology? A Parameter-Aligned Audit

Code, split lists and result files for the manuscript of the same name
(manuscript prepared for *PeerJ Computer Science*).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24856175.svg)](https://doi.org/10.5281/zenodo.24856175)
Release **v1.1.1** (4 Dec 2026) | code MIT, lists and result files CC BY 4.0

**Changes in v1.1.1** (released with the revised manuscript): every source comment,
docstring, console message and stored result note is now in English; no earlier release
contained non-English text in the code, the JSON notes or the class labels written by the
error analysis. No numerical result, split list or protocol parameter changed in this
release, so every number in v1.1.0 remains valid; only the wording of comments, printed
messages and the `note_runs` field of the cached result files was translated, and
`CHECKSUMS.sha256` was regenerated accordingly.
Archived at Zenodo: v1.1.1 is [10.5281/zenodo.24856175](https://doi.org/10.5281/zenodo.24856175); v1.1.0 is [10.5281/zenodo.24616278](https://doi.org/10.5281/zenodo.24616278); all versions [10.5281/zenodo.24301467](https://doi.org/10.5281/zenodo.24301467)

The study asks one question: when a KAN head is given the same parameter budget as the
MLP it is compared with, does it still win on histopathology patch classification? The
repository contains everything needed to (i) recompute every statistic in the paper from
the stored per-seed accuracies without touching a GPU, and (ii) re-run the full protocol
from the raw image datasets.

Every table and every figure is produced from a JSON file that stores the **per-seed**
accuracy vectors, not from a rounded number typed into a script. Means, spreads, paired
*t*-tests, confidence intervals, TOST equivalence tests and the MDD calculation all
recompute from those vectors, so a reader can re-derive any cell in the paper.

## What is in here

```
.
├── README.md
├── LICENSE                    # MIT (code); result files and lists are CC BY 4.0
├── CITATION.cff               # machine-readable citation, DOI of this release
├── requirements.txt
├── CHECKSUMS.sha256          # sha256 of every file in the release
├── md5_lc25000.csv           # the 23,720-patch de-duplicated LC25000 inventory
├── lists/                    # split lists: "<relative path> <label>" per line
│   ├── train_clean.txt       18,976 lines  (LC25000, de-duplicated)
│   ├── val_clean.txt          4,744 lines  (LC25000 report partition)
│   ├── train_crc.txt / val_crc.txt          (CRC-VAL-HE-7K, 9 classes)
│   ├── train_mhist.txt / val_mhist.txt      (MHIST, binary)
│   ├── bk_all.txt                           (BreaKHis, 7,909 patches)
│   └── mkfold/dsfold*.txt                   (BreaKHis official patient-level folds)
├── code/                     # all scripts, plus the result files they write
│   └── figures/              # figure scripts (nf_data.py reads ../ results by default)
├── figures/                  # exported Fig. 1-5 (PDF), 200-dpi previews, and the CSV
│                             # behind each panel
└── docs/RESULTS.md           # manuscript item -> script -> result file
```

`code/` holds both the scripts and the JSON files they produce. The runners write their
output next to themselves, so running a script in place regenerates exactly the shipped
file. This is deliberate: it keeps the deposited numbers traceable to one command line.

## What is *not* in here

* The four image datasets (LC25000, CRC-VAL-HE-7K, MHIST, BreaKHis). Download them from
  their original sources; see *Data layout* below.
* The frozen feature caches (`*.npz`, 3.9 GB). They are reproducible with
  `code/extract_cnn_feats.py` and `code/extract_hf_feats.py`, and the paper's
  Data-availability statement does not deposit them. `code/` contains only the
  per-seed result JSON, which is small, so the statistics and figures can be rebuilt
  without the caches.

## Setup

Python 3.10. The runs in the manuscript used:

| package                               | version                  |
| ------------------------------------- | ------------------------ |
| torch                                 | 2.13.0 (CUDA 12.6 build) |
| torchvision                           | 0.28.0                   |
| numpy / scipy                         | 2.2.6 / 1.15.3           |
| scikit-learn                          | 1.7.2                    |
| matplotlib                            | 3.10.9                   |
| transformers / huggingface_hub / timm | 5.16.1 / 1.33.0 / 1.0.31 |

```bash
conda create -n kan-audit python=3.10 && conda activate kan-audit
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The pathology foundation models are gated on Hugging Face. Put a read token in
`~/.cache/huggingface/token` (or point `HF_TOKEN_FILE` at it) before running
`extract_hf_feats.py`:

```bash
export HF_TOKEN_FILE=/path/to/token
```

## Data layout

All scripts resolve the dataset root from one environment variable, `KAN_BASE`
(default: `../data` relative to the repository root). Point it at a directory that
contains:

```
$KAN_BASE/
├── jpg/                 LC25000 (5 classes, 25,000 files, colon_aca*/colonn*/lungaca*/lungn*/lungscc*)
├── CRC-VAL-HE-7K/       9 class folders ADI BACK DEB LYM MUC MUS NORM STR TUM
├── MHIST/MHIST/images/  MHIST_*.png
├── BreaKHis_v1/         histology_slides/breast/{benign,malignant}/...
└── mkfold/              dsfold1..5.txt (copy of lists/mkfold/)
```

The split lists are read by file name relative to `KAN_BASE`, so copy them next to the
data once:

```bash
export KAN_BASE=/path/to/data
cp lists/*.txt "$KAN_BASE"/ && cp -r lists/mkfold "$KAN_BASE"/
```

Result files are read from and written to the directory the script lives in
(`code/`). Override with `KAN_DATA` if you want to keep the deposit pristine:

```bash
export KAN_DATA=/path/to/scratch
```

All commands below are meant to be run **from `code/`**.

## Fast path: rebuild every table and figure from the shipped results (CPU only, minutes)

```bash
cd code

python rev_stats.py            # Table 3 (24 cells, CIs, TOST, MDD, Holm) + rev_cells.csv
python rev_mhist_b0_scale_summary.py   # Table S12 (rescaling, second compressed source)
python summarize_reruns.py     # optional: markdown digest of every result file

cd figures
python make_fig1.py                    # Fig. 1  gain ladder   -> fig1_gain_ladder.pdf/.svg/.tiff/.csv
python make_fig2.py                    # Fig. 2  gain vs spread
python make_fig3_decision_point.py     # Fig. 3  decision point
python make_fig4_capacity.py           # Fig. 4  parameters vs accuracy
python make_fig5.py                    # Fig. 5  confusion matrix
```

Table 8 (`mhist_domstats.json`, `rev_squash_stats.json`) is computed by
`domain_stats.py` and `rev_squash_stats.py` **from the feature caches**, which are not
deposited; the two JSON files in `code/` are their output and are read directly by the
reader who only wants to check the numbers.

The runners write their CSV, PDF, SVG and TIFF next to the script (in `code/figures/`);
the exports committed under `figures/` are byte-identical to what these commands produce
from the JSON in `code/` (checked for all five figures: the CSV hashes match, and
`rev_stats.py` reproduces `rev_stats_summary.json` exactly).

## Manuscript item -> script -> result file

| Manuscript item                                   | Script                                                                                                                                          | Result file (in `code/`)                                                                                                                                             |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Table 1 — LC25000, four heads, ResNet50           | `rerun_protocol.py --task lc5 --backbone resnet50`                                                                                              | `lc25000_threeway_resnet50_n20.json`                                                                                                                                 |
| Table 1 — same, EfficientNet-B0                   | `rerun_protocol.py --task lc5 --backbone efficientnet_b0`                                                                                       | `lc25000_threeway_efficientnet_b0_n20.json`                                                                                                                          |
| Table 2 — six further sources, LC25000            | `rerun_protocol_fm.py --feats lc25000_feats_<src>.npz`                                                                                          | `featsrc_<src>_20seed.json`                                                                                                                                          |
| Table 3 — 24 Chebyshev cells, adjudication        | `rev_stats.py`                                                                                                                                  | `rev_stats_summary.json`, `rev_cells.csv`                                                                                                                            |
| Table 4 — nine-class CRC, Chebyshev               | `rerun_protocol.py --task crc9 --heads probe,narrow,cheb,wide`                                                                                  | `crc9_threeway_n20.json`                                                                                                                                             |
| Table 4 — same, B-spline block                    | `rerun_protocol.py --task crc9` (B-spline heads, separate run)                                                                                  | `crc9_threeway_bspline_n20.json`                                                                                                                                     |
| Table 5 — CRC, eight feature sources              | `rerun_protocol_fm.py --feats crc9_feats_<src>.npz --train-file train_crc.txt --val-file val_crc.txt`                                           | `crc9_fm_<src>_20seed.json`                                                                                                                                          |
| Table 6 — four independent partitions             | `rev_secondsplit.py --dataset lc` / `--dataset crc`                                                                                             | `rev_secondsplit_lc_r50_cheb.json`, `rev_secondsplit_crc_dino_bs.json`                                                                                               |
| Table 7 — MHIST, eight feature sources            | `rerun_protocol_fm.py --feats mhist_feats_<src>.npz --train-file train_mhist.txt --val-file val_mhist.txt`                                      | `mhist_fm_<src>_20seed.json`                                                                                                                                         |
| Table 8 — input-domain statistics                 | `domain_stats.py`, `rev_squash_stats.py`                                                                                                        | `mhist_domstats.json`, `rev_squash_stats.json`                                                                                                                       |
| Table 9 — cross-dataset transfer                  | `crc_cross_v2.py --src <src>`; `diag_threshold.py --src <src>`; `rev_thresh_source.py`                                                          | `crossv2_<src>.json`, `diag4_<src>.json`, `rev_thresh_source.json`                                                                                                   |
| Table 10 — B-spline vs matched MLP                | `bspline_kan_experiment.py`; `bspline_kan_b0.py`; `threeway_extras.py --job nobase`; `mlp_at_nobase_budget.py`; `threeway_extras.py --job b256` | `bspline_kanresnet50_b512_result.json`, `bspline_kan_b0_result.json`, `threeway_nobase_result.json`, `mlp_at_nobase_budget_result.json`, `threeway_b256_result.json` |
| Table 11 — Chebyshev ablations                    | `threeway_extras.py --job ablation` / `--job l1`                                                                                                | `threeway_ablation_result.json`, `threeway_l1_result.json`                                                                                                           |
| Table 12 — parameter count, FLOPs, latency        | `efficiency_measure.py`; `timing_repeat.py`; `rev_bench.py`                                                                                     | `timing_repeat_result.json`, `rev_bench.json`                                                                                                                        |
| Table 13 — literature comparison                  | —                                                                                                                                               | no file: values are quoted from the cited papers                                                                                                                     |
| Table 14 — BreaKHis 200x, five folds              | `bk_audit.py --src <src> --mag-tr 200`                                                                                                          | `bk200_<src>.json`                                                                                                                                                   |
| Table 15 — strict variant (patient 13412 removed) | `bk_audit.py --src <src> --strict`                                                                                                              | `bk200s_<src>.json`                                                                                                                                                  |
| Table 16 — 200x -> 100x / 400x transfer           | `bk_audit.py --src <src> --mag-te 100` / `--mag-te 400`                                                                                         | `bkx200_{100,400}_<src>.json`                                                                                                                                        |
| Fig. 1 — gain ladder                              | `code/figures/make_fig1.py`                                                                                                                     | reads Tables 1, 2, 5, 7, 14-16 files                                                                                                                                 |
| Fig. 2 — margin vs seed spread                    | `code/figures/make_fig2.py`                                                                                                                     | same set                                                                                                                                                             |
| Fig. 3 — decision point                           | `code/figures/make_fig3_decision_point.py`                                                                                                      | `rev_thresh_source.json`, `diag4_<src>.json`                                                                                                                         |
| Fig. 4 — capacity curve                           | `code/figures/make_fig4_capacity.py`                                                                                                            | `threeway_sweep_result.json`, `threeway_ablation_result.json`                                                                                                        |
| Fig. 5 — error structure                          | `code/figures/make_fig5.py`                                                                                                                     | `threeway_error_result.json`                                                                                                                                         |
| §5.2 support-set sweeps                           | `rerun_protocol_fm.py --scale` / `--grid-range`                                                                                                 | `sweep_crc9_<src>_*.json`, `rev_mhist_phikon2_scale{1,2,4}.json`                                                                                                     |
| Table S12 — rescaling, second compressed source   | `rerun_protocol_fm.py --scale {1,2,4}` on `mhist_feats_b0.npz`; `rev_mhist_b0_scale_summary.py`                                                  | `rev_mhist_b0_s{1,2,4}_n20.json`, `rev_mhist_b0_scale_summary.json`                                                                                                 |
| §5.5 grouped split                                | `build_group_split_final.py`; `rerun_protocol.py --mode group3 --groupset group2`                                                               | `lc25000_group2_*_n20.json`, `lc25000_group2_stats.json`                                                                                                             |
| §4.1 probe ceilings                               | `linear_probe_eval.py`                                                                                                                          | `linearprobe_*.json`                                                                                                                                                 |
| §4.2 selection-slice leak check                   | `selection_split_check.py`                                                                                                                      | `selection_split_result.json`                                                                                                                                        |
| §5.6 sample-size curve                            | `learning_curve.py`                                                                                                                             | `lc25000_learning_curve_resnet50.json`                                                                                                                               |

`<src>` ranges over `resnet50`, `b0` (= EfficientNet-B0), `phikon`, `phikon2`,
`dinov2l`, `uni`, `uni2h`, `virchow2`. The CRC and MHIST files use `b0` where the LC
files spell out `efficientnet_b0`, and the CRC ResNet50 cache is spelled
`crc9_resnet50_feats.npz`. The 20 seeds are fixed in `DEFAULT_SEEDS`:
42, 123, 2024, 7, 99, then 100 to 1500 in steps of 100 — identical across heads
within every table, which is what makes the paired tests valid.

## Re-running the protocol from raw images

```bash
cd code

# 1. de-duplicate LC25000 by MD5, stratified 80/20; same for CRC-VAL-HE-7K
python build_clean_split.py          # -> ../lists/train_clean.txt, val_clean.txt, train_crc.txt, val_crc.txt
python data_audit.py                 # duplicate / leakage / size audit (read-only)
python make_md5_inventory.py         # -> md5_lc25000.csv (23,720 rows, one hash per image)

# 2. cluster-aware variant of the split (pair + NCC table rebuilt from the lists)
python build_group_split_final.py    # -> train_group2.txt, val_group2.txt, lc25000_group2_stats.json

# 3. BreaKHis patient folds and magnification slices; MHIST lists
python make_bk_lists.py              # -> bk_all.txt, bk_f{1..5}_{tr,te}{40,100,200,400}[_strict].txt
python make_mhist_lists.py

# 4. frozen features (ImageNet CNN at 224, ImageNet normalisation, GAP)
python extract_cnn_feats.py --backbone resnet50 --lists train_clean.txt val_clean.txt --out lc25000_feats_resnet50.npz
python extract_hf_feats.py --model phikon --lists train_clean.txt val_clean.txt --out lc25000_feats_phikon.npz

# 5. the three-way protocol: 90/10 of the 80 % training half, the 20 % holdout untouched
python rerun_protocol.py --task lc5 --backbone resnet50 --mode threeway \
       --seeds 20 --seed_start 0 --resume \
       --heads probe,narrow,cheb,wide,bspline \
       --out lc25000_threeway_resnet50_n20.json

python rerun_protocol.py --task crc9 --mode threeway --seeds 20 --seed_start 0 --resume \
       --heads probe,narrow,cheb,wide --out crc9_threeway_n20.json

# 6. the same protocol on a cached feature source
python rerun_protocol_fm.py --feats lc25000_feats_phikon.npz --out featsrc_phikon_20seed.json
python rerun_protocol_fm.py --feats crc9_feats_dinov2l.npz --train-file train_crc.txt --val-file val_crc.txt \
       --out crc9_fm_dinov2l_20seed.json

# 7. ablations, controls, robustness
python threeway_extras.py --job ablation --seeds 10
python threeway_extras.py --job l1 --seeds 10
python threeway_extras.py --job nobase --seeds 20
python threeway_extras.py --job b256 --seeds 10
python threeway_extras.py --job sweep --seeds 10
python threeway_extras.py --job error --seeds 3
python mlp_at_nobase_budget.py

# 8. cross-dataset transfer and decision-point analysis
python crc_cross_v2.py --src dinov2l --out crossv2_dinov2l.json
python diag_threshold.py --src dinov2l --out diag4_dinov2l.json
python rev_thresh_source.py --sources dinov2l,phikon,uni,virchow2 --out rev_thresh_source.json

# 9. BreaKHis, four seeds per official fold
python bk_audit.py --src phikon2 --mag-tr 200 --out bk200_phikon2.json
python bk_audit.py --src phikon2 --strict --out bk200s_phikon2.json
python bk_audit.py --src phikon2 --mag-te 100 --out bkx200_100_phikon2.json

# 10. statistics and figures
python rev_stats.py
cd figures && for f in make_fig1 make_fig2 make_fig3_decision_point make_fig4_capacity make_fig5; do python $f.py; done
```

`run_reruns.py --list` prints the ordered plan of the re-runs with an estimated
runtime per step; `--only N` runs a single step; every step resumes from the seeds
already present in its output JSON, so an interrupted run is never lost.

## The protocol in one paragraph

The 80/20 split is stratified and content-hash clean (MD5-identical files are removed
before splitting: 1,280 redundant LC25000 images). The training half is cut again into
17,078 train / 1,898 selection patches, and the epoch is chosen on the selection slice;
the 4,744-patch report partition is evaluated once. Every head in a table sees the same
seeds, the same optimiser settings and the same epoch budget. The comparison is
always against the MLP whose width gives it the *same* parameter count as the KAN head
(Chebyshev head: 1,635,941 parameters, matched MLP H=528: 1,643,141; B-spline head:
2,453,344, matched MLP H=708: 2,458,181; spline-only control without the linear base
weight: 2,180,800). The competitor is therefore the MLP, not a smaller or larger network, and
"KAN wins" is only claimed when a paired *t*-test over the shared seeds supports it. The
adjudication of Table 3 uses three explicit verdicts — *not testable* when the matched
MLP is already at 99.5 % or its seed deviation is exactly zero, *equivalent* when the
90 % interval of the difference lies inside ±0.3 pp, *inconclusive* otherwise — so
saturated cells are never silently counted as wins.

## Reproducibility checks performed for this release

* Five of five figures regenerate byte-identically (CSV hash match) from the JSON in
  `code/` with `KAN_DATA=code`.
* `rev_stats.py` regenerates `rev_stats_summary.json` and `rev_cells.csv` byte-identically,
  i.e. the 24-cell adjudication of Table 3 is reproducible from the per-seed files.
* `md5_lc25000.csv` has exactly 23,720 rows (18,976 train + 4,744 report) and 23,720
  distinct hashes, which is the count the paper's Data-availability statement promises.
* Every script compiles under Python 3.10 and contains no absolute path; the two
  dataset roots are environment variables (`KAN_BASE`, `KAN_DATA`).

## Notes and limitations

* The feature caches are not deposited, so a full re-run needs the gated models and a
  GPU; recomputing the statistics and figures needs neither.
* `figures/nf_style.py` optionally imports a panel-alignment checker that lives outside
  this repository. If it is not importable the check is skipped and the export proceeds
  unchanged; the exported PDFs under `figures/` are the ones used in the manuscript.
* Batches, epochs and seed lists are the values in the scripts' `meta` blocks and
  `DEFAULT_SEEDS`; the manuscript's Table 12 latency numbers come from
  `timing_repeat_result.json` (5 rounds, 20 warm-up + 200 timed iterations, batch 1).
* Early exploratory scripts that produced superseded numbers (a first cross-dataset
  protocol, a first nine-class single-run table, a plain width sweep) are not included;
  what is here is the run set behind the submitted version.

## License and citation

Code: MIT. The result JSON files and lists are released under CC BY 4.0. If you use
this material, please cite the manuscript:

```bibtex
@article{kanheads2026,
  title   = {Do KAN Heads Outperform MLP Heads in Histopathology? A Parameter-Aligned Audit},
  author  = {He, Shuyou and Zhang, Dongqing and Jia, Ning and Wen, Shuang},
  journal = {PeerJ Computer Science},
  year    = {2026},
  note    = {Under review; code and results: \url{https://doi.org/10.5281/zenodo.24856175}}
}
```
