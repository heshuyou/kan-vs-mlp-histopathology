# Parameter-aligned audit of Kolmogorov–Arnold and MLP classification heads for histopathological images

Code, split lists and result files for the manuscript *Do Kolmogorov–Arnold Network Classification Heads Outperform Parameter-Matched Multilayer Perceptrons in Histopathology? A Controlled Audit* (PeerJ Computer Science).

Release **v1.1.3** (18 Dec 2026) | code MIT, lists and result files CC BY 4.0

Contents:

| Section | Content |
|---|---|
| [Description](#description) | what the project is, what a reader can do with it |
| [Dataset information](#dataset-information) | the four corpora, their sources, licences, what is and is not redistributed |
| [Code information](#code-information) | repository layout, what each script does, what each result file contains |
| [Usage instructions](#usage-instructions) | how to rebuild every number and figure, and how to re-run the full protocol |
| [Requirements](#requirements) | Python version, packages, model access |
| [Methodology](#methodology) | the split, the matching rule, the seed plan, the adjudication rule |
| [Citations](#citations) | manuscript, datasets, and pretrained models |
| [License and contribution guidelines](#license-and-contribution-guidelines) | licence terms, how to report a problem |
| [Version history](#version-history) | changes between releases |

---

## Description

The project asks one question: **when a Kolmogorov–Arnold network (KAN) classification head is given the same parameter budget as the multilayer perceptron (MLP) it is compared with, does it still win on histopathology patch classification?**

The repository contains everything needed to answer that question from two directions:

1. **Recompute every statistic in the paper from the shipped per-seed accuracies, on a CPU, in minutes.** No GPU, no image download. Each reported number is read from a JSON file, and wherever the number summarises a run over seeds that file stores the per-seed accuracy vector itself, never only a rounded value typed into a script. Means, spreads, paired *t*-tests, confidence intervals, TOST equivalence tests and the minimum detectable difference all recompute from those vectors.
2. **Re-run the full protocol from the raw images.** Split construction, feature extraction, the three-way training protocol, the ablations, the cross-dataset transfer experiments and the BreaKHis magnification-shift experiments are each a single command.

The empirical claim the deposit supports is deliberately narrow: the Chebyshev and B-spline heads are compared against MLPs matched to their own parameter counts, on four public corpora and eight feature sources, and the audit reports the cells where the MLP is ahead, the cells that are not testable under a saturation rule, and the one cell that is inconclusive.

## Dataset information

### Corpora used

All four image corpora are public and are obtained from their original providers. **None is redistributed in this repository** (see licences below).

| Corpus | Classes | Patches used here | Role in the paper | Provider / licence |
|---|---|---|---|---|
| LC25000 | 5 (colon adeno / benign colon / lung adeno / benign lung / lung squamous) | 23,720 after de-duplication (18,976 train + 4,744 report) | main in-domain task | authors' release (arXiv), CC BY 4.0 (`borkowski2019lc25000`) |
| CRC-VAL-HE-7K | 9 (ADI BACK DEB LYM MUC MUS NORM STR TUM) | 7,180 (5,744 train + 1,436 report) | second in-domain task | Zenodo record 1214456, CC BY 4.0 (`kather2019colorectal`) |
| MHIST | 2 (SSA / HP) | 3,152 (2,175 train + 977 report) | hard binary task, low baseline accuracy | MICCAI release, provider terms (`mhist2021`) |
| BreaKHis | 2 (benign / malignant), four magnifications | 7,909 patches, official patient-level folds | cross-magnification transfer | provider terms (`breakhis2016`) |

LC25000 is the only corpus that needed cleaning before use: 1,280 byte-identical images were removed, and 420 images byte-identical across the official train/test halves are documented in `md5_lc25000.csv`. The de-duplicated inventory has 23,720 rows, one row per image, with relative path, MD5 hash, class label and partition.

### Split lists shipped here (`lists/`)

| File | Lines | Content |
|---|---|---|
| `train_clean.txt`, `val_clean.txt` | 18,976 / 4,744 | LC25000 de-duplicated 80/20 split, one `<relative path> <label>` per line |
| `train_crc.txt`, `val_crc.txt` | 5,744 / 1,436 | CRC-VAL-HE-7K, nine classes |
| `train_mhist.txt`, `val_mhist.txt` | 2,175 / 977 | MHIST, binary |
| `bk_all.txt` | 7,909 | BreaKHis inventory with magnification and patient identifier |
| `mkfold/dsfold1..5.txt` | one per fold | official BreaKHis patient-level folds (`<file>|<magnification>|<label>|<train/test>`) |

### Not included, and why

* **The images themselves.** They are distributed by their providers under licences that do not permit us to re-host them.
* **The frozen feature caches** (`*.npz`, ≈ 3.9 GB). They are reproducible with `code/extract_cnn_feats.py` and `code/extract_hf_feats.py` from the public checkpoints listed in *Citations*; the paper's Data-availability statement therefore does not deposit them. Statistics and figures do not need them.
* **The 64×64 thumbnail cache** (`lc25000_group_cache.npz`, 377 MB) that `build_group_split_v5.py` reads while generating candidate near-duplicate pairs. Rebuilding it needs the raw images; the deposited pair table (`data/lc25000_dup_pairs_v5.npz`, 15.6 MB) makes that step unnecessary for reproducing the grouped split.

### Expected layout of the data root

All scripts resolve the dataset root from the environment variable `KAN_BASE` (default `../data` relative to the repository root), with two exceptions that read the images from the repository root itself: `build_clean_split.py` and `data_audit.py`. `KAN_BASE` must contain:

```
$KAN_BASE/
├── jpg/                    LC25000 (colon_aca*, colonn*, lungaca*, lungn*, lungscc*)
├── CRC-VAL-HE-7K/          9 class folders ADI BACK DEB LYM MUC MUS NORM STR TUM
├── MHIST/MHIST/images/     MHIST_*.png
├── BreaKHis_v1/            histology_slides/breast/{benign,malignant}/...
└── mkfold/                 dsfold1..5.txt (copy of lists/mkfold/)
```

Split lists are read by file name relative to `KAN_BASE`, so copy them next to the data once:

```bash
export KAN_BASE=/path/to/data
cp lists/*.txt "$KAN_BASE"/ && cp -r lists/mkfold "$KAN_BASE"/
```

Result files are read from, and written to, the directory the script lives in (`code/`). Set `KAN_DATA` to keep the deposit pristine:

```bash
export KAN_DATA=/path/to/scratch
```

## Code information

### Repository layout

```
.
├── README.md                      this file
├── LICENSE                        MIT (code); result files and lists are CC BY 4.0
├── CITATION.cff                   machine-readable citation metadata for this release
├── requirements.txt               Python dependencies
├── CHECKSUMS.sha256               sha256 of every file in the release except this one
├── md5_lc25000.csv                23,720-row LC25000 inventory (path, MD5, label, partition)
├── data/
│   └── lc25000_dup_pairs_v5.npz   candidate near-duplicate pairs and their best NCC over the dihedral group
├── lists/                         split lists (see above)
├── code/                          all scripts, plus the result files they write
│   └── figures/                   figure scripts and their exports
├── figures/                       Fig. 1–3 and Fig. S1–S2 as PDF, PNG preview, and the CSV behind each panel
└── docs/RESULTS.md                manuscript item -> script -> result file
```

`code/` holds both the scripts and the JSON files they produce. Most runners write their output next to themselves, so running a script in place regenerates the shipped file and keeps every deposited number traceable to one command line; exceptions are noted where those scripts are described.

### What each script does

| Role | Scripts |
|---|---|
| Split construction and data audit | `build_clean_split.py` (MD5 de-duplication and stratified 80/20 for LC25000 and CRC-VAL-HE-7K), `data_audit.py` (duplicate, leakage and size audit, read-only), `make_md5_inventory.py` (writes `md5_lc25000.csv`), `build_group_split_v5.py` (near-duplicate candidate pairs and their best NCC), `build_group_split_final.py` (component-aware grouped split from the deposited pair table), `make_bk_lists.py` (BreaKHis inventory and patient folds), `make_mhist_lists.py` (MHIST lists), `selection_split_check.py` (selection-slice leak check) |
| Feature extraction | `extract_cnn_feats.py` (ImageNet ResNet50 / EfficientNet-B0 at 224 px, ImageNet normalisation, global average pooling), `extract_hf_feats.py` (gated pathology foundation models: Phikon, Phikon-v2, DINOv2-L, UNI, UNI2-h, Virchow2) |
| Head definitions and single-task runners | `clean_lc25000_heads.py`, `crc_9class_heads.py`, `baselines.py` (head zoo and width search), `rerun_protocol.py` (three-way protocol on image features), `rerun_protocol_fm.py` (same protocol on a cached feature source, with `--scale`, `--grid-range`, `--squash`, `--no-auto-wide-bs`) |
| B-spline head experiments | `bspline_kan_experiment.py`, `bspline_kan_b0.py`, `bspline_kan_extra.py`, `bspline_kan_nobasew.py`, `mlp_at_nobase_budget.py` |
| Ablations, controls, robustness | `threeway_extras.py` (`--job ablation / l1 / nobase / b256 / sweep / error`), `rev_bs_support_summary.py`, `rev_mhist_b0_scale_summary.py`, `rev_secondsplit.py`, `domain_stats.py`, `rev_squash_stats.py`, `learning_curve.py`, `linear_probe_eval.py` |
| Cross-dataset and magnification shift | `crc_cross_v2.py`, `diag_threshold.py`, `rev_thresh_source.py`, `bk_audit.py` (`--mag-tr`, `--mag-te`, `--strict`) |
| Cost measurement | `efficiency_measure.py` (analytic FLOPs and parameter counts), `timing_repeat.py`, `rev_bench.py` |
| Statistics | `rev_stats.py` (paired tests, CIs, TOST, MDD, Holm correction, 24-cell adjudication), `rev_resummarize.py` (rebuilds the `*_vs_matched` fields of any result file from `res[]`) |
| Orchestration and reporting | `run_reruns.py` (`--list`, `--only N`, resumable), `summarize_reruns.py` (markdown digest of every result file) |
| Figures | `code/figures/make_fig1.py`, `make_fig2.py`, `make_fig3_decision_point.py`, `make_fig4_capacity.py`, `make_fig5.py`, shared helpers `nf_data.py` and `nf_style.py` |

### What a result file contains

The per-seed files written by the protocol runners share one shape: a `meta` block, a `res` block and a `summary` block.

```
{
  "meta":    {task or feats, seeds, batch, select, n_train, n_select, n_report, params, H_wide, H_wide_bs},
  "res":     {"<head>": {"acc": [...], "f1": [...]}},         // one value per seed, accuracy in percent
  "summary": {"<head>": {"mean": ..., "sd": ..., "diff_vs_wide": ..., "t": ..., "p": ...,
                          "F_vs_wide": ..., "p_F": ...}}     // computed from res
}
```

Fifty of the 106 `*.json` files in `code/` have exactly these three blocks. `res[head].acc` holds one accuracy per seed, in the order of `meta.seeds`, so any statistic over seeds can be recomputed from it. `summary[head]` compares the head with `wide`, the MLP matched to the Chebyshev budget, through the mean difference, the paired *t*-test and a variance-ratio test. `rev_resummarize.py` adds `matched_reference`, `diff_vs_matched`, `t_vs_matched` and `p_vs_matched` to each summary block, so that the B-spline head is compared with `wide_bs`, the MLP matched to its own budget; `res` is copied through untouched, so no table changes. The remaining files in `code/` are per-table summaries with their own keys: `rev_stats_summary.json` and `rev_bs_support_summary.json` carry `cells`, `rev_mhist_b0_scale_summary.json` carries `scales`, `rev_bench.json` carries latency `rows`, and the BreaKHis files carry `per_fold`. `docs/RESULTS.md` names the fields that matter for each table.

The 20 seeds are fixed in `DEFAULT_SEEDS`: 42, 123, 2024, 7, 99, then 100 to 1500 in steps of 100. Every head in a table is trained on the same list in the same order, which is what makes the paired tests valid. The shorter runs — the support-set sweeps, the learning curve, the error analysis, Table S13 and the four-partition check — take a prefix of the same list, between 3 and 10 seeds.

The parameter-matched widths are fixed per task, so that a KAN head is never compared against a smaller or a larger MLP. On the five-class LC25000 task the Chebyshev head (1,635,941 parameters) is matched to a 528-wide MLP (1,643,141); on the nine-class task the same pair is 1,636,713 against 1,645,257, the difference coming from the wider output layer. The B-spline head carries 2,453,344 parameters and is matched to a 708-wide MLP; on the nine-class task that pair is 2,454,496 against 2,461,017. On EfficientNet-B0 LC25000 the Chebyshev head (1,046,117) is matched to a 468-wide MLP (1,040,837) and the B-spline head (1,568,608) to a 620-wide MLP (1,567,365), and the spline-only control without the linear base weight (2,180,800) is matched to a 652-wide MLP (2,190,725).

### Manuscript item → script → result file

| Manuscript item | Command | Result file (in `code/`) |
|---|---|---|
| Table 1 — LC25000, four heads, ResNet50 / EfficientNet-B0 | `rerun_protocol.py --task lc5 --backbone resnet50` and `--backbone efficientnet_b0` | `lc25000_threeway_resnet50_n20.json`, `lc25000_threeway_efficientnet_b0_n20.json` |
| Table 2 — nine-class CRC, Chebyshev and B-spline | `rerun_protocol.py --task crc9 --heads probe,narrow,cheb,wide`; separate B-spline run | `crc9_threeway_n20.json`, `crc9_threeway_bspline_n20.json` |
| Table 3 — CRC, eight feature sources | `rerun_protocol_fm.py --feats crc9_feats_<src>.npz --train-file train_crc.txt --val-file val_crc.txt` | `crc9_fm_<src>_20seed.json` |
| Table 4 — MHIST, eight feature sources | `rerun_protocol_fm.py --feats mhist_feats_<src>.npz --train-file train_mhist.txt --val-file val_mhist.txt` | `mhist_fm_<src>_20seed.json` |
| Table 5 — cross-dataset transfer | `rev_thresh_source.py`; `diag_threshold.py --src <src>`; `crc_cross_v2.py --src <src>` | `rev_thresh_source.json`, `diag4_<src>.json`, `crossv2_<src>.json` |
| Table 6 — B-spline vs matched MLP | `bspline_kan_experiment.py`; `bspline_kan_b0.py`; `threeway_extras.py --job nobase`; `mlp_at_nobase_budget.py`; `threeway_extras.py --job b256` | `bspline_kanresnet50_b512_result.json`, `bspline_kan_b0_result.json`, `threeway_nobase_result.json`, `mlp_at_nobase_budget_result.json`, `threeway_b256_result.json` |
| Table 7 — parameters, FLOPs, latency | `efficiency_measure.py`; `timing_repeat.py`; `rev_bench.py` | `timing_repeat_result.json`, `rev_bench.json` |
| Table S1 — BreaKHis 200×, five folds | `bk_audit.py --src <src> --mag-tr 200` | `bk200_<src>.json` (all eight sources) |
| Table S2 — strict variant (patient 13412 removed) | `bk_audit.py --src <src> --strict` | `bk200s_<src>.json` (resnet50, phikon, dinov2l) |
| Table S3 — 200× → 100× / 400× transfer | `bk_audit.py --src <src> --mag-te 100` / `--mag-te 400` | `bkx200_{100,400}_<src>.json` (resnet50, phikon, dinov2l) |
| Table S4 — input-domain statistics | `domain_stats.py`, `rev_squash_stats.py` (read the feature caches) | `mhist_domstats.json`, `rev_squash_stats.json` |
| Table S5 — Chebyshev ablations | `threeway_extras.py --job ablation` / `--job l1` | `threeway_ablation_result.json`, `threeway_l1_result.json` |
| Table S6 — four independent partitions | `rev_secondsplit.py --dataset lc` / `--dataset crc` | `rev_secondsplit_lc_r50_cheb.json`, `rev_secondsplit_crc_dino_bs.json` |
| Table S7 — six further sources, LC25000 | `rerun_protocol_fm.py --feats lc25000_feats_<src>.npz` | `featsrc_<src>_20seed.json` |
| Table S8 — literature comparison | — | no file: values are quoted from the cited papers |
| Table S9 — 24 Chebyshev cells, adjudication | `rev_stats.py` | `rev_stats_summary.json`, `rev_cells.csv` |
| Table S10 — same cells at four margins | `rev_stats.py` | `rev_stats_summary.json`, `rev_cells.csv` |
| Table S11 — latency across widths and batches | `rev_bench.py` | `rev_bench.json` |
| Table S12 — rescaling, second compressed source | `rerun_protocol_fm.py --scale {1,2,4}` on `mhist_feats_b0.npz`; `rev_mhist_b0_scale_summary.py` | `rev_mhist_b0_s{1,2,4}_n20.json`, `rev_mhist_b0_scale_summary.json` |
| Table S13 — B-spline input-mapping controls | `rerun_protocol_fm.py --squash`; `rerun_protocol_fm.py --grid-range <lo> <hi> --no-auto-wide-bs`; `rev_bs_support_summary.py` | `rev_bs_squash_<cell>.json`, `rev_bs_grid_<cell>.json`, `rev_bs_support_summary.json` |
| Fig. 1 — gain ladder | `code/figures/make_fig1.py` | reads the Table 1, 3, 4, S1–S3, S7 files |
| Fig. 2 — decision point | `code/figures/make_fig3_decision_point.py` | `rev_thresh_source.json`, `diag4_<src>.json` |
| Fig. 3 — capacity curve | `code/figures/make_fig4_capacity.py` | `threeway_sweep_result.json`, `threeway_ablation_result.json` |
| Fig. S1 — margin vs seed spread | `code/figures/make_fig2.py` | same set as Fig. 1 |
| Fig. S2 — error structure | `code/figures/make_fig5.py` | `threeway_error_result.json` |
| §5.2 support-set sweeps | `rerun_protocol_fm.py --scale` / `--grid-range` | `sweep_crc9_<src>_*.json`, `rev_mhist_phikon2_scale{1,2,4}.json` |
| §5.5 grouped split | `build_group_split_v5.py`, `build_group_split_final.py`, `rerun_protocol.py --mode group3 --groupset group2` | `data/lc25000_dup_pairs_v5.npz`, `lc25000_group2_*_n20.json`, `lc25000_group2_stats.json` |
| §4.1 probe ceilings | `linear_probe_eval.py` | `linearprobe_*.json` |
| §4.2 selection-slice leak check | `selection_split_check.py` | `selection_split_result.json` |
| §5.6 sample-size curve | `learning_curve.py` | `lc25000_learning_curve_resnet50.json` |

`<src>` ranges over `resnet50`, `b0` (= EfficientNet-B0), `phikon`, `phikon2`, `dinov2l`, `uni`, `uni2h`, `virchow2`. The CRC and MHIST files spell EfficientNet-B0 as `b0`, the LC files spell it `efficientnet_b0`, and the CRC ResNet50 cache is `crc9_resnet50_feats.npz`.

Table and figure numbers in this README are those of the manuscript: Tables 1–7 in the main text and Tables S1–S13 in the supplement. `docs/RESULTS.md` gives the same mapping, one row per deposited file.

## Usage instructions

### Fast path: rebuild every statistic and figure from the shipped results (CPU only, minutes)

```bash
cd code

python rev_stats.py                    # Table S9/S10: 24 cells, CIs, TOST, MDD, Holm + rev_cells.csv
python rev_mhist_b0_scale_summary.py   # Table S12
python rev_bs_support_summary.py       # Table S13
python summarize_reruns.py             # optional: markdown digest of every result file

cd ..
python code/build_group_split_final.py # grouped split of Section 5.5, from data/lc25000_dup_pairs_v5.npz

cd code/figures
python make_fig1.py                    # Fig. 1  -> fig1_gain_ladder.pdf/.png/.csv
python make_fig2.py                    # Fig. S1
python make_fig3_decision_point.py     # Fig. 2
python make_fig4_capacity.py           # Fig. 3
python make_fig5.py                    # Fig. S2
```

`build_group_split_final.py` writes four files into `$KAN_BASE`, which defaults to `data/`: `lc25000_group2_stats.json`, `train_group2.txt`, `val_group2.txt` and `lc25000_group2_labels.npy`. The deposited copy of the statistics file is `code/lc25000_group2_stats.json`; run the script with `KAN_BASE=code` to write it beside the deposit (the other three files are then written there too and can be deleted).

The figure scripts are named after the order in which the panels were made, so `make_fig3_decision_point.py` draws Fig. 2 and `make_fig4_capacity.py` draws Fig. 3; the table above gives the manuscript item of each script. Each runner writes a CSV, a PDF, an SVG and a 600 dpi TIFF next to itself in `code/figures/`; the PDFs and CSVs under `figures/` are identical to those, and the PNG previews in `figures/` were rendered from those PDFs.

Table S4 (`mhist_domstats.json`, `rev_squash_stats.json`) is computed by `domain_stats.py` and `rev_squash_stats.py` **from the feature caches**, which are not deposited; the two JSON files in `code/` are their output and can be read directly by anyone who only wants to check the numbers.

### Re-running the protocol from raw images

```bash
cd code

# 1. de-duplicate LC25000 by MD5, stratified 80/20; same for CRC-VAL-HE-7K
#    these two scripts read jpg/ and CRC-VAL-HE-7K/ from the repository root and write the
#    four lists there; move them into lists/ afterwards (or mount the data root at the root)
python build_clean_split.py          # -> train_clean.txt, val_clean.txt, train_crc.txt, val_crc.txt
python data_audit.py                 # duplicate / leakage / size audit (read-only)
python make_md5_inventory.py         # -> md5_lc25000.csv (23,720 rows, one hash per image)

# 2. component-aware grouped split (Section 5.5)
python build_group_split_final.py    # -> $KAN_BASE: train_group2.txt, val_group2.txt, lc25000_group2_stats.json

# 3. BreaKHis patient folds and magnification slices; MHIST lists
python make_bk_lists.py              # -> bk_all.txt, bk_f{1..5}_{tr,te}{40,100,200,400}[_strict].txt
python make_mhist_lists.py

# 4. frozen features (ImageNet CNN at 224 px, ImageNet normalisation, GAP)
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

# 7b. the two input-mapping controls of Table S13, 10 seeds each
python rerun_protocol_fm.py --feats lc25000_feats_resnet50.npz --squash \
       --heads bspline,wide_bs --seeds 10 --no-gpu-check --out rev_bs_squash_lc_r50.json
python rerun_protocol_fm.py --feats lc25000_feats_resnet50.npz \
       --grid-range 0.0 3.119 --no-auto-wide-bs \
       --heads bspline --seeds 10 --no-gpu-check --out rev_bs_grid_lc_r50.json
python rev_bs_support_summary.py     # -> rev_bs_support_summary.json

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

`run_reruns.py --list` prints the ordered plan of the re-runs with an estimated runtime per step, and `--only N` runs a single step. Every step resumes from the seeds already present in its output JSON, so an interrupted run is never lost.

## Requirements

* Python 3.10 (the runs in the manuscript used 3.10.21).
* A CUDA GPU is needed only for feature extraction and full re-runs; the statistics and figures are CPU-only.

| Package | Version used |
|---|---|
| torch | 2.13.0 (CUDA 12.6 build) |
| torchvision | 0.28.0 |
| numpy / scipy | 2.2.6 / 1.15.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.9 |
| transformers / huggingface_hub / timm | 5.16.1 / 1.33.0 / 1.0.31 |

```bash
conda create -n kan-audit python=3.10 && conda activate kan-audit
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The pathology foundation models are gated on Hugging Face. Put a read token in `~/.cache/huggingface/token`, or point `HF_TOKEN_FILE` at it, before running `extract_hf_feats.py`:

```bash
export HF_TOKEN_FILE=/path/to/token
```

Environment variables read by the code: `KAN_BASE` (dataset root), `KAN_DATA` (result directory), `KAN_LISTS` (split-list directory), `KAN_PAIRS` (near-duplicate table), and `HF_TOKEN_FILE` (Hugging Face token). No absolute path is hard-coded in any script; `build_clean_split.py` and `data_audit.py` take the repository root as their data root, as noted under *Dataset information*.

## Methodology

**Split.** The 80/20 split is stratified and content-hash clean: MD5-identical files are removed before splitting (1,280 redundant LC25000 images). The training half is cut again into 17,078 train / 1,898 selection patches, and the epoch is chosen on the selection slice; the 4,744-patch report partition is evaluated once. A component-aware variant first collects near-duplicate candidates by k-nearest-neighbour search in ResNet50 feature space, verifies each candidate with 64×64 normalized cross-correlation over the dihedral group and nine ±50° rotations (one member transformed, self-pairs excluded) at a threshold of 0.97, and then groups images at 0.995 into connected components before splitting, so that no group spans train and report.

**Matching rule.** Every head in a table sees the same seeds, the same optimiser settings and the same epoch budget. The comparison is always against the MLP whose fixed width gives it effectively the same parameter count as the KAN head, within 0.5 % (the exact counts per task are listed under *Code information*). The competitor is therefore the MLP, not a smaller or a larger network.

**Statistics.** "KAN wins" is claimed only when a paired *t*-test over the shared seeds supports it. The adjudication of Table S9 uses three explicit verdicts: *not testable* when the matched MLP is already at 99.5 % or its seed deviation is exactly zero, *equivalent* when the 90 % interval of the difference lies inside ±0.3 pp, and *inconclusive* otherwise, so saturated cells are never silently counted as wins. Multiplicity is handled with a Holm correction over the reported family.

**Seeds.** The 20 seeds are 42, 123, 2024, 7, 99, then 100 to 1500 in steps of 100, identical across heads within every table (`DEFAULT_SEEDS`).

**Feature sources.** Eight frozen encoders: ImageNet ResNet50 and EfficientNet-B0 (224 px, ImageNet normalisation, global average pooling), and six pathology foundation models used through their released checkpoints (Phikon, Phikon-v2, DINOv2-L, UNI, UNI2-h, Virchow2).

### Reproducibility checks

The following checks were run against the files in this release, and each can be repeated with the commands of the fast path. They need Python and the packages in *Requirements*, no GPU and no images.

| Check | How to repeat it | Expected result |
|---|---|---|
| Statistics, Table S9/S10 | `cd code && python rev_stats.py` | `rev_stats_summary.json` and `rev_cells.csv` regenerated with identical content |
| Statistics, Table S12 | `python rev_mhist_b0_scale_summary.py` | `rev_mhist_b0_scale_summary.json` regenerated with identical content |
| Statistics, Table S13 | `python rev_bs_support_summary.py` | `rev_bs_support_summary.json` regenerated with identical content, 8 control files plus the main runs |
| Grouped split, Section 5.5 | `KAN_BASE=code python code/build_group_split_final.py` | 22,059 components, 1,537 multi-image groups, 3,198 images in groups, 18,972 / 4,748 train / report, zero groups spanning the split |
| Figures | run the five scripts in `code/figures/` | every `fig*.csv` identical to the copy under `figures/`; the PDFs are redrawn from the same data, so only the embedded creation timestamp differs |
| Inventory | `python -c "import csv;r=list(csv.reader(open('md5_lc25000.csv')))[1:];print(len(r), len({x[1] for x in r}))"` | 23720 23720, one row and one hash per image |
| Self-containedness | `grep -rn "/home/\|/Users/" code/` | no absolute path in any script |

The deposit was produced on Windows, so the files under `code/` carry the line endings of the platform that wrote them. On Windows each check above reproduces its file byte for byte; on Linux and macOS the content is identical and only the line endings of some files differ, so compare with `git diff` rather than with a byte hash when checking a re-run. The scripts that force `\n` line endings (`rev_resummarize.py`, `rev_bs_support_summary.py`, `rev_mhist_b0_scale_summary.py`) reproduce their files byte for byte on any platform.

### Notes and limitations

* The feature caches are not deposited, so a full re-run needs the gated checkpoints and a GPU; recomputing the statistics and figures needs neither.
* `code/figures/nf_style.py` optionally imports a panel-alignment checker that lives outside this repository. If it is not importable the check is skipped and the export proceeds unchanged; the PDFs under `figures/` are the ones used in the manuscript.
* Batches, epochs and seed lists are the values in each script's `meta` block and `DEFAULT_SEEDS`; the Table 7 latency numbers come from `timing_repeat_result.json` (5 rounds, 20 warm-up + 200 timed iterations, batch 1).
* Early exploratory scripts that produced superseded numbers (a first cross-dataset protocol, a first nine-class single-run table, a plain width sweep) are not included; the deposit holds the run set that produced every reported number.

## Citations

If you use this code, these splits or these result files, please cite the manuscript:

```bibtex
@article{kanheads2026,
  title   = {Do Kolmogorov–Arnold Network Classification Heads Outperform Parameter-Matched Multilayer Perceptrons in Histopathology? A Controlled Audit},
  author  = {He, Shuyou and Zhang, Dongqing and Jia, Ning and Wen, Shuang},
  journal = {PeerJ Computer Science},
  year    = {2026}
}
```

The datasets used here must be cited to their providers:

* Borkowski AA, Bui MM, Thomas LB, Wilson CP, DeLand LA, Mastorides SM. *LC25000 Lung and Colon Histopathological Image Dataset.* arXiv:1912.12142, 2019. https://doi.org/10.48550/arXiv.1912.12142
* Kather JN, Krisam J, Charoentong P, et al. *Predicting survival from colorectal cancer histology slides using deep learning: a retrospective multicenter study.* PLOS Medicine 16(1):e1002730, 2019. https://doi.org/10.1371/journal.pmed.1002730 (CRC-VAL-HE-7K: Zenodo record 1214456, https://doi.org/10.5281/zenodo.1214456)
* Wei JW, Tafe LJ, Linnik YA, Vaickus LJ, Tomita N, Hassanpour S. *A Petri Dish for Histopathology Image Analysis* (MHIST). MICCAI 2021. https://doi.org/10.1007/978-3-030-87237-3_2
* Spanhol FA, Oliveira LS, Petitjean C, Heutte L. *A dataset for breast cancer histopathological image classification* (BreaKHis). IEEE Transactions on Biomedical Engineering 63(7):1455–1462, 2016. https://doi.org/10.1109/TBME.2015.2496264

The pretrained feature extractors are cited in the manuscript; the checkpoints used are:

* Phikon — Filiot A, et al. *Scaling self-supervised learning for histopathology with masked image modeling.* medRxiv, 2023. https://doi.org/10.1101/2023.07.21.23292757
* DINOv2-L — Oquab M, et al. *DINOv2: learning robust visual features without supervision.* TMLR, 2024. https://doi.org/10.48550/arXiv.2304.07193
* UNI — Chen RJ, et al. *Towards a general-purpose foundation model for computational pathology.* Nature Medicine 30(4):850–862, 2024. https://doi.org/10.1038/s41591-024-02857-3
* Virchow2 — Vorontsov E, et al. *A foundation model for clinical-grade computational pathology and rare cancers detection.* Nature Medicine 30(10):2924–2935, 2024. https://doi.org/10.1038/s41591-024-03141-0

## License and contribution guidelines

**Licence.** All code, including the figure scripts under `code/figures/`, is released under the MIT Licence, see `LICENSE`. The split lists (`lists/`), the result JSON files in `code/`, the near-duplicate table in `data/`, `md5_lc25000.csv` and the exported figures under `figures/` are released under Creative Commons Attribution 4.0 (CC BY 4.0). The four image corpora keep the licences of their providers and are **not** included in this repository; do not redistribute images obtained from those providers under this repository's licence.

**Contribution guidelines.**

* **Reporting a problem.** If a number in the manuscript cannot be reproduced from this deposit, or a script fails on the shipped inputs, open an issue on GitHub (`https://github.com/heshuyou/kan-vs-mlp-histopathology/issues`) stating the manuscript item, the command run and the observed versus expected output. Reproducibility problems are treated as bugs, corrected in a new release, and recorded in *Version history*.
* **Pull requests.** Fixes to the analysis scripts, to documentation, or additional reproducibility checks are welcome. Please keep a pull request to a single concern, do not reformat unrelated code, and state in the description which manuscript item the change affects. A change that alters a reported number is accepted only together with the corresponding manuscript correction.
* **Scope.** The repository is an archive of the results in the paper. New experiments, new heads or new datasets are out of scope for pull requests; they can be discussed in an issue first.
* **Contact.** For questions about the manuscript or about reuse of the result files, contact the corresponding author (S. He) through the GitHub issue tracker or the address given in the published article.

## Version history

| Version | Date | Change |
|---|---|---|
| v1.1.3 | 18 Dec 2026 | README reorganised around the sections a reader needs — description, datasets, code, usage, requirements, methodology, citations, licence, version history — with a check table that gives the command and the expected result for every reproducibility claim; `rev_mhist_b0_scale_summary.py` writes its JSON with `\n` line endings, so a re-run reproduces the deposited file on any platform; the `build_group_split_final.py` output location and the figure exports are documented; no numerical result changed |
| v1.1.2 | 9 Dec 2026 | two B-spline input-mapping controls of Section 4.11 deposited with the script that runs them (`--squash`, `--grid-range` with `--no-auto-wide-bs`); the near-duplicate pair table that the grouped split of Section 5.5 reads is now part of the deposit; `rev_resummarize.py` adds an explicit matched reference to every per-head summary block of the file it is run on; width-search parameter count corrected to `2H² + (d_in + n_cls + 3)H + n_cls` |
| v1.1.1 | 2026 | every source comment, docstring, console message and stored result note translated to English; no numerical result changed |
| v1.1.0 | 28 Nov 2026 | first release of the revised manuscript: 16 tables, 5 figures, grouped split, BreaKHis experiments |
