# RESULTS — what each deposited file contains

Manuscript: *Do KAN Heads Outperform MLP Heads in Histopathology? A
Parameter-Aligned Audit* (submitted to *Computers in Biology and Medicine*).

All files live in `code/`. Each one is written by the script named beside it; the
blocks below list the field that matters for the tables, so a reader can check a
number without re-running anything. `*_partial.json` files are scratch and are not
deposited; only `*_result.json` and the named result files are citable.

Common fields of every per-seed file: `meta` (`feats`/`backbone`, `dim`, `scale`,
`grid_range`, `epochs`, `batch`, `n_train`, `n_select`, `n_report`, `params`, `H_wide`,
`H_wide_bs`, `seeds`) and `res.<head>.{acc, loss?}` with one entry per seed, in the
seed order of `meta.seeds` (42, 123, 2024, 7, 99, 100 … 1500).

Split sizes and matched widths, as recorded in those `meta` blocks:

| Task | n_train | n_select | n_report | matched MLP width (Cheb / B-spline) |
|---|---|---|---|---|
| LC25000, ResNet50 2048-d | 17,078 | 1,898 | 4,744 | H=528 / H=708 |
| LC25000, EfficientNet-B0 1280-d | 17,078 | 1,898 | 4,744 | H=468 / H=620 |
| CRC-VAL-HE-7K, 9 classes | 5,169 | 575 | 1,436 | H=408 / H=532 (Phikon, 768-d) |
| MHIST, binary | 1,958 | 217 | 977 | H=444 / H=580 (Phikon-v2, 1024-d) |

## Tables

| Paper item | File | Produced by | Notes |
|---|---|---|---|
| Table 1 (ResNet50) | `lc25000_threeway_resnet50_n20.json` | `rerun_protocol.py --task lc5 --backbone resnet50` | heads `probe, narrow, cheb, wide, bspline, wide_bs`; params 10,245 / 272,773 / 1,635,941 / 1,643,141 / 2,453,344 / 2,458,181 |
| Table 1 (B0) | `lc25000_threeway_efficientnet_b0_n20.json` | same, `--backbone efficientnet_b0` | |
| Table 2 | `featsrc_<src>_20seed.json`, `<src>` = phikon, phikon2, dinov2l, uni, uni2h, virchow2 | `rerun_protocol_fm.py --feats lc25000_feats_<src>.npz` | 20 seeds each; same three-way split |
| Table 3 | `rev_stats_summary.json`, `rev_cells.csv` | `rev_stats.py` | 24 Chebyshev cells: Δ, 95 % CI, paired t, Holm-adjusted p, MDD, verdict (`testable` / `not testable` / `equivalent` / `inconclusive`), plus the B-spline block and `bs_holm_total` |
| Table 4 (Chebyshev) | `crc9_threeway_n20.json` | `rerun_protocol.py --task crc9 --heads probe,narrow,cheb,wide` | 9 classes, Chebyshev only |
| Table 4 (B-spline) | `crc9_threeway_bspline_n20.json` | same runner, B-spline heads, separate run | |
| Table 5 | `crc9_fm_<src>_20seed.json` | `rerun_protocol_fm.py --feats crc9_feats_<src>.npz --train-file train_crc.txt --val-file val_crc.txt` | 8 sources, 5 heads |
| Table 6 | `rev_secondsplit_lc_r50_cheb.json`, `rev_secondsplit_crc_dino_bs.json` | `rev_secondsplit.py --dataset lc` / `--dataset crc` | 3 further partitions (split seeds 101, 1101, 2101), 6 seeds each, study row repeated for comparison |
| Table 7 | `mhist_fm_<src>_20seed.json` | `rerun_protocol_fm.py --feats mhist_feats_<src>.npz --train-file train_mhist.txt --val-file val_mhist.txt` | official MHIST partition; 8 sources |
| Table 8 | `mhist_domstats.json` (`domain_stats.py`), `rev_squash_stats.json` (`rev_squash_stats.py`) | — | input-domain std / coverage / med\|x\| / effective rank, and after the logistic squash: `medIQR(u)` and `frac>|3|` |
| Table 9 | `crossv2_<src>.json` (`crc_cross_v2.py --src <src>`), `diag4_<src>.json` (`diag_threshold.py --src <src>`), `rev_thresh_source.json` (`rev_thresh_source.py`) | — | bacc under argmax / src-fit / oracle / AUROC, plus `logit_abs_mean` per head; `TARGET_CLASSES = {"TUM": 8, "NORM": 6}` are label codes, not class counts |
| Table 10 | `bspline_kanresnet50_b512_result.json` (`bspline_kan_experiment.py`), `bspline_kan_b0_result.json` (`bspline_kan_b0.py`), `threeway_nobase_result.json` (`threeway_extras.py --job nobase`), `mlp_at_nobase_budget_result.json` (`mlp_at_nobase_budget.py`), `threeway_b256_result.json` (`threeway_extras.py --job b256`) | — | the spline-only control has its linear base weight removed (2,180,800 params) and is compared with an MLP at the same budget |
| Table 11 | `threeway_ablation_result.json` (`--job ablation`), `threeway_l1_result.json` (`--job l1`) | — | degree 3/5/8 at fixed depth, depth 2/3 at degree 5, λ ∈ {0, 1e-4, 1e-3, 1e-2} |
| Table 12 | `timing_repeat_result.json` (`timing_repeat.py`), `rev_bench.json` (`rev_bench.py`); parameters and analytic FLOPs from `efficiency_measure.py` | — | latency mean ± sd over 5 rounds (20 warm-up + 200 timed, batch 1); throughput at batch 32, peak allocated memory |
| Table 13 | — | — | literature values, quoted from the cited abstracts |
| Table 14 | `bk200_<src>.json` | `bk_audit.py --src <src> --mag-tr 200` | 5 official folds × 4 seeds, AUROC averaged over the 20 runs |
| Table 15 | `bk200s_<src>.json` | `bk_audit.py --src <src> --strict` | patient 13412 removed from folds 1, 3, 5 |
| Table 16 | `bkx200_{100,400}_<src>.json` | `bk_audit.py --src <src> --mag-te 100` / `--mag-te 400` | trained at 200×, tested on the same patients at another magnification |

## Figures

| Figure | File | Reads |
|---|---|---|
| Fig. 1 gain ladder | `figures/fig1_gain_ladder.pdf` (+ `.csv`) | Tables 1, 2, 5, 7, 14–16 result files |
| Fig. 2 margin vs spread | `figures/fig2_mean_stability.pdf` (+ `.csv`) | same set |
| Fig. 3 decision point | `figures/fig3_decision_point.pdf` (+ `.csv`) | `rev_thresh_source.json`, `diag4_<src>.json` |
| Fig. 4 capacity | `figures/fig4_capacity.pdf` (+ `.csv`) | `threeway_sweep_result.json`, `threeway_ablation_result.json`, `lc25000_threeway_resnet50_n20.json` |
| Fig. 5 error structure | `figures/fig5_confusion.pdf` (+ `.csv`) | `threeway_error_result.json` (3 seeds) |

The CSV next to each figure is the exact number set the panel plots, one row per
marker, with the paired test already applied — that is the audit trail between a
table cell and a dot in the figure.

## Section-level runs

| Item | File | Script |
|---|---|---|
| §4.1 probe ceilings | `linearprobe_*.json` (4 files) | `linear_probe_eval.py` |
| §4.2 selection-slice leak check | `selection_split_result.json` | `selection_split_check.py` |
| §5.2 support-set sweeps | `sweep_crc9_dinov2l_scale{0p5,1p0,2p0}.json`, `sweep_crc9_dinov2l_grid-{1p5_1p5,3p0_3p0}.json`, `sweep_crc9_phikon_scale{0p5,1p0,2p0}.json`, `rev_mhist_phikon2_scale{1,2,4}.json` | `rerun_protocol_fm.py --scale` / `--grid-range` |
| Table S12 / §4.5 rescaling, second compressed source | `rev_mhist_b0_s{1,2,4}_n20.json`, `rev_mhist_b0_scale_summary.json` | `rerun_protocol_fm.py --scale {1,2,4}` on `mhist_feats_b0.npz`, then `rev_mhist_b0_scale_summary.py` |
| §5.5 grouped split | `lc25000_group2_resnet50_n20.json`, `lc25000_group2_efficientnet_b0_n20.json`, `lc25000_group2_stats.json` | `build_group_split_final.py`, then `rerun_protocol.py --mode group3 --groupset group2` |
| §5.5 earlier protocol (epoch chosen on the report slice) | `lc25000_threeway_resnet50_tail.json` | `rerun_protocol.py`, reference run |
| §5.6 sample-size curve | `lc25000_learning_curve_resnet50.json` | `learning_curve.py` |

## Caveats

* Table 8 is the one table that cannot be rebuilt from the deposited JSON alone: the
  two statistics are computed from the feature matrices, so `domain_stats.py` and
  `rev_squash_stats.py` need the (undeposited) caches. The JSON they produced is
  deposited, so the numbers can be read and cross-checked, but not re-derived without
  the caches.
* `H512` / `H708` in any file name denote the **MLP width matched to the KAN
  parameter budget**, never a batch size; the batch size is in `meta.batch` (512
  everywhere unless a robustness run says otherwise).
* Parameter counts sit in `meta.params` (four-head runs) or in the top-level
  `bspline_params` / `mlp_params` fields (B-spline runs).
* The support-set sweep file with `scale 1.0` used `H_wide_bs = 580` (10 seeds), so its
  B-spline margin (+1.010 pp) differs from the 708-wide 20-seed margin (+0.870 pp) in
  Table 4; §5.2 of the manuscript says so explicitly.
* `figures/nf_style.py` optionally imports a panel-alignment checker from outside this
  repository. Without it the alignment gate is skipped and the export is unchanged.
