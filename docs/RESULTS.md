# RESULTS — what each deposited file contains

Manuscript: *Do Kolmogorov–Arnold Network Classification Heads Outperform Parameter-Matched
Multilayer Perceptrons in Histopathology? A Controlled Audit* (submitted to *PeerJ Computer
Science*).

All files live in `code/`. Each one is written by the script named beside it; the
blocks below list the field that matters for the tables, so a reader can check a
number without re-running anything. `*_partial.json` files are scratch and are not
deposited; only `*_result.json` and the named result files are citable.

Common fields of every per-seed file: `meta` (`feats`/`backbone`, `dim`, `scale`, `squash`,
`grid_range`, `epochs`, `batch`, `n_train`, `n_select`, `n_report`, `params`, `H_wide`,
`H_wide_bs`, `seeds`) and `res.<head>.{acc, loss?}` with one entry per seed, in the
seed order of `meta.seeds` (42, 123, 2024, 7, 99, 100 … 1500). `squash` appears in the
files written from v1.1.2 on and records whether the logistic input map of Section 4.11
was applied.

Split sizes and matched widths, as recorded in those `meta` blocks:

| Task | n_train | n_select | n_report | matched MLP width (Cheb / B-spline) |
|---|---|---|---|---|
| LC25000, ResNet50 2048-d | 17,078 | 1,898 | 4,744 | H=528 / H=708 |
| LC25000, EfficientNet-B0 1280-d | 17,078 | 1,898 | 4,744 | H=468 / H=620 |
| CRC-VAL-HE-7K, 9 classes | 5,169 | 575 | 1,436 | H=408 / H=532 (Phikon, 768-d) |
| MHIST, binary | 1,958 | 217 | 977 | H=444 / H=580 (Phikon-v2, 1024-d) |

## Tables

| Manuscript item | File | Produced by | Notes |
|---|---|---|---|
| Table 1 | `lc25000_threeway_resnet50_n20.json`, `lc25000_threeway_efficientnet_b0_n20.json` | `rerun_protocol.py --task lc5 --backbone resnet50` / `--backbone efficientnet_b0` | heads `probe, narrow, cheb, wide, bspline, wide_bs`; params 10,245 / 272,773 / 1,635,941 / 1,643,141 / 2,453,344 / 2,458,181 |
| Table 2 (Chebyshev block) | `crc9_threeway_n20.json` | `rerun_protocol.py --task crc9 --heads probe,narrow,cheb,wide` | 9 classes, Chebyshev only |
| Table 2 (B-spline block) | `crc9_threeway_bspline_n20.json` | same runner, B-spline heads, separate run | |
| Table 3 | `crc9_fm_<src>_20seed.json` | `rerun_protocol_fm.py --feats crc9_feats_<src>.npz --train-file train_crc.txt --val-file val_crc.txt` | 8 sources, 5 heads |
| Table 4 | `mhist_fm_<src>_20seed.json` | `rerun_protocol_fm.py --feats mhist_feats_<src>.npz --train-file train_mhist.txt --val-file val_mhist.txt` | official MHIST partition; 8 sources |
| Table 5 | `rev_thresh_source.json` (`rev_thresh_source.py`), `diag4_<src>.json` (`diag_threshold.py --src <src>`), `crossv2_<src>.json` (`crc_cross_v2.py --src <src>`) | — | bacc under argmax / src-fit / oracle / AUROC, plus `logit_abs_mean` per head; `TARGET_CLASSES = {"TUM": 8, "NORM": 6}` are label codes, not class counts. The threshold-source fit that the table reports is `rev_thresh_source.json`; `crossv2_*.json` holds the earlier cross-domain runs, whose threshold numbers differ, so quote the table from `rev_thresh_source.json` |
| Table 6 | `bspline_kanresnet50_b512_result.json` (`bspline_kan_experiment.py`), `bspline_kan_b0_result.json` (`bspline_kan_b0.py`), `threeway_nobase_result.json` (`threeway_extras.py --job nobase`), `mlp_at_nobase_budget_result.json` (`mlp_at_nobase_budget.py`), `threeway_b256_result.json` (`threeway_extras.py --job b256`) | — | the spline-only control has its linear base weight removed (2,180,800 params) and is compared with an MLP at the same budget |
| Table 7 | `timing_repeat_result.json` (`timing_repeat.py`), `rev_bench.json` (`rev_bench.py`); parameters and analytic FLOPs from `efficiency_measure.py` | — | latency mean ± sd over 5 rounds (20 warm-up + 200 timed, batch 1); throughput at batch 32, peak allocated memory |
| Table S1 | `bk200_<src>.json` | `bk_audit.py --src <src> --mag-tr 200` | 5 official folds × 4 seeds, AUROC averaged over the 20 runs |
| Table S2 | `bk200s_<src>.json` | `bk_audit.py --src <src> --strict` | patient 13412 removed from folds 1, 3, 5 |
| Table S3 | `bkx200_{100,400}_<src>.json` | `bk_audit.py --src <src> --mag-te 100` / `--mag-te 400` | trained at 200×, tested on the same patients at another magnification |
| Table S4 | `mhist_domstats.json` (`domain_stats.py`), `rev_squash_stats.json` (`rev_squash_stats.py`) | — | input-domain std / coverage / med\|x\| / effective rank, and after the logistic squash: `medIQR(u)` and `frac>\|3\|` |
| Table S5 | `threeway_ablation_result.json` (`--job ablation`), `threeway_l1_result.json` (`--job l1`) | — | degree 3/5/8 at fixed depth, depth 2/3 at degree 5, λ ∈ {0, 1e-4, 1e-3, 1e-2} |
| Table S6 | `rev_secondsplit_lc_r50_cheb.json`, `rev_secondsplit_crc_dino_bs.json` | `rev_secondsplit.py --dataset lc` / `--dataset crc` | 3 further partitions (split seeds 101, 1101, 2101), 6 seeds each, study row repeated for comparison |
| Table S7 | `featsrc_<src>_20seed.json`, `<src>` = phikon, phikon2, dinov2l, uni, uni2h, virchow2 | `rerun_protocol_fm.py --feats lc25000_feats_<src>.npz` | 20 seeds each; same three-way split; six further sources |
| Table S8 | — | — | literature values, quoted from the cited abstracts |
| Table S9 | `rev_stats_summary.json`, `rev_cells.csv` | `rev_stats.py` | 24 Chebyshev cells: Δ, 90 % CI, paired t, Holm-adjusted p, MDD, verdict (`testable` / `not testable` / `equivalent` / `inconclusive`), plus the B-spline block and `bs_holm_total`. The interval is a two-sided 90 % interval because it is the interval that matches the two one-sided 5 % equivalence test (`ci90 = t.ppf(0.95, n-1) * se`); it is not a 95 % interval |
| Table S10 | `rev_stats_summary.json`, `rev_cells.csv` | `rev_stats.py` | the same twelve testable cells read at four equivalence margins (0.1 / 0.2 / 0.3 / 0.5 pp); only the `equivalent` boundary moves, Δ and the intervals are those of Table S9 |
| Table S11 | `rev_bench.json` | `rev_bench.py` | per-patch latency of the four heads at three input widths × three batch sizes |
| Table S12 | `rev_mhist_b0_s{1,2,4}_n20.json`, `rev_mhist_b0_scale_summary.json` | `rerun_protocol_fm.py --scale {1,2,4}` on `mhist_feats_b0.npz`, then `rev_mhist_b0_scale_summary.py` | rescaling on the second compressed source; seed sd 5.75 / 3.44 / 1.98 pp at s = 1 / 2 / 4 |
| Table S13 | `rev_bs_squash_<cell>.json`, `rev_bs_grid_<cell>.json`, `rev_bs_support_summary.json` | `rerun_protocol_fm.py --squash`, and `rerun_protocol_fm.py --grid-range <lo> <hi> --no-auto-wide-bs` (10 seeds each), then `rev_bs_support_summary.py` | `<cell>` ∈ {`lc_r50`, `crc9_dino`, `mhist_r50`, `mhist_ph`}. The grid rows only retrain the spline head, so the matched MLP is the main-run `wide_bs`, paired against `res.wide_bs.acc[:10]` by `rev_bs_support_summary.py` |

Table numbers follow the current manuscript: Tables 1–7 sit in the main text, Tables S1–S13 in
the supplement. Earlier drafts carried one sequence of sixteen tables, so older text that
quotes "Table 12" means Table 7 here, "Table 3" means Table S9, and so on.

## Figures

| Manuscript figure | File | Reads |
|---|---|---|
| Fig. 1 gain ladder (`make_fig1.py`) | `figures/fig1_gain_ladder.pdf` (+ `.csv`) | Tables 1, 3, 4, S1–S3, S7 result files |
| Fig. 2 decision point (`make_fig3_decision_point.py`) | `figures/fig3_decision_point.pdf` (+ `.csv`) | `rev_thresh_source.json`, `diag4_<src>.json` |
| Fig. 3 capacity (`make_fig4_capacity.py`) | `figures/fig4_capacity.pdf` (+ `.csv`) | `threeway_sweep_result.json`, `threeway_ablation_result.json`, `lc25000_threeway_resnet50_n20.json` |
| Fig. S1 margin vs spread (`make_fig2.py`) | `figures/fig2_mean_stability.pdf` (+ `.csv`) | same set as Fig. 1 |
| Fig. S2 error structure (`make_fig5.py`) | `figures/fig5_confusion.pdf` (+ `.csv`) | `threeway_error_result.json` (3 seeds) |

The script and file numbers are the historical ones; figure numbers in the manuscript moved
when two panels went to the supplement, so `make_fig3_*` produces Fig. 2, `make_fig4_*`
produces Fig. 3, `make_fig2_*` produces Fig. S1 and `make_fig5_*` produces Fig. S2.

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
| §5.5 grouped split | `lc25000_group2_resnet50_n20.json`, `lc25000_group2_efficientnet_b0_n20.json`, `lc25000_group2_stats.json` | `build_group_split_final.py` reads the deposited pair/NCC table `data/lc25000_dup_pairs_v5.npz` and writes the two group lists; then `rerun_protocol.py --mode group3 --groupset group2`. The table itself was produced by `build_group_split_v5.py` from the thumbnail and ResNet50 feature caches |
| Table S13 / §4.11 input-mapping controls | `rev_bs_squash_<cell>.json`, `rev_bs_grid_<cell>.json`, `rev_bs_support_summary.json` | `rerun_protocol_fm.py --squash` and `--grid-range <lo> <hi> --no-auto-wide-bs`, then `rev_bs_support_summary.py` |
| §5.5 earlier protocol (epoch chosen on the report slice) | `lc25000_threeway_resnet50_tail.json` | `rerun_protocol.py`, reference run |
| §5.6 sample-size curve | `lc25000_learning_curve_resnet50.json` | `learning_curve.py` |

## Caveats

* Table S4 is the one table that cannot be rebuilt from the deposited JSON alone: the
  two statistics are computed from the feature matrices, so `domain_stats.py` and
  `rev_squash_stats.py` need the (undeposited) caches. The JSON they produced is
  deposited, so the numbers can be read and cross-checked, but not re-derived without
  the caches.
* **Grouped split.** `data/lc25000_dup_pairs_v5.npz` (15.6 MB) carries every candidate
  pair with its best NCC over the dihedral group and nine rotations, so the split of
  Section 5.5 is rebuilt from the deposit alone: `python code/build_group_split_final.py`
  reproduces `lc25000_group2_stats.json` byte for byte (22,059 components, 1,537
  multi-image groups, 3,198 images in groups, 18,972 / 4,748 train / report, zero groups
  spanning the split). What is *not* deposited is the thumbnail cache that
  `build_group_split_v5.py` reads to generate the candidate pairs in the first place (377 MB).
* `H512` / `H708` in any file name denote the **MLP width matched to the KAN
  parameter budget**, never a batch size; the batch size is in `meta.batch` (512
  everywhere unless a robustness run says otherwise).
* Parameter counts sit in `meta.params` (four-head runs) or in the top-level
  `bspline_params` / `mlp_params` fields (B-spline runs).
* The support-set sweep file with `scale 1.0` used `H_wide_bs = 580` (10 seeds), so its
  B-spline margin (+1.010 pp) differs from the 708-wide 20-seed margin (+0.870 pp) in
  Table 2; §5.2 of the manuscript says so explicitly.
* `figures/nf_style.py` optionally imports a panel-alignment checker from outside this
  repository. Without it the alignment gate is skipped and the export is unchanged.
* **Summary fields and the matched reference.** `summary.<head>.diff_vs_wide` is always
  the difference against `wide`, the MLP matched to the *Chebyshev* budget. For the
  B-spline head the parameter-matched reference is `wide_bs`, and the difference against
  it is stored as `summary.bspline.diff_vs_wide_bs` / `p_vs_wide_bs` (present in the
  files produced by `rerun_protocol_fm.py`). From this version on, `rev_resummarize.py`
  also writes `summary.<head>.matched_reference`, `diff_vs_matched`, `t_vs_matched` and
  `p_vs_matched`, so the pairing is explicit for every head. Read `diff_vs_matched` when
  quoting a head; every table in the manuscript is recomputed from `res[]` and is
  unaffected by this naming. Worked example: `crc9_fm_dinov2l_20seed.json` has
  `diff_vs_wide = +1.201 pp` (against the 580-wide MLP matched to the Chebyshev budget)
  and `diff_vs_matched = +0.870 pp` (against `wide_bs`), the value used in the paper.
* **Width search.** The matched width is chosen by a closed-form parameter count,
  `2H² + (d_in + n_cls + 3)H + n_cls` (three hidden layers of width `H`, one bias each,
  plus the output bias). Earlier versions of the search in `clean_lc25000_heads.py`,
  `bspline_kan_experiment.py`, `bspline_kan_b0.py`, `crc_9class_heads.py`,
  `crc_colon_generalize.py`, `kan_ablation_clean.py` and `kan_regularization.py` used
  `+2H` instead of `+3H` and therefore undercounted by one hidden bias. The two forms
  select the same `H` for 30 of the 32 published budgets; the exceptions are the two
  two-class cells at 1280 and 1536 dimensions, where the old form chose `H=472`
  (1,052,090 parameters) and `H=656` (1,871,922) and the corrected form chooses 468 and
  652. The published MHIST rows were produced with 472 and 656 and are retained, since
  both are within 0.5 % of the KAN budget; a re-run under the corrected form would move
  those two margins by well under the seed spread. `meta.H_wide` / `meta.H_wide_bs` in
  each result file records the width actually used.
