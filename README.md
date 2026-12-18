# EEG Command Disambiguation under Strict Holdouts

This repository contains the code, summarized results, and CVPR-style paper for the ARIS assignment. The paper uses the project's latest direction: subject-specific EEG decoding for robot command disambiguation under strict image- and session-holdout evaluation.

## Assignment mapping

- **Paper (English, CVPR 2026 template):** `Do_EEG_Decoders_Generalize_Strict_Image_and_Session_Holdout_Evaluation_for_Robot_Command_Disambiguation.pdf`; source in `paper/`.
- **Complete experimental results:** tables and figures in the paper; machine-readable summaries in `results/*.json`.
- **Code:** scoring and analysis scripts in `src/`, figure generation in `figures/make_figures.py`.
- **ARIS:** the local ARIS CLI is installed (`aris` v0.4.28), but no executor API key is configured locally (`aris doctor` reports `API auth: NOT FOUND`). The paper was therefore prepared directly from the frozen project protocols and results rather than through a live ARIS model call.

## Main finding

A subject-specific posterior-channel ridge decoder reaches 15/16 two-read correct identification on cereal/milk under disjoint image and session holdouts, but three newer pairs fail (11/16, 6/16, 13/32) and none supports a usable 0.80 confidence gate. A same-session control gives 7/24, below cross-session training (14/24). At the execution layer, an interface-level +13.76-point selection gain does not become a closed-loop gain; a preregistered 12-scene replication of rereading allocation shrinks to −0.0635 points.

## Directory layout

```
paper/          CVPR 2026 LaTeX source and compiled PDF
figures/        PDF figures and the script that generates them
results/        Summarized JSON result files from the reported rounds
src/            Offline scoring/analysis scripts
```

## Reproducing the paper artifacts

```bash
python3 figures/make_figures.py
cd paper && tectonic -X compile main.tex --outdir .
```

The scripts in `src/` consume summarized JSON files in `results/`. They do not contain or redistribute raw EEG EDF files. The underlying public dataset is [THINGS-EEG2 / NEMAR nm000134](https://nemar.org/dataset/nm000134?v=v1.0.3).

## Scope and limitations

- Four development subjects and four concepts per pair in the strict-holdout batches.
- Paired AUC shares subjects and images; it is not an independent-sample statistic.
- Robot execution results are replay over frozen endpoints, not new closed-loop trials.
- The positive cereal/milk pair is not claimed to generalize across concepts.
