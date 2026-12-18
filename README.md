<p align="center">
  <img src="assets/hero.png" alt="SongSieve graphical abstract: ridge plots of a Tufted Titmouse recording from Powdermill before and after enhancement, with the species mask between them" width="100%">
</p>

# SongSieve

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25385530.svg)](https://doi.org/10.5281/zenodo.25385530)
[![replay](https://github.com/bay-yearick-lab/songsieve/actions/workflows/replay.yml/badge.svg)](https://github.com/bay-yearick-lab/songsieve/actions/workflows/replay.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-1B2A41.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-1B2A41.svg)](LICENSE-DATA)
[![Model: CC BY-NC-SA 4.0](https://img.shields.io/badge/model-CC%20BY--NC--SA%204.0-1B2A41.svg)](LICENSE-DATA)
[![Python 3.14](https://img.shields.io/badge/python-3.14-1B2A41.svg)](README.txt)

Code, trained mask, analysis plans and derived scores for the article *SongSieve: Enhancing bird recordings without losing protected BirdNET detections by keeping bioacoustic foundation models in the loop* (submitted to Ecological Informatics).

Noise reduction can remove the detections that a passive acoustic monitoring archive relies on. SongSieve puts two frozen BirdNET releases (BirdNET+ v3.0 and BirdNET v2.4) in the selection loop, without retraining or calibration. For each proposed species in a 15-s clip, a species-conditioned U-Net and observation-adding candidates produce progressively gentler renderings. The first waveform whose verifier scores drop by at most 0.07 while still meeting every protected threshold (0.25, 0.5, 0.8) that the original met is delivered, and the normalized original is the fallback, so no protected detection is lost. Perch v2, an independent bioacoustic foundation model, scores the results and takes no part in selection.

Yong Yi Bay and Kathleen A. Yearick

| Measured | Result |
| --- | --- |
| Protected clip decisions lost, 8,942 clips from four soundscape surveys | **0** for every in-loop generator; 60,756 score-bound checks on the three original samples and 25,473 at the High Sierra lakes, no violations |
| BirdNET+ detections at 0.8 lost on controlled mixtures | **0** in the loop, versus 31 to 72 of 234 (13 to 31 %) for five established methods without verification |
| Median between-call suppression on 289 mixtures | **49.8 dB** (CI 42.0 to 60.2), versus at most 20.6 dB for the other generators in the loop |
| Positive BirdNET v2.4 windows at 0.8, 429 Powdermill excerpts | **764 of 764** retained with positive-window protection (50 gained), versus 459 of 764 with clip protection |
| Changed window decisions at 0.8, nine held-out Sapsucker Woods dates | **98 to 45** of 2,856 with timing refinement (54.1 %, date-bootstrap CI 26.3 to 80.5); the same 155 of 204 clips received masks |
| Perch v2 matched detections at Sapsucker Woods, same candidate count and add-back | **+61** over stationary gating (CI 24 to 105), **+53** over non-stationary gating (CI 21 to 87) |
| Perch v2 versus raw audio at Sapsucker Woods, pre-specified | **net +54** matched detections (125 gains, 71 losses; CI 6 to 116; Holm-adjusted p = 0.0468) |
| Cost on a Raspberry Pi 500 alongside the detector | median **16.1 s** per 15-s clip and 42.9 J above the listening load (51 runs on 17 clips) |

In the two California surveys (Sierra Nevada and High Sierra lakes), SongSieve showed no consistent Perch advantage as a replacement for raw audio; at the High Sierra lakes, supplementing raw detections recovered a species-date record missed by raw Perch. Archives can thus keep raw detections while delivering cleaned audio that preserves specified decisions.

## Clip and window protection

<p align="center">
  <img src="assets/fig1_chain.png" alt="Spectrograms and BirdNET v2.4 window scores for the original Powdermill excerpt, the clip-protection output F-30 and the positive-window output F-18" width="100%">
</p>

**Figure 1.** The same Tufted Titmouse (*Baeolophus bicolor*) excerpt from Powdermill. Bars give BirdNET v2.4 scores at the centers of overlapping 3-s windows; outlines mark the two original positives at 0.8 (dashed line). (a) Original. (b) Clip protection selects $F_{-30}$, positive only in the final window. (c) Positive-window protection selects $F_{-18}$, retaining both positives and adding five. The excerpt is included as `release/replay/powdermill_0010.wav`, and Audio S1 to S4 of the article are regenerated from it by `release/replay/figures.py`.

## Quick start

The repository root is the root of Supplementary Data S2. Score replay needs no audio, classifier downloads, cloud account or GPU. Tested with Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --python 3.14 --with numpy==2.5.5 python -B release/replay/run.py
```

`run.py` checks three complete JSON results against `analysis/outputs/` (`primary_ssw`, `win_replay`, `stats_sne`) and compares `workflows`, `followup`, `grid`, `high_sierra`, `acoustic` and `window_tradeoff` with `expected/`. It exits with an error on any discrepancy and writes only to `release/replay/outputs/`. The first lines of a passing run are:

```
primary_ssw: matches archive
win_replay: matches archive
stats_sne: matches archive
```

The [replay workflow](.github/workflows/replay.yml) runs both commands on each push to `main`.

To regenerate Figures 1, 4 to 7, S1 and Audio S1 to S4 after the score replay:

```bash
uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 --with onnxruntime==1.32.0 --with matplotlib==3.11.2 python -B release/replay/figures.py
```

Run the same command with `artwork.py` in place of `figures.py` to draw the graphical abstract and Figures 2 and 3. The Liberation Serif and Liberation Mono fonts (TrueType) give matching typography.

[`README.txt`](README.txt) documents every output field and gives the optional commands for live two-verifier inference on a new clip, scoring the nine additional Sapsucker Woods dates, re-running the matched gates and raw Perch export (Linux, NVIDIA GPU), and regenerating the High Sierra transfer study.

## Repository map

| Path | Contents |
| --- | --- |
| [`release/replay/`](release/replay/) | Score replay (`run.py` and the analysis modules it calls), Section S15 descriptive outcomes (`limits.py`), live selection CLI (`enhance.py`, `selection.py`), figure and audio scripts (`figures.py`, `artwork.py`), Powdermill excerpt 10 |
| [`release/experiment/`](release/experiment/) | Acquisition, inference, gate and stream scripts; the five analysis plans with their SHA-256 files; amendments; paired field scores for the gates, raw Perch stream, new-date timing study and High Sierra transfer; Table 2 mixture records (`table2.csv`) |
| [`model/`](model/) | Trained mask (`sep_h.onnx`), species profiles, per-species low-cut table, BirdNET+ V3.0 regional label list |
| [`code/`](code/) | Line remover (`hum.py`), mask (`hx/hclean.py`), frozen selector (`frozen/hclean2.py`), original field inference scripts; frozen plans and statistics as provenance records |
| [`results/`](results/) | Candidate tables and paired field scores: `ext` Powdermill, `ext2` Sapsucker Woods, `ext3` Sierra Nevada, `gen` controlled mixtures, `ds` taxonomy extract |
| [`analysis/outputs/`](analysis/outputs/) | Archived results that the replay checks |
| [`expected/`](expected/) | Expected outputs of the six replay comparisons |
| [`notes/`](notes/) | Sapsucker Woods analysis plan |
| [`release/submission/`](release/submission/) | Supplementary Data S1: identifiers, licenses, attributions and roles of the 1,029 iNaturalist recordings |
| `README.txt`, `SHA256SUMS` | S2 documentation and checksums of every S2 file |

The plans and frozen Python files under `code/frozen/` and `notes/` are provenance records. Their paths are historical and are not replay instructions.

## Data provenance and licenses

| Files | License |
| --- | --- |
| Source code (`*.py`) | MIT, see [LICENSE](LICENSE) |
| Trained mask: `model/sep_h.onnx`, `model/profiles.json` | CC BY-NC-SA 4.0, see [LICENSE-DATA](LICENSE-DATA) |
| Derived scores, analysis plans, Supplementary Data S1 and other data files | CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA) |
| `release/replay/powdermill_0010.wav` | CC0 1.0 (unprocessed excerpt of the Powdermill data set) |
| `model/v3_labels.txt`, `release/experiment/perch_labels.txt` | Apache 2.0 (BirdNET+ V3.0 and Perch v2 label lists) |

The mask was fitted on 560 iNaturalist recordings, and the species profiles were computed from 739. Of these 739, 205 are licensed CC BY-NC or CC BY-NC-SA and 12 CC BY-SA, so the trained mask is released under CC BY-NC-SA 4.0: non-commercial use, with adaptations shared under the same terms. `release/submission/supplementary_data_S1_recordings.csv` gives the license and attribution of every recording.

The derived scores come from four annotated soundscape data sets. Please credit them when reusing the scores:

- Powdermill: Chronister, Rhinehart, Place and Kitzes (2021), [doi:10.5061/dryad.d2547d81z](https://doi.org/10.5061/dryad.d2547d81z), CC0 1.0.
- Sapsucker Woods: Kahl, Charif and Klinck (2022), [doi:10.5281/zenodo.7079380](https://doi.org/10.5281/zenodo.7079380), CC BY 4.0.
- Sierra Nevada: Kahl, Wood, Chaon, Peery and Klinck (2022), [doi:10.5281/zenodo.7050014](https://doi.org/10.5281/zenodo.7050014), CC BY 4.0.
- High Sierra lakes: Clapp, Kahl, Meyer, McKenna, Klinck and Patricelli (2023), [doi:10.5281/zenodo.7525805](https://doi.org/10.5281/zenodo.7525805), CC BY 4.0.

The CC BY 4.0 data sets require attribution, a link to the license and a note of changes. The scores here are derived overlap durations and classifier outputs, not audio; the transformations are described in `README.txt` and the Supplementary Methods.

Not included: third-party classifier weights (BirdNET+ v3.0, BirdNET v2.4, Perch v2; obtain them separately and review their licenses), field audio other than the Powdermill excerpt, iNaturalist audio, mixture audio, and residential station recordings, which may contain identifiable speech. Exact retraining and reconstruction of the mixtures therefore need the original recordings; the score replay does not.

## Citation

```bibtex
@article{bay2026songsieve_article,
  author  = {Bay, Yong Yi and Yearick, Kathleen A.},
  title   = {{SongSieve}: Enhancing bird recordings without losing protected {BirdNET} detections by keeping bioacoustic foundation models in the loop},
  journal = {Ecological Informatics},
  year    = {2026},
  note    = {Submitted}
}

@misc{bay2026songsieve,
  author       = {Bay, Yong Yi and Yearick, Kathleen A.},
  title        = {{SongSieve}: code, trained mask and paired scores for detection-preserving enhancement of bird vocalizations},
  year         = {2026},
  howpublished = {Zenodo, version 1.0.0},
  doi          = {10.5281/zenodo.25385531}
}
```

Version 1.0.0 (doi:10.5281/zenodo.25385531) is the version described in the article. The concept DOI [10.5281/zenodo.25385530](https://doi.org/10.5281/zenodo.25385530) always resolves to the latest version.

## License

Code: MIT, see [LICENSE](LICENSE). Trained mask: CC BY-NC-SA 4.0. Data and derived scores: CC BY 4.0. See [LICENSE-DATA](LICENSE-DATA) for the file-by-file split and attribution requirements.
