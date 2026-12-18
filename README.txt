SongSieve | Supplementary Data S2
Yong Yi Bay and Kathleen A. Yearick

Extract the ZIP and run from its root. Tested with Python 3.14 and uv.
No audio, classifier downloads, cloud account or GPU needed for score replay.
Licenses: code (*.py) MIT, see LICENSE; trained mask CC BY-NC-SA 4.0 and
data, scores and documentation CC BY 4.0, see LICENSE-DATA.

  shasum -a 256 -c SHA256SUMS
  uv run --no-project --python 3.14 --with numpy==2.5.5 python -B release/replay/run.py

The command checks three complete JSON results against analysis/outputs:
primary_ssw (planned Sapsucker Woods contrasts), win_replay (Powdermill
excerpt comparison only) and stats_sne (western primary and secondary
analyses). It compares workflows.json, followup.json, grid.json,
high_sierra.json, acoustic.json and window_tradeoff.json with
expected/. It fails on a discrepancy. The figures and replay write only to
release/replay/outputs. Followup contains the matched gate comparisons
and unrestricted Perch study. Grid contains the two development samples
and the additional Sapsucker Woods dates. Lost/gained arrays are ordered
by verifier (BirdNET+, BirdNET v2.4), threshold (0.25, 0.5, 0.8), then
losses and gains. In stream.novel the two values are matched and unmatched.

Exploratory timing sensitivities:
In grid.json, lock_08 requires exact agreement at 0.8 AND preservation of
positive windows at 0.25 and 0.5. exact_only keeps the clip constraints
at all three thresholds but locks windows only at 0.8. This extra replay
is not a change to the frozen live selector. affected_db includes only
clips with fewer changed decisions and a measurable background in both
outputs. paired_change is the median of refined minus clip, not a
difference of medians. trigger_subset uses the raw BirdNET+ maximum >=0.8.

Table S25 (exploratory): window_tradeoff.py independently reconstructs the
clip bounds in integer thousandths and requires identical 0.8 histories.
In window_tradeoff.json the four rows correspond to combined, exact_first,
common_first and subset_min_loss. Both latter policies use the combined
fallback if no mask qualifies. Ranked minimizes losses at 0.25 and 0.5
without sacrificing a positive kept by First. min_loss omits this subset
constraint and selected the same outputs here. Paired intervals for the
unrestricted minimum versus First thus also apply to Ranked in these
samples. Intervals use 10,000 paired resamples of files (Powdermill),
sources (mixtures) or dates (Sapsucker Woods), Python Random seed 7.
The trigger subset is part of the 204, not an extra cohort. This is a
score replay, not a new default or an option in the frozen live selector.

Table 2: release/experiment/table2.csv contains 289 mixtures x 6
generators x 2 modes. key joins cand_win_bench.json. source is species,
observation ID and sound ID, without the passage suffix; use this whole
source for clustering. nr_stat and nr_ns are stationary and non-stationary
gates, specsub spectral subtraction, mixit4_best the oracle channel.
Fixed = first output; loop = selection under both verifier bounds. hum
and plain mean line removal and original. raw_v1/v1 and raw_v2/v2 are
original/output maxima. Gain is the shadow estimate in the call band;
call_band_change_db is signed (negative = loss), between_call_drop_db
is suppression. Yield requires all participating bounds, gain >=3 dB and
change >=-6 dB. acoustic.json reports measured fallback values; historical
gives the original in-call convention (zero for comparator hum fallbacks).
The archived intervals for Table 2 used the historical convention.

The copy of S1 in release/submission is the attribution and role ledger.
Pool membership does not imply fitting. main_clarity_db is blank if there
was no usable main-pool excerpt. fitting_audio and profile_input refer
only to the released model (main pool, >=22 and >=15 dB respectively).
benchmark_after_screen is before proposal eligibility. restricted drops
all retained sources that also appear in either download pool, without
changing the model or any selection. Use of these derived measures does
not require access to station recordings.

In workflows.json, ssw, pm and sne refer to Sapsucker Woods, Powdermill and
Sierra Nevada. The bound audit comprises 11,709 + 34,881 + 14,166 checks.
Raw-stream additions for SongSieve (matched/unmatched): 8/0, 78/2 and 25/4.
These are additions, not totals or estimates of unrestricted precision.
The primary archive retains numeric zero for empty bootstrap tails; interpret
these as zero observed draws, not zero population probabilities.

Section S15 (descriptive, outside the protected decisions): limits.py
recomputes the survival of other annotated species in renderings made for
another species and the ROC AUC of matched against unmatched proposals
before and after processing, with file-level bootstrap intervals (about
20 s; same command as above with limits.py in place of run.py).

Optional: regenerate Figures 1, 4–7, S1 and Audio S1–S4 after score replay (one line):

  uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 --with onnxruntime==1.32.0 --with matplotlib==3.11.2 python -B release/replay/figures.py

To draw the graphical abstract and Figures 2 and 3, run the same command
with artwork.py in place of figures.py. Install the Liberation Serif and
Liberation Mono fonts (TrueType) for matching typography. Both scripts use
the public Powdermill excerpt, the included mask model and archived window
scores for selection. Figure 2 shows the line-removed spectrogram (48 dB
below the displayed peak) and mask for the same time and frequency bins as
the graphical abstract below. The image pair uses the original bins
without Gaussian smoothing. Figure 3 shows the first four candidates and
the archived clip scores. Figures 4 and S1 use the paired field scores.
Figure 5 uses acoustic.json, the intervals in Table 2 and the additional
yields in the coverage table. Figure 6 uses grid.json. Figure 7 uses
counts from the component experiment in Supplementary Table S13. The
script computes the Wilson intervals.

Audio S1–S4 use the same excerpt as Figure 1. The script resamples the
44.1 kHz mono recording to 48 kHz, removes the mean and applies the
evaluation normalization to each waveform. In order, these are the
original, the strongest mask candidate (S1 in Figure 3), clip selection
(F-30) and window selection (F-18).
The output WAV files use 24-bit PCM with no additional level adjustment.

The graphical abstract shows 1.1–4.1 s of Powdermill excerpt 10. Upper and
lower ridges show the original and the clip-rule output (F-30), whose
BirdNET+ and BirdNET v2.4 scores it prints, with low frequencies nearest
the middle. Both use STFT bins 34–78 and frames
207–768. Heights use dB relative to the original spectral peak, smoothed
for display by a Gaussian (SD 0.85 bins, 2.6 frames), then mapped using
max(0, (dB + 50)/45)^1.7. The contour map shows the shared mask (SD 0.9
bins, 2.6 frames), with contours at gains 0.05, 0.15, ..., 0.95. These
display transformations do not enter inference or selection. The field
total counts 1,540 + 1,440 + 1,980 + 3,982 clips across the four surveys.

Data and provenance
  results/ext: Chronister, Rhinehart, Place and Kitzes (2021), Powdermill,
  https://doi.org/10.5061/dryad.d2547d81z (CC0). The included WAV is the
  unprocessed 15-s excerpt for key 10: Recording_1_Segment_06.WAV, starting
  at zero-based frame 6695236, 44,100 Hz. Focal selection 189, TUTI.
  Source mirror https://zenodo.org/records/4656848, wav_Files.zip, member
  CRC32 2943860990 (decimal). The focal annotation is not a constraint.
  results/ext2: Kahl, Charif and Klinck (2022), Sapsucker Woods, CC BY 4.0,
  https://doi.org/10.5281/zenodo.7079380. Sample in ssw_files.txt.
  results/ext3: Kahl, Wood, Chaon, Peery and Klinck (2022), Sierra Nevada,
  CC BY 4.0, https://doi.org/10.5281/zenodo.7050014. All 33 files.
  release/experiment/hsn.json: Clapp, Kahl, Meyer, McKenna, Klinck and
  Patricelli (2023), southern Sierra Nevada, CC BY 4.0, version 1,
  https://doi.org/10.5281/zenodo.7525805. The 100 source recordings are
  not included. We transformed event boxes to unique identified labels in
  each complete 15-s interval with positive overlap and added model scores.
  https://creativecommons.org/licenses/by/4.0/

The field tables contain derived overlap durations and classifier outputs,
not full audio or every rejected rendering. Pair prospect and prospect_gen
records by key, then proposed scientific name. c3 and c24 are clip maxima;
p1 indicates Perch top-1 in any window. Explicit nulls denote unavailable
class scores, not below-threshold measurements. Candidate tables for the
Powdermill excerpts and mixtures have per-window scores. The mixture
analysis removes segments in analysis/outputs/leaked_segs.json before
applying eligibility. The taxonomy extract retains scientific name and
class for the proposals and regional model. The derived perch_labels.txt
contains only observed winners and available scored names, not class IDs.
Use the original ordered export for inference, not this reduced file.

The original plans in code/frozen and notes and the frozen Python files
are provenance records. Their historical paths are not replay instructions.
notes/freeze_records holds the freeze records verbatim and the original
files byte for byte, as hashed at freeze (sha256sum -c SHA256_at_freeze).
The code/ copies differ from them only in comments, paths and names.
code/hum.py is the line remover; code/hx/hclean.py implements the mask;
code/frozen/hclean2.py is the frozen selector; code/atten_check.py is the
STFT-consistency check, with its result in analysis/outputs/atten_check.json.
The original
prospect scripts document field inference, including the recorded decoder
amendment. They require the original paths, audio and external classifiers.
For separate acquisition, see Supplementary Methods and:
  https://huggingface.co/tphakala/BirdNET-Plus-V3.0
  north-america-east FP32 build 2, 3.0.1 (SHA-256 starts 8da6eb9f)
  https://github.com/tphakala/birdnet-go
  BirdNET_INT8_ARM.onnx v2.4 and labels_sci.txt
  https://huggingface.co/tphakala/Perch-v2-Models
  perch_v2.onnx FP32 (SHA-256 starts bf0c8467) and matching labels
No third-party classifier weights, private station audio, station logs,
training backgrounds or controlled-mixture audio are distributed here.
This is not a full retraining or acoustic benchmark kit.

Optional: live two-verifier inference and new-date replication

Use an empty scratch directory next to release, not the experiment
directory. Review classifier licenses first. The following commands use
curl, Python 3.14 and the CPU exports (~160 MB). Start at the ZIP root.

  mkdir timing-run
  cd timing-run
  cp ../results/ext2/ssw_files.txt .
  uv run --no-project python -B -c "import sys; sys.path.insert(0,'../release/experiment'); import acquire as a; [a.model(n) for n in ('v3.onnx','v24.onnx','v24.txt')]"
  uv run --no-project --python 3.14 --with numpy==2.5.5 --with scipy==1.18.1 --with onnxruntime==1.32.0 python -B ../release/replay/enhance.py ../release/replay/powdermill_0010.wav 'Baeolophus bicolor' refined.wav --models . --policy refine

The CLI accepts a 15 s mono PCM16 WAV and a bird covered by both models
with a raw BirdNET+ maximum >=0.25. It writes a lossless 48 kHz float64
WAV to a new path and verifies the file again. Use clip (default), refine
(fewer timing changes at fixed coverage), positive (protect all positives),
lock_08 (also forbid new 0.8 positives), or lock_all (exact at all three).
For this example the clip and refine settings are S1_floor-30, positive
is S1_floor-18, and the exact policies return plain. This is an opt-in
research implementation, not a change to the original frozen model.

To score the 17 new recordings in the same directory (ffmpeg, ~1.6 GB of
audio, sparse files and HTTP range support required):

  uv run --no-project python -B -c "import sys; sys.path.insert(0,'../release/experiment'); import acquire as a; a.corpus('ssw',7079380,27762497845,timing=True)"
  uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with onnxruntime==1.23.2 python -B ../release/experiment/transfer.py
  uv run --no-project python -B ../release/experiment/combine.py timing
  cmp timing.json ../release/experiment/timing.json
  cd ..

Optional: re-run the matched gates and complete raw Perch export

Start at the ZIP root. Linux with NVIDIA CUDA and cuDNN, curl and a
sparse-file-capable filesystem are required. Allow at least 15 GB free for
the 57 recordings (~5.65 GB), models and runtime, plus download cache.
The acquisition script requests only the selected ZIP members. A cached
file with a bad hash or CRC must be removed from scratch before retrying.

  mkdir field-run
  cd field-run
  cp ../results/ext2/ssw_files.txt .
  uv venv --python 3.12 .venv
  uv pip install numpy==2.2.6 scipy==1.15.3 noisereduce==3.0.3 'onnxruntime-gpu[cuda,cudnn]==1.23.2' av==16.0.1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  .venv/bin/python -B ../release/experiment/inputs.py
  .venv/bin/python -B ../release/experiment/acquire.py
  .venv/bin/python -B ../release/experiment/infer.py --check
  cmp check.jsonl ../release/experiment/calibration.jsonl
  .venv/bin/python -B ../release/experiment/infer.py
  .venv/bin/python -B ../release/experiment/stream.py
  .venv/bin/python -B ../release/experiment/combine.py field
  cmp gate.json ../release/experiment/gate.json
  cmp stream.json ../release/experiment/stream.json

The unsharded commands give the same sample as running --shard i --total N
once for each i from 0 through N-1 in the same scratch directory. We used
N=16 for gates, N=4 for stream, with CUDA_VISIBLE_DEVICES set to i modulo
two. Do not mix shard layouts. If numerical outputs differ across machines,
retain the regenerated files separately and examine the differences; do
not replace the reference data. See amendments.txt for implementation QC.

Gate keys are clip, gate type, species, add-back source. "original" reuses
that gate's archived six-candidate selection, not necessarily raw audio.
"unprocessed" means normalized original. Other entries are [setting, c3,
c24, p1]. The paired score audit includes decisions reused in this way.
Stream keys map to the five ordered winning labels. The five plan files
and their SHA-256 checks are under release/experiment. Hashes document
file identity, not independent time registration.

Optional: regenerate the High Sierra (HSN) transfer study

Use the Linux CUDA environment from field-run above, in a fresh folder
at the ZIP root. The fetcher verifies the data and classifier downloads.
Allow 10 GB plus package caches and check model licenses separately.

  mkdir hsn-run
  cd hsn-run
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  ../field-run/.venv/bin/python -B ../release/experiment/hsn_fetch.py
  ../field-run/.venv/bin/python -B ../release/experiment/hsn.py --check
  ../field-run/.venv/bin/python -B ../release/experiment/hsn.py
  ../field-run/.venv/bin/python -B ../release/experiment/hsn_merge.py
  cmp hsn.json ../release/experiment/hsn.json
  ../field-run/.venv/bin/python -B ../release/experiment/stream.py
  ../field-run/.venv/bin/python -B ../release/experiment/hsn_merge.py --stream
  cmp hsn_stream.json ../release/experiment/hsn_stream.json

See hsn_plan.txt, hsn_qc.txt (including the short-file amendment) and
hsn_frozen.sha256. We used 18 shards over two A100s, as above, and
merged only after all jobs exited successfully. Raw recordings and weights
of third-party classifiers are unnecessary for the nine score replays.
In hsn.json, samples gives decoded file lengths at 32 kHz; covered lists
exact scientific name matches. Each clip maps to [reference labels, runs].
Runs use v3 = North America East, west = North America West. Each proposal
has raw [BirdNET+, v2.4, Perch top-1 flag] and three selections [setting,
BirdNET+, v2.4, Perch top-1 flag, ordered rejected score pairs]. In rejected
pairs, a missing second score can also mean the first already failed.
high_sierra.json gives within-run paired totals and date resampling. For
each contrast, common restricts to shared proposals, other excludes
White-crowned Sparrow. Counts are not independent across the two exports.
Additional descriptive checks: excluding_split omits historical Yellow
Warbler matches; corroborated_files and corroborated_dates count distinct
species-file or species-date pairs supported by a match in the same clip.
The exploratory keep_raw comparison (hsn_stream.txt) uses all five raw
Perch winners per clip, exported in 8 shards. File/day additions are
relative to same-clip matches anywhere in the full raw stream. The lookup
maps scored or annotated names to Perch labels or null when unavailable.
