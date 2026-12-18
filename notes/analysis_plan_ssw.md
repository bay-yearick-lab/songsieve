# Analysis specification for the frozen-system evaluation on Sapsucker Woods (and the matching Powdermill analysis)

Written 16 Dec 2026, 18:59 CST, **before any Sapsucker Woods window was processed** (the run is queued behind other
jobs; `research/ext2/prospect_ssw.json.partial.jsonl` does not exist at the time of writing). Frozen code and model
checksums: `research/ext2/FROZEN.txt` (18:55). This file is not edited after the first window is processed; any later
analysis is labelled exploratory in the paper. The Powdermill annotation-independent run uses the same protocol but
Powdermill outcomes were partly seen in development (first 25 windows, and the target-conditioned evaluation), so
Powdermill is supporting evidence and Sapsucker Woods is the confirmation.

## Data
- Sapsucker Woods soundscapes (Kahl et al. 2022; Zenodo 7079380; CC BY 4.0). Of the 70 one-hour files starting
  05:00-11:59 local time in April-July 2017, a seeded random 24 (seed 7; `research/ext2/ssw/files.txt`); 12 distinct
  recording dates. From each file a seeded random 60 of its 240 consecutive 15-s windows: 1,440 windows = 6.0 h of audio
  sampled from 24 hour-long files (to be written exactly this way).
- Audio: FLAC 32 kHz, resampled to 48 kHz (polyphase 3/2) as the system expects.
- Annotation boxes of unidentified birds (`????`) are kept as "unidentified": they never count as a reference positive
  and never as a match.

## Procedure (identical to Powdermill; `research/prospect.py`)
1. Detector = BirdNET+ v3.0.1 regional model (the station's model; regional label set = the geographic filter) on the
   unprocessed window, clip score = maximum over 5-s windows (hop 2.5 s). Every animal label >= 0.25 is a proposal
   (at most 6 per window, highest first). Annotations are not consulted.
2. SongSieve (`hclean2.clean3`, final rule, `SONGSIEVE_CODEC` unset) runs once per proposal with the proposed label;
   each proposal is evaluated on its own rendering.
3. Contrast: stationary spectral gating of the window (noisereduce, prop_decrease 1.0), scored for every proposal.

## Decision universe and truth
- Unit = (15-s window, species). Reference-positive = an annotation box of that species overlaps the window by > 0 s.
  Sensitivity: overlap >= 0.5 s.
- A proposal is "annotation-matched" if its species is reference-positive in that window, otherwise
  "annotation-unmatched" (never called a false positive without qualification: annotations omit faint/unidentifiable
  calls and merge bouts).
- Recall denominator = all reference-positive (window, species) pairs, including species never proposed (missed by the
  end-to-end pipeline in every arm).

## Policies (reported separately, with these names)
- **Station emulation:** proposals with detector score >= 0.8 (the station's trigger), evaluated at 0.8.
- **Candidate rescoring:** all proposals >= 0.25, evaluated at 0.5 and 0.8.

## Primary endpoints (Sapsucker Woods; Holm over these three)
1. Candidate rescoring at 0.8, verifier 1: change in annotation-matched detections and in annotation-unmatched
   detections per hour (SongSieve minus unprocessed), with the precision of newly promoted detections (numerator and
   denominator).
2. Independent classifier (Perch v2; primary definition: target species is the top class among all 14,795 classes,
   non-bird classes included, in at least one 5-s window): net change in annotation-matched detections and in
   annotation-unmatched detections, SongSieve minus unprocessed.
3. Matched-workload comparator: SongSieve at 0.8 against the unprocessed scores at the raw threshold that yields the
   same number of verifier-1 detections over the proposal universe (threshold found on the Sapsucker data itself =
   descriptive operating-point comparison; and the threshold found on Powdermill transported to Sapsucker = the
   transported comparison).

## Secondary (descriptive)
- Same quantities for verifier 2 and at 0.5; spectral gating as contrast; station-emulation policy.
- Annotation-unmatched proposals stratified by initial score (0.25-0.49, 0.50-0.79, >= 0.80) and by delivered setting
  (mask-based, line-removed, unprocessed): median and 90th-percentile score change, upward crossings.
- Other annotated species of the window, detected before, still detected in a rendering made for another species.
- Species lists per file (annotation-matched and -unmatched species), per arm.
- Delivered settings, share mask-based, median candidates tried.

## Uncertainty
- Paired cluster bootstrap over the 24 hour-long files (10,000 replicates, seed 7), ratios recomputed within each
  replicate; leave-one-date-out (12 dates) as sensitivity. No significance claim about generalisation across dates.
- Exact McNemar on discordant pairs as an unclustered descriptive check only.
