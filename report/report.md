# Piano-to-Guitar Arrangement: Experiment Report

Self-supervised pre-training on guitar tablature followed by rule-rewarded GRPO, with no paired piano–guitar data.
Draft of 2026-12-19. Every result below is from a finished run, and each row of § 1 names the demo clip that goes
with it (`report/demo/index.html`).

## 1. Confirmed results at a glance

| # | Claim | Evidence | Demo |
|---|---|---|---|
| R1 | The learned arranger keeps the piano's harmony better than a strong rule baseline, at the same melody fidelity. | Test chord accuracy .895 vs .818 (B2), melody accuracy .974 vs .936 (§ 4.1) | D1 |
| R2 | One model follows a requested difficulty; rule systems cannot. | Difficulty-condition satisfaction beg / int / adv .95 / .84 / .96 vs B2 .08 / .19 / .73 (§ 4.1) | D2 |
| R3 | Both stages are necessary, and constrained decoding matters. | GRPO from scratch collapses (melody .006); no augmentation → no difficulty control (§ 4.2) | — |
| R4 | Long GRPO runs stopped collapsing once the log-probability is restricted to grammar-legal tokens. | 3 collapsing configurations become stable; gradient norm 10³–10⁴ → .25 (§ 4.3) | — |
| R5 | The full pipeline runs on piano audio. Beat-phase repair recovers most of the harmony lost to beat tracking. | Audio input chord accuracy .685 → .854 with `refine_beats` (§ 4.4) | D4 |
| R6 | The remaining quality ceiling is the input extractor, not the arranger. | Melody accuracy .78 with learned input vs .92 with human-annotated input (§ 4.4) | — |
| R7 | Listeners preferred the rule baseline B2 over our first system. | Round-1 MOS (7 raters): B2 3.86 > B1 3.31 > Ours 3.06 (§ 4.5) | D5 |
| R8 | A reward built from round 1's findings moves the output toward what listeners rated well, and listeners hear it as an improvement (preliminary). | Notes / clip 130 → 88, top-melody F1 .80 → .89 (§ 4.6); round 2, 3 raters: new − old Ours overall +.40 ± .50, all 3 raters prefer new; gap to B2 −1.07 → −.67 (§ 4.7) | D6 |
| R9 | A voicing reward removes redundant doublings without losing chords, but does not improve the listener-predicted score further. | Doublings −45–65 % vs `lis3` (§ 4.6); round 2: `lisv` − `lis3` overall −.13, naturalness −.40 (§ 4.7) | D6 |

Round 2 of the listening test has 3 raters so far (§ 4.7); its numbers will be updated if more responses arrive.

## 2. Task and system

**Task.** The input is a piano piece: symbolic (MIDI) or audio. The output is a playable solo-guitar tablature
(string and fret for every note). The tablature should keep the melody and harmony and sound idiomatic, and it
should follow a user condition: a difficulty level (beginner / intermediate / advanced) or hand limits.

**No paired data.** No public piano↔guitar corpus exists at scale. Both stages therefore meet in a shared content
representation. A content extractor E turns either a guitar tab or a piano segment into a melody line plus
per-beat chords.

- **Stage 1: self-supervised.** The model learns content → tab by reconstructing GAPS guitar tabs from E(tab).
  Two augmentations, simplify and pianoize, make the input look like piano content. Hindsight condition tokens
  (the tab's own difficulty and hand span) teach the condition vocabulary for free.
- **Stage 2: GRPO with rule rewards.** Prompts are POP909 piano segments with random conditions. For each prompt
  the model samples G tabs, which are scored by:
  - strict melody F1 against the piano melody
  - chord recognisability against the piano chords
  - a difficulty reward on difficulty prompts
  - batch style matching against GAPS texture statistics, per difficulty level

  Grammar and hand limits are enforced at decoding time.
- **Model.** Decoder-only Transformer, 85M parameters (d 768, 12 layers, RoPE / RMSNorm / SwiGLU), 593-token tab
  vocabulary.
- **Whole songs.** The song is cut into 4-bar segments. Each segment is generated with the previous bar as context
  and picked by a seam score (hand movement and octave jumps across the cut). The search is beam 2 × 8 candidates.
- **Deployment front end.**
  - MIDI input: a learned melody extractor and a learned chord recogniser.
  - Audio input: Basic Pitch transcription → beat tracking with phase / downbeat repair → the same extractors.

## 3. Evaluation

| Metric | Meaning |
|---|---|
| MA | Melody accuracy: strict F1 between the tab's melody and the piano melody given to the model |
| CA | Chord accuracy: share of beats whose tab notes are recognised as the piano's chord |
| CC | Chord-tone coverage |
| MA_h / CA_h | The same scores, against POP909's human melody / chord annotations (end-to-end evaluation) |
| CSR | Condition satisfaction rate: share of outputs inside the requested difficulty band (n = 1000 per level) |
| Idiom distance | Distance of texture statistics from real GAPS tabs (lower is better) |

Test sets:
- POP909-CL test, 400 segments × G 8.
- 40 whole test songs for seams.
- 30 test songs end to end.

Listening tests use 20-second clips rendered with the same guitar SoundFont for every system.
Each clip is rated on a 1–5 scale for the four criteria common in arrangement listening tests (e.g. Q&A,
arXiv 2306.01635; audio-to-symbolic arrangement, arXiv 2112.15110): **Faithfulness** to the piano original
(melody first), **Harmonicity** (no wrong-sounding accompaniment notes), **Naturalness** (how likely a human
guitarist would arrange it this way, judged on content, not timbre) and **Overall musicality**. Raters also pick a
favourite version per song. Version order is randomised per rater and per song. We report MOS with 95 % CIs and
paired within-rater differences.

## 4. Results

### 4.1 Learned arranger vs rule baselines (R1, R2)

POP909-CL test, 400 segments × G 8:

| System | MA | CA | CC | CSR beg / int / adv | Idiom dist ↓ |
|---|---|---|---|---|---|
| B1 rule: melody + bass | .989 | .458 | .821 | .26 / .22 / .53 | .413 |
| B2 rule: melody + Fretwork chord shapes | .936 | .818 | .946 | .08 / .19 / .73 | .382 |
| Stage 1 only (B4) | .775 | .282 | .763 | .52 / .40 / .63 | .281 |
| **Ours** (`mlp8k8`, 8.8k GRPO steps) | **.974** | **.895** | **.973** | **.95 / .84 / .96** | **.172** |
| Real GAPS tabs | — | — | — | — | 0 |

- GRPO lifts the Stage-1 model on every metric (CA .282 → .895).
- It beats the best rule system on harmony (CA +.077) and texture (idiom .172 vs .382).
- It follows the difficulty condition, which neither rule system can.
- Beginner outputs thin out like human tabs: notes per beat rise with level, as in GAPS.

**Demo D1:** one passage as piano, B2 and Ours.
**Demo D2:** the same passage at beginner / intermediate / advanced, with the tabs side by side. The difference is
mainly in the fingering; round 1 showed listeners hear it only weakly (§ 4.5).

### 4.2 Each part of the pipeline is needed (R3)

800-step ablations against the same Stage-1 start and seed:

| Ablation | What happens |
|---|---|
| GRPO from scratch (no Stage 1) | Collapses to ~4 open-string notes per segment: melody .006. The rules are satisfied but the output is useless. |
| Stage 1 without augmentation | The difficulty condition is never learned (CSR .04 / .12 / .86; monotonicity .02) |
| Base reward only (no difficulty reward) | Similar content, but advanced CSR .37 and monotonicity .33 |
| No constrained decoding | 12 % of outputs break the tab grammar |

### 4.3 Stable long training (R4)

GRPO runs collapsed after about 1,700 steps, in every configuration tried (with and without a KL anchor, 2 seeds
each). Diagnosis: probability mass kept leaking onto grammar-illegal tokens that constrained sampling never emits,
until gradients exploded (10³–10⁴). Computing the policy log-probability over legal tokens only (`--masked_lp`)
removed the collapse: gradient norm flat at ≈ .25, and 9k steps still improving.

| Run | Dev MA / CA at +3000 steps | Collapse |
|---|---|---|
| β 0, full vocabulary (2 seeds) | .73–.85 by +1800 | yes, +1700 |
| β 0, masked | .971 / .872 | no |
| KL anchor, full vocabulary (2 seeds) | — | yes, +1600–1700 |
| KL anchor, masked | .981 / .907 | no |

### 4.4 End to end: from MIDI and from audio (R5, R6)

**Audio input** (12 test songs; scores against human annotations):

| Input | MA_h | CA_h |
|---|---|---|
| Clean MIDI | .655 | .813 |
| Audio → transcription, correct beats | .542 | .862 |
| Audio → transcription, tracked beats | .455 | .685 |
| Audio → transcription, tracked beats + `refine_beats` | .489 | .854 |

**Current default** (`tmeldq5_llc`, trained on the deployment inputs; 30 test songs, full pipeline):

| Input | MA_h | CA_h |
|---|---|---|
| MIDI | .768 | .795 |
| Audio | .573 | .800 |
| Human-annotated melody and chords (ceiling) | .92 | .82 |

- Every arranger variant since Round 8 lands at the same full-pipeline scores (MIDI ≈ .77 / .79, audio ≈ .57 / .80).
  The gap to the human-annotated input is the extractor's.
- An independent replication by a collaborator agrees (24 held-out songs, paired bootstrap): annotated chords raise
  chord accuracy from 84 % to 94.5 %, and annotated melody adds 15 points of melody F1.
- Seed-to-seed spread in full-pipeline scores reaches .02, so differences below that are not claimed.

**Demo D4:** one passage as the piano, Ours from MIDI, and Ours from the piano audio.

### 4.5 Listening test, round 1 (R7)

Round 1 tested an older system. Ours was `mlp8k8`; audio input used the earlier beat tracker without repair.
Setup: 7 raters (all passed the attention check), 5 songs, 1–5 ratings for melody clarity, harmony, natural guitar and overall (round 2 words these as Faithfulness, Harmonicity, Naturalness and Overall musicality, with concrete listening cues; compare systems within a round, not absolute scores across rounds).

| System | Faithfulness (melody) | Harmony | Naturalness | Overall |
|---|---|---|---|---|
| B2 rule | **4.71 ± .24** | **4.11 ± .30** | **3.31 ± .39** | **3.86 ± .37** |
| B1 rule | 4.54 ± .29 | 3.60 ± .36 | 3.17 ± .48 | 3.31 ± .37 |
| Ours | 3.83 ± .43 | 3.34 ± .45 | 2.83 ± .39 | 3.06 ± .40 |
| Ours from audio (old pipeline) | 2.23 ± .41 | 1.57 ± .23 | 1.29 ± .17 | 1.37 ± .20 |

Mean ± 95 % CI over 35 ratings (7 raters × 5 songs). Favourite version: B2 19, Ours 9, B1 7 of 35.

- Paired Ours − B2 (same rater, same song): overall −.80 ± .49, melody −.89 ± .45 (the largest gap), harmony
  −.77 ± .50, naturalness −.49 ± .50. B2 ≥ Ours on every song.
- Automatic metrics and listeners disagree: Ours wins on CA, but B2 keeps the melody as the top voice in every
  chord and stays on the source rhythm.
- Across clips, the overall rating rose with how often the melody is the top note (r +.36) and fell with note count
  (r −.38). Fit on the first 6 raters, which set the round-2 reward: overall ≈ 2.88 + 1.65 · top-melody F1 − 0.008 · notes per clip.
- Difficulty is hard to hear: listeners ranked the three levels fully correctly 38 % of the time (8 of 21; chance 17 %).

**Demo D5:** the round-1 clips of one song (piano, B2, B1, Ours, Ours from audio).

### 4.6 A reward built from the listening test, plus voicing (R8, R9)

Round 1 points to three measurable terms per segment: melody-as-top-note share (top), share of onsets on source
onsets (sync) and notes per quarter (npq). Re-ranking 8 candidates with them changed little (144 → 130 notes), so
we trained them into the policy instead (600 GRPO steps from the default). Settings:
- density is penalised only above B2's level;
- harmony weight 1.5;
- in the `lisv` runs, a voicing term penalises same-onset pitch-class doublings and rewards source chord-tone
  coverage (adapted from a collaborator's experiment).

Chord accuracy is on the dev T1 set (best checkpoint). The clip features use the round-2 protocol:
- passages: bars 16–31, played window bars 4–11;
- decoding: beam 2 × 8, with the same re-rank weights for every system;
- reported as the mean over 8 tuning songs | the 5 survey songs.

Predicted overall applies the round-1 fit to these features.

| Run | Listener reward | Chord acc. | Notes / clip | Top-melody F1 | Doublings / quarter | Predicted overall |
|---|---|---|---|---|---|---|
| default `tmeldq5_llc` | — | .92 | 132 \| 130 | .88 \| .80 | .27 \| .26 | 3.27 \| 3.15 |
| `llc_lis` | linear density penalty | .56–.60 | 76 (tuning) | — | — | — |
| **`llc_lis3`** | density hinge at 3.4, sync 1, harmony 1.5 | .88 | **91 \| 88** | **.92 \| .89** | .17 \| .11 | **3.67 \| 3.64** |
| `llc_lisv` | `lis3` + voicing | .89 | 98 \| 97 | .88 \| .81 | **.09 \| .04** | 3.56 \| 3.44 |
| `llc_lisv2` | voicing instead of the density hinge | .91 | 125 \| 126 | .88 \| .81 | .10 \| .05 | 3.33 \| 3.21 |
| B2 rule | — | — | 108 \| 106 | .98 \| .99 | .66 \| .73 | 3.64 \| 3.66 |

- A plain density penalty deletes chord tones (CA .92 → .56). Penalising only the excess (`lis3`) keeps most of
  them. It reaches B2's predicted rating with 15–20 % fewer notes than B2.
- The voicing term works as designed:
  - Doublings drop 65–85 % vs the default and 45–65 % vs `lis3`.
  - Difficulty control is kept: CSR .95 / .89 / .96.
- Voicing does not beat `lis3` on what round 1 says listeners care about. `lisv` leaves more notes (97 vs 88) and a
  less clear top melody (.81 vs .89), at the same chord accuracy (.89 vs .88).
- Without the density hinge (`lisv2`), voicing keeps the chord accuracy (.91) but barely thins the texture (126
  notes). Removing doublings alone does not make the arrangement sparser.
- Decision: `llc_lis3` stays as the round-2 system. Voicing is reported as a measured, but not yet perceptually
  validated, improvement in texture.

**Demo D6:** each survey passage as piano, old Ours (round 1), the default, `llc_lis3`, `llc_lisv` and B2.

### 4.7 Listening test, round 2 (preliminary, 3 raters)

Same 5 songs and passages as round 1. Each song has the round-1 piano, old Ours (`mlp8k8`) and B2 clips byte for
byte, new Ours (`llc_lis3`), `llc_lisv`, and on two songs new Ours from the piano audio. Version order is random per
rater and song; all 3 raters passed the attention check. Two of them also did round 1 (matched by nickname). One
rater finished in 6 minutes, less than the audio length, so every result is also checked without them.

| System | Faithfulness | Harmonicity | Naturalness | Overall | Favourite |
|---|---|---|---|---|---|
| B2 rule | **4.73 ± .30** | **4.07 ± .49** | **3.40 ± .50** | **3.73 ± .59** | 10 / 15 |
| New Ours (`lis3`) | 4.13 ± .60 | 3.27 ± .62 | 2.87 ± .66 | 3.07 ± .65 | 1 |
| `lisv` (+ voicing) | 4.33 ± .49 | 3.40 ± .66 | 2.47 ± .42 | 2.93 ± .49 | 3 |
| Old Ours (round-1 clips) | 4.00 ± .60 | 3.07 ± .56 | 2.73 ± .56 | 2.67 ± .62 | 1 |
| New Ours from audio (2 songs) | 3.50 ± 1.21 | 3.33 ± 1.09 | 2.33 ± .83 | 2.17 ± .94 | 0 |

Paired differences in overall (same rater, same song; 15 pairs, 6 for audio):

| Comparison | All 3 raters | Without the 6-minute rater | Win / tie / loss |
|---|---|---|---|
| New − old Ours | **+.40 ± .50** | +.40 ± .60 | 7 / 5 / 3 |
| New Ours − B2 | −.67 ± .76 | −.40 ± .67 | 3 / 6 / 6 |
| Old Ours − B2 | −1.07 ± .59 | −.80 ± .57 | 1 / 4 / 10 |
| `lisv` − new Ours | −.13 ± .63 (naturalness −.40) | −.40 ± .84 | 6 / 2 / 7 |

- Direction: every rater scored new Ours above old Ours (rater means 2.2 vs 1.8, 3.2 vs 3.0, 3.8 vs 3.2), and the
  gap to B2 shrinks from −1.07 to −.67. With 3 raters this is not significant (sign test p ≈ .34); B2 is still
  rated best and is the favourite in 10 of 15 songs.
- Voicing (`lisv`) is not heard as better than `lis3`, and is rated less natural, matching the prediction in § 4.6.
- Audio input: the current pipeline scores 2.17 overall and 3.33 harmonicity, against 1.37 and 1.57 for the round-1
  audio pipeline. Both returning raters gave the old audio clips 1.0. This compares across rounds with reworded
  questions, so it is indicative only.
- Anchors: the returning rater who took 14 minutes rated the identical old-Ours and B2 clips within .2–.6 of their
  round-1 scores; the 6-minute rater rated old Ours 1.2 lower than in round 1. Mean overall by presentation
  position is flat (2.87–3.13), so the random order did not favour later versions.

## 5. Limitations

- Content quality is bounded by the front end: melody extraction and beat / downbeat estimation for audio (§ 4.4).
- Playability is only checked automatically: a hand model, a fingering cost and decoding-time span limits. No
  guitarist has played the outputs.
- Difficulty control is reliable in the tablature but weakly audible, so a listening test cannot validate it.
- Listening tests are small (7 raters in round 1, 3 in round 2); round-2 differences are directional, not significant.
- The round-1 system has since been replaced, and round 2 is still collecting.
- A collaborator found a boundary bug in the seam metric. Seam numbers from before the fix are not reported here.

## 6. Reproduction

- Code: `hejijun-ho/piano2guitar`.
- Run queues: `scripts/queues/` (the listener and voicing runs are `x_llis*.sh` and `x_llisv.sh`).
- Model weights: GitHub release v1.0.
- Full experiment log: `docs/experiment_notes.md` and `README.md`.
