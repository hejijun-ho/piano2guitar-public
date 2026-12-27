# piano2guitar: Piano-to-Guitar Arrangement

Self-supervised pre-training on guitar tabs (Stage 1, GAPS) + rule-based GRPO on piano segments with random
user conditions (Stage 2, POP909-CL). Zero labels, zero paired data. Started from research plan v0.2; the final
system is a simplified version justified by the ablations below (see "Final system: simpler and better"); the
released default (`mlp8k8`, "Round 4" §12: MA .974 / CA .895 / CSR .95 / .84 / .96) drops the playability reward
and trains 8800 GRPO steps under a moving KL anchor with grammar-masked log-probs (`--masked_lp`, which removed the
long-run collapse, §11–12); the previous defaults `p3_6k` and `fin_ctx` scored MA .967 / CA .872 and .949 / .776.

How the two stages connect: the same content extractor E turns a guitar tab (Stage 1) or a piano segment
(Stage 2) into one shared representation (melody skyline + per-beat chords). Stage 1 learns content → guitar
tab by reconstructing GAPS tabs (with simplify/pianoize augmentation and hindsight condition tokens); Stage 2
starts from the same Transformer weights, feeds it piano content plus a user condition, samples G tabs and
updates it with GRPO on rule-based rewards that compare each tab against the piano (melody, chords) and check
playability and the requested difficulty. Hand constraints (span / barre / max fret) are enforced at decoding time.

## Setup

```bash
conda create -n p2g python=3.11 -y && conda activate p2g
pip install -r requirements.txt        # torch: pick the wheel matching your CUDA
python scripts/download_data.py        # GAPS, POP909-CL, Fretwork -> ./data (override with P2G_DATA=/path)
python scripts/build_data.py           # windows + physics calibration -> data/processed, configs/physics.json
```

Pre-trained checkpoints (GitHub release `v1.0`, 342 MB each; skip Stage 1 / GRPO training):

```bash
mkdir -p runs/tmeldq5_llc runs/tmeldq5_mlp runs/x4dq_mlp runs/mlp8k8 runs/p3_6k runs/fin_ctx runs/s1_simp_pz runs/melody_ext3 runs/fin_tmel_s3k runs/chord_e200_d384_c256 runs/melody_ext5bp
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_llc.pt -O runs/tmeldq5_llc/best.pt       # default (Round 8)
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_tmeldq5.pt -O runs/tmeldq5_mlp/best.pt  # previous default
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_x4dq.pt -O runs/x4dq_mlp/best.pt      # best with rule melodies
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_mlp8k8.pt -O runs/mlp8k8/best.pt          # previous default
# learned chord recogniser, used by scripts/arrange.py by default (58 MB; README 16, "Round 8")
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_chord.pt -O runs/chord_e200_d384_c256/best.pt
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_p3_6k.pt -O runs/p3_6k/best.pt   # previous default
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_final_ctx.pt -O runs/fin_ctx/best.pt
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_stage1_s1_simp_pz.pt -O runs/s1_simp_pz/best.pt
python scripts/eval_suite.py --system mlp8k8 --ckpt runs/mlp8k8/best.pt --mode full   # reproduces the default row
# optional learned piano-melody extractor (44 MB, see "Round 3" section 2)
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_melody_ext3.pt -O runs/melody_ext3/best.pt
# optional melody extractor for transcribed audio (trained on Basic Pitch transcriptions; "Round 8")
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_melody_ext5bp.pt -O runs/melody_ext5bp/best.pt
# optional alternative model (fuller texture, better chords, best with --melody_ckpt; "Round 3" section 3)
gh release download v1.0 -R hejijun-ho/piano2guitar -p p2g_tmel_s3k.pt -O runs/fin_tmel_s3k/best.pt
```

Arrange a whole piano MIDI (POP909-style tracks or any piano MIDI) and listen to it:

```bash
python scripts/arrange.py --midi song.mid --out out/song                       # -> out/song.musicxml / .mid / .json
                                                       # (learned melody @ .08 + learned chords, beam 2 x G8 by default;
                                                       #  --melody_ckpt none = rule melody; --beam 1 --G 4 = 4x faster)
python scripts/arrange.py --midi song.mid --out out/song_t --ckpt runs/fin_tmel_s3k/best.pt \
    --melody_ckpt runs/melody_ext3/best.pt                                      # best end-to-end vs human annotations
python scripts/arrange.py --midi song.mid --out out/song_beg --diff beg --maxfret 7 --barre no --lock
python scripts/render_audio.py out/song.mid                                     # -> out/song.wav (needs fluidsynth)
```

**Unsteady playing (default timing front end, `p2g/frontend.py`).** A MIDI played without a click (beginner-like
tempo drift / hesitations) is detected (`nom_fit` < .657: under 65.7% of onsets near the file's own 16th grid) and
re-timed with PM2S beat tracking; a steady or quantised MIDI keeps its own tempo (`--timing nominal|pm2s` to force).
The demo's audio path uses beat_this + `fix_beats` instead of librosa. Evidence (simulated unsteadiness only):
`results/front_select_test.json` - MIDI detector right on 64/64 test segments, melody F +.028, chords +.038 vs file
tempo, no loss on steady input; audio melody +.016, chords +.017 vs the old grid. Optional extras (without them the
old behaviour is used and the output JSON says so):

**Simplify the piano first (12-25, negative so far).** Reduce the piano (`p2g/reduce.py`: `outer` = highest+lowest note per onset, `beg` = also drop short covered inner notes and off-beat bass; design choices, not tuned), then extract and arrange; GRPO prompts come from the reduced piano while the reward stays against the original. 30-song MIDI e2e: control MA_h .768 / CA_h .795 / 3.24 notes per beat; reduced-input GRPO `red_outer` (step 600, OOM at the 50% memory cap) .638 / .747 / 2.66, `red_beg` .560 / .723 / 2.75; reducing only at inference with the control model gives the same numbers, so retraining does not recover the loss. Output is simpler; whether listeners prefer it is untested (demo page section, `report/talk/build_reduce_clips.py`).

```bash
git clone https://github.com/cheriell/PM2S ~/ext/PM2S          # MIT; or set PM2S_DIR. Checkpoint: see its README (Zenodo 10520196)
pip install torchaudio einops rotary-embedding-torch mir_eval && pip install --no-deps beat-this   # MIT; demo audio path
```

The `.musicxml` opens as TAB + staff in MuseScore / Guitar Pro. Demo audio (POP909 #010 / #020, piano source vs
our guitar arrangement, same GM soundfont): release assets `demo_*.mp3`; tabs in `results/demo/`.

| File | What | SHA-256 |
|---|---|---|
| `p2g_llc.pt` | **Default** (`tmeldq5_llc`, Round 8): `tmeldq5_mlp` + 1500 GRPO steps on the deployment inputs (prompt melody from the learned extractor @ .08 and chords from the learned recogniser, each p = .5). Same full-pipeline quality as `tmeldq5_mlp` (MIDI .768 / .795, audio .573 / .800) with better difficulty control: large CSR .958 / .903 / .960 (mean .940 vs .927) | `ea5245e5…368bd102` |
| `p2g_tmeldq5.pt` | Previous default (`tmeldq5_mlp`, Round 8): melody-thinning Stage 1 (`s1_tmel`) -> GRPO 6000 steps with learned-melody prompts -> 3000 steps with the continuous difficulty target. Used with the learned melody extractor at threshold .08. 30-song full pipeline vs previous default: clean MIDI melody MA_h .652 -> **.767**, CA_h .802 -> .792; rendered audio MA_h .499 -> **.568**, CA_h .803 -> .799. Large CSR .941 / .881 / .960 | `7e9d1921…b00cee1a` |
| `p2g_x4dq.pt` | Best model with rule melodies (`x4dq_mlp`, Round 8): `x4_mlp` (12k steps) + 1500 GRPO steps with the continuous difficulty target (`diff_mode quantile`, `--diff_target`). Large CSR test .966 / .877 / .932 (mlp8k8 .953 / .842 / .950), T1 CA .929, Lc input CA_h .826 | `4f26affa…5bd6b068` |
| `p2g_mlp8k8.pt` | Previous default (`mlp8k8` = `x3_mlp_s1` best): `p3_6k` + 2800 GRPO steps with `--masked_lp` ("Round 4" §12) | `b1de85d3…88382761cb4` |
| `p2g_p3_6k.pt` | Previous default (`p3_6k`): Stage 1 + 6000 GRPO steps, no R_play, moving KL anchor ("Round 4" §6–7) | `26fe3501…0928463` |
| `p2g_final_ctx.pt` | Previous default (`fin_ctx`): `fin_nokl3k` + 400 GRPO steps with the context tasks on ("Round 3" §6) | `83afd1bf…cd9150994` |
| `p2g_final_nokl3k.pt` | `fin_nokl3k`: final recipe, 1500 + 1400 GRPO steps (best dev score of a 1500-step continuation; "Round 3") | `697c698b…f67a647c` |
| `p2g_tmel_s3k.pt` | Alternative (`fin_tmel_s3k_d`): melody-thinning Stage 1, 1500 + 600 GRPO steps; best CA, densest | `e3889ddd…5d9a95` |
| `p2g_chord.pt` | Learned chord recogniser (`chord_e200_d384_c256`, README 16); **default prompt chords** of `arrange.py` (CA vs human .761 → .818) | `875b9368…9844d9c8` |
| `p2g_melody_ext5bp.pt` | Melody extractor fine-tuned on real Basic Pitch transcriptions (transcribed test F1 .666 vs skyline .513; clean .812) | `b6e46898…36536c62` |
| `p2g_melody_ext3.pt` | Learned piano-melody extractor v3 (note F1 .801; `--melody_ckpt`) | `50963ea3…ff0f286e` |
| `p2g_final_fin_simple_nokl.pt` | Previous default (Stage 1 + simplified GRPO, 1500 steps, best on dev; "Final system" tables) | `2ec719f4…ecef1` |
| `p2g_stage1_s1_simp_pz.pt` | Stage 1 (GAPS reconstruction + simplify/pianoize aug), GRPO init | `2a1ca70a…7b209` |
| `p2g_tmel_s.pt` | `fin_tmel_s`: Stage 1 with melody thinning + GRPO with learned-melody prompts (section 4 of "Whole songs") | `44f1d3c4…0fa80ef` |

`configs/` and `results/` are committed (calibration used for all runs; every eval JSON behind the tables),
checkpoints (`runs/`) and data are not. All scripts are run from the repo root. One GRPO run of 1500 steps takes
≈ 2 h on one RTX 5090 (32 GB).

## Layout

| Path | What |
|---|---|
| `p2g/guitar.py` | Fret geometry `d(n) = L(1-2^(-n/12))`, L = 650 mm; string 1 = high E (MusicXML convention) |
| `p2g/musicxml_tab.py` | GAPS MusicXML TAB parser (ElementTree; handles backup/forward/chord/ties/grace, per-piece tuning incl. drop-D) + MusicXML writer (gate check v) |
| `p2g/pop909.py` | POP909-CL processed MIDI → piano notes (MELODY+BRIDGE+PIANO), bars from meter changes, expert chords |
| `p2g/content.py` | **Content Extractor E** (§3.3): beat grid, sustain-aware skyline, per-beat chord labels (template matching + Viterbi smoothing) |
| `p2g/tokenizer.py` | Single vocabulary (593 tokens; 582 + appended `capoc_*` capo-condition and `tex_*` texture tokens): conditions, content, `<rep>`/`<ctx>` context, tab (`capo`, `<bar>`, `pos`, `sf_s_f`, `d`) |
| `p2g/rewards/` | Gate, `R_mel` (monotonic alignment + 12-key oracle, numba), `R_harm` (role-weighted coverage + boundary DP), `R_play` (Viterbi fingering in mm / mm·s⁻¹), `R_tex`, `R_idiom` (open strings + 373 Fretwork shapes), task rewards (`R_rel`, `R_cont`, `R_rep`, `R_diff`, `R_hand`), naive variants for RD ablations |
| `p2g/generate.py` | Batched KV-cache sampling + constrained decoding (grammar; fret ≤ max, simultaneous span ≤ s_max, finger/barre budget) |
| `p2g/model.py` | Decoder-only Transformer (RoPE, RMSNorm, SwiGLU), 85M (d=768, 12L) / 206M (d=1024, 16L) |
| `p2g/baselines.py` | B1 (melody + lowest note + optimal fingering), B2 (+ Fretwork shapes) |
| `p2g/evaluate.py` | §7 metrics: PR, MA, CA, CC, Pass@1, Worst-of-G, CSR, monotonicity, diversity, idiomaticity distance |
| `scripts/build_data.py` | Windows (4 bars), physics calibration on GAPS, hindsight stats → `data/processed/*.pkl`, `configs/physics.json` |
| `scripts/e1_extractor.py` / `e0_reward_validation.py` | E1 / E0 |
| `scripts/train_stage1.py` / `train_grpo.py` | Stage 1 / Stage 2 |
| `p2g/rewards/style.py` + `style_bands.json` | Idiom features, GAPS reference histograms (global + per level), batch style-matching reward, difficulty measures from other papers |
| `scripts/eval_suite.py` / `make_tables.py` | E2–E8 evaluation, §8 tables → `results/tables.md` |
| `scripts/download_data.py` / `style_bands.py` | Dataset download / GAPS reference histograms |
| `scripts/diag_harm.py`, `fingering_bench.py`, `indep_difficulty.py`, `gaps_level_stats.py` | Diagnostics and comparisons with published work |
| `p2g/arrange.py`, `scripts/arrange.py` | Whole-song arrangement: 4-bar segments, seam handling (capo lock, previous-bar context, hand-continuity and melody-octave terms), stitching, seam metrics, MIDI export; CLI |
| `p2g/melody_model.py`, `scripts/train_melody.py` | Optional learned piano melody extractor (Transformer note classifier, POP909 MELODY labels) |
| `scripts/oracle_content.py`, `join_eval.py`, `render_audio.py` | Content-extractor ceiling, seam evaluation, FluidSynth rendering |
| `scripts/diag_melody_input.py`, `precompute_lmel.py` | Output density vs input melody diagnosis; learned-extractor melodies for GRPO prompts (`--p_lmel`) |
| `scripts/queues/*.sh` | Exact command queues of every reported run (`fin_simple_nokl.sh` = final system, `x_long_nokl.sh` → `x_seam.sh` = the default `fin_ctx`) |

## Running (from the repo root, conda env `p2g`; long runs inside tmux)

```bash
python scripts/build_data.py                     # ~20 s with 32 procs
python scripts/e1_extractor.py                    # E1, writes configs/eparams.json
python scripts/e0_reward_validation.py            # E0
python scripts/train_stage1.py --name s1_noaug --capo 0 --pianoize 0 --gaps_name gaps
# fine-tune with simplification + pianoize (makes conditions effective, see below)
python scripts/train_stage1.py --name s1_simp_pz --init runs/s1_noaug/best.pt --capo 0 --pianoize 0.5 --p_oct 0.7 \
    --p_simplify 0.5 --gaps_name gaps_stride1 --lr 1e-4 --warmup 200 --steps 10000 --eval_every 1000
python scripts/train_grpo.py --name ours --init runs/s1_simp_pz/best.pt --rollout_mode grammar --lr 2e-6
python scripts/train_grpo.py --name a4_basereward --init runs/s1_simp_pz/best.pt --rollout_mode grammar --lr 2e-6 --no_task_rewards
python scripts/eval_suite.py --system ours --ckpt runs/ours/best.pt --mode full
python scripts/eval_suite.py --system b4_mask --ckpt runs/s1_simp_pz/best.pt --mode full          # = A3 (Stage 1 only)
python scripts/eval_suite.py --system b3_rerank --ckpt runs/s1_simp_pz/best.pt --mode full --rerank 4
# FINAL (simplified) system: 3-term reward + R_diff, batch style matching (per level), no context tasks, no KL
python scripts/style_bands.py                     # GAPS reference histograms (global + per difficulty level)
python scripts/train_grpo.py --name fin_simple_nokl --init runs/s1_simp_pz/best.pt --rollout_mode grammar --steps 1500 \
    --lr 5e-6 --beta 0 --no_ctx --style_match 0.5 --style_level \
    --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
python scripts/eval_suite.py --system fin_simple_nokl_rerank --ckpt runs/fin_simple_nokl/best.pt --mode full --rerank 4
python scripts/indep_difficulty.py --ckpt runs/fin_simple_nokl/best.pt --name final   # difficulty w/ other papers' measures
python scripts/fingering_bench.py; python scripts/gaps_level_stats.py
# v2 (previous main system): reward v2 + faster update; optional --p_draft / --tex_cond Stage-1 starts
python scripts/build_drafts.py                    # B2 drafts for --p_draft (draft-refinement Stage 1)
python scripts/train_grpo.py --name ours_v2 --init runs/s1_simp_pz/best.pt --rollout_mode grammar --steps 1500 \
    --lr 5e-6 --beta 0.01 --reward '{"mel_strict":0.5,"harm_chordrec":1.0}'
python scripts/diag_harm.py --ckpt runs/ours_v2/best.pt   # per-beat harmony diagnosis
python scripts/make_tables.py
```

Data (Hugging Face): `xavriley/GAPS` (musicxml + metadata only), `Itsuki-music/POP909-CL-Dataset`
(`POP909_processed.zip` + chord CSVs), `HooshangBakht/fretwork-guitar-dataset` (`chords.json`).

## Decisions / deviations (with evidence)

- **Chord labels in E** use deterministic template matching over a duration-weighted pitch-class histogram with
  Viterbi smoothing instead of calling music21 per beat (too slow inside GRPO rewards). E1 (POP909-CL test,
  29,752 beats): root 91.5 %, maj/min 89.4 %, full quality 79.0 %. Parameters tuned on the dev split.
- **Skyline** is sustain-aware ("每個時刻取最高的音"): an onset below a still-sounding melody note is an inner voice.
  On POP909 it matches the MELODY track with F1 0.59 (recall 0.75): the skyline also takes BRIDGE/intro lines.
- **Splits**: GAPS metadata test kept; 101 unsplit pieces join train; every 14th train piece → val.
  POP909-CL: `id % 10 == 0` test, `== 5` dev (reward weights / model selection), rest GRPO train.
- **Physics constants** from GAPS train (`configs/physics.json`): s_comf = 59.6 mm (p75 span), s_max = 112.8 mm
  (p99.5), v_free = 637 mm/s (p95 Viterbi hand speed), c0 so that p75 real-tab cost ↦ R_play = 0.9;
  difficulty levels = D(y) terciles. Real GAPS time points are 99.88 % feasible.
- **λ_nct = 1.5** chosen on GAPS val in E0 (plateau 1.5–2.0).
- Viterbi state uses notes starting at a time point (held notes are not forced to stay fretted, since notated
  durations in classical scores often exceed what is actually held).
- Stage-1 model selection is by **behavior** (POP909 dev generations scored by the rule metrics), not val NLL:
  val NLL starts rising after ~6 epochs while behavior keeps improving. Selection score =
  base·gate + 0.5·mean(CSR beg, CSR adv, CSR hand) on 64 POP dev prompts.

## Training tricks tried for behavior (POP909 dev, 128 prompts, grammar-constrained sampling)

| Stage 1 variant | MA | CA | base | R_play | CSR beg (D) | CSR adv (D) | CSR hand |
|---|---|---|---|---|---|---|---|
| noaug, 85M (best step) | .661 | .367 | .734 | .82 | .02 (≈1.15) | — (≈1.15) | .03 |
| virtual capo only | .555 | .158 | .641 | .90 | | | |
| noaug, 206M, stride-1 windows | .640 | .342 | .709 | .78 | | | |
| + simplify (ft from noaug) | .768 | .280 | .768 | .86 | .30 (.84) | .84 (1.15) | .11 |
| **+ simplify + pianoize p_oct .7** (ft) | .776 | .278 | .790 | .91 | .56 (.56) | .59 (.88) | .45 |
| same, 206M (ft from 206M noaug) | .764 | .273 | .792 | .91 | .50 (.58) | .53 (.85) | .47 |

- Plain Stage 1 **ignores condition tokens**: hindsight conditions are weakly informative because real GAPS tabs
  rarely differ in difficulty for the same content. **Simplification augmentation** (`data.simplify`): keep the
  skyline melody, keep the bass at chord changes (p .7), drop a random share q~U(.3,1) of other notes, optionally
  cap the fret, and in 60 % of cases re-finger the result on the easiest low-position path (same DP/physics as B1;
  24 % also a global octave down). Conditions are re-measured on the thinned tab, content stays E(original).
  This shifts the level distribution (beg 97→142, adv 97→58 of 300) and gives the conditions real signal.
- Generated POP tabs were hard (D≈1.0 vs GAPS beg cut .54) because the model copied the piano melody register
  (mean hand height .55–.69 of fret-12 distance vs .35 on GAPS) and hand speed doubled. **Pianoize with
  p_oct .7** (training content melody an octave above the tab) teaches the octave drop; with it beg D falls to .56.
- Virtual capo as an output hurts content following (MA .55); a bigger model without augmentation only memorizes
  (train loss .01, base plateau .71). Remaining weak spot: chord accuracy (outputs sparse, CA ≈ .28).
- GRPO: unconstrained rollouts waste ~35 % of samples on grammar slips (gate .65), so the main runs use
  grammar-constrained rollouts (dev eval decodes with the same mode); dropout is off during the update.

## Results (POP909-CL test, n = 400 segments × G = 8; full tables in `results/tables.md`)

Run queues: `scripts/queues/lab{0,1,2}.sh` (+ `redo{1,2}.sh`; v2 iteration: `q2_*`, `q3_*`, `q4_*`, `v2_*`). A2/A4/A5 and RD1–RD7 run 800 GRPO steps and are
compared with **Ours @800** (same Stage-1 checkpoint `s1_simp_pz`, same seed); Ours itself runs 1500 steps.
A3 (Stage 1 only, full-mask decoding) is the same system as B4. With the full mask the T3 hand limits are enforced
by construction (CSR(T3) = 1); A1 (no constrained decoding) shows what the policy learned on its own.

| System | MA | CA | CC | Worst base | CSR T2 (beg/int/adv) | Monotonicity | Idiom dist ↓ |
|---|---|---|---|---|---|---|---|
| B1 melody+bass | .989 | .458 | .821 | .890 | .26/.22/.53 | 0 | .413 |
| B2 + Fretwork shapes | .936 | .818 | .946 | .888 | .08/.19/.73 | 0 | .382 |
| B4 = A3 Stage 1 + mask | .775 | .282 | .763 | .730 | .52/.40/.63 | .47 | .281 |
| B3 Stage 1 + best-of-4 | .799 | .317 | .804 | .800 | .71/.65/.84 | .75 | .274 |
| **Ours** (GRPO 1500) | .824 | .406 | .844 | .820 | .81/.39/.85 | .77 | .298 |
| Ours + best-of-4 | .841 | .454 | .882 | .869 | .91/.70/.98 | .89 | .297 |
| Ours-206M, harm/tex ↑ | .793 | .446 | .870 | .819 | .79/.39/.81 | .73 | .275 |
| A1 Ours, no constraints | .729 | .362 | .744 | .364 | .72/.35/.68 | .77 | .297 |
| A2 @800 no aug Stage 1 | .675 | .407 | .798 | .721 | .04/.12/.86 | .02 | .385 |
| A4 @800 base reward only | .834 | .436 | .858 | .821 | .60/.34/.37 | .33 | .274 |
| A5 @800 GRPO from scratch | .006 | .290 | .093 | .364 | (degenerate) | | .888 |
| Ours @800 | .825 | .368 | .821 | .801 | .78/.38/.79 | .71 | .300 |

Reading:
- GRPO improves every content metric over its Stage-1 start (B4 → Ours: MA +.05, CA +.12, CC +.08, worst-of-G
  base +.09) and makes difficulty conditioning work (monotonicity .47 → .77). Reranking stacks on top (.89).
- Task rewards are what make conditions work: A4 (gate + base only) gets similar content scores but
  adv CSR .37 / monotonicity .33.
- Stage-1 augmentation is essential: A2 (GRPO from the unaugmented Stage 1) never learns the difficulty
  condition in 800 steps (D ≈ 1.16 for every level) and loses MA.
- Stage 1 is essential: A5 collapses to ~4 open-string notes per segment (gate and R_play satisfied, MA .006);
  the classic reward-hacking failure of R1-Zero-style training here.
- Constrained decoding matters at inference: without it (A1) 12 % of outputs fail the gate (grammar slips),
  which ruins worst-of-G.
- Rule baselines still win on MA (B1 copies the melody) and CA/CC (B2 plays full shapes) but cannot follow
  any condition (monotonicity 0); "int" remains the hardest level for all learned systems (the D band is narrow).
- RD ablations (@800): positional melody alignment (RD1) raises MA (.870) but lowers CA/CC and raises idiom
  distance; removing R_tex (RD6) likewise trades CA (.334) for MA; binary harmony (RD4) is on par / slightly
  better on CA in this run. Local / fret-count playability (RD2/RD3) and no transposition oracle (RD5) are
  within noise of Ours @800 on POP909 (melodies there are already in key; playability is mask-enforced).
  RD7 (multiplicative compose) is within noise of Ours @800 (MA .823 / CA .370). Raising the R_harm weight on the
  85M model (Ours harm↑, 1500 steps) trades MA −.010 for CA +.024 and a lower idiom distance (.269).
- GAPS test (E2/E6, greedy): Ours MA .967, CA .434, base .885, note-F1 to the original tab .593.

## Iteration v2: why RL was weak, new rewards and new Stage-1 targets

Diagnosis of v1:
- **The rule rewards saturate before the metrics do.** On POP dev, r_mel ≈ .90 while MA ≈ .82 and r_harm ≈ .79
  while CA ≈ .41; R_harm even scores the B2 draft (.91) above the real tab (.89). GRPO had little left to push on.
- **Stage 1 is too sparse.** `scripts/diag_harm.py`: reconstructing GAPS, s1_simp_pz sounds the chord root in 67 %
  of beats (2.5 pitch classes/beat) vs 96 % (3.3) in the real tabs; on POP909 only 55 %. The chords it plays are
  mostly right; it plays too few chord tones. Cause: half of the training targets are simplified, and the
  unconditional prompt samples the full/thin mixture.

Changes (all switchable):
- **Reward v2** (`--reward '{"mel_strict": w, "harm_chordrec": w}'`): blend R_mel with the strict melody F1 of
  E(y), and R_harm with *chord recognisability* (per beat, E(y) recovers the source root: .6, plus quality: +.4).
  Optional `diff_center` (in-band Gaussian for "int") and `--adv_mode component` (per-component group z-scores).
- **New Stage-1 targets**: `--p_draft` (draft refinement: the B2 rule draft is placed in the prompt, the model
  learns to rewrite it into the real tab), `--p_pseudo` (content extracted from a pseudo-piano rendering of the
  tab: melody up 0/12/24, block/broken/alberti/sustained LH), `--tex_cond 1` (texture condition `tex_full` /
  `tex_thin`; simplified targets are labelled thin, inference asks for full unless the level is beginner).

Results, POP909-CL test (section 8.3 of `results/tables.md`; GRPO rows 800 steps from s1_simp_pz unless noted):

| Run | MA | CA | CC | base | Worst MA | Div. | Idiom dist | Mono | CSR T2 |
|---|---|---|---|---|---|---|---|---|---|
| Stage 1 s1_simp_pz (B4) | .775 | .282 | .763 | .794 | .680 | .617 | .281 | .47 | .515 |
| Stage 1 + draft in prompt | .800 | .281 | .769 | .804 | .713 | .578 | .309 | .47 | .509 |
| Stage 1 pseudo-piano content | .728 | .298 | .766 | .787 | .623 | .635 | .257 | .48 | .506 |
| Stage 1 + texture cond | .710 | .319 | .819 | .775 | .604 | .721 | **.156** | .49 | .507 |
| reward v1 (Ours @800) | .825 | .368 | .821 | .850 | .742 | .538 | .300 | .71 | .650 |
| v2 (mel_strict .5, chordrec .5) | .857 | .397 | .830 | .855 | .773 | .525 | .287 | .73 | .656 |
| v2 + centred diff | .853 | .391 | .828 | .852 | .770 | .530 | .281 | .75 | .660 |
| v2 + per-component advantage | .881 | .325 | .802 | .849 | .802 | .457 | .393 | .74 | .652 |
| v2 from draft Stage 1 | .864 | .417 | .838 | .860 | .789 | .507 | .281 | .71 | .637 |
| v2 from texture Stage 1 | .779 | .421 | .851 | .840 | .698 | .576 | .197 | .64 | .602 |
| **v2-fast** (chordrec 1.0, lr 5e-6, β .01) | **.902** | **.595** | **.898** | **.898** | **.835** | .410 | .367 | **.84** | **.769** |

Full 1500-step runs with the v2-fast recipe (`scripts/queues/v2_*.sh`, best-on-dev checkpoint):

| System | MA | CA | CC | base | Worst base | Worst MA | CSR T2 | Mono | Div. | Idiom dist | GAPS MA / CA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 rule draft | .936 | .818 | .946 | .888 | .888 | .936 | .333 | 0 | 0 | .382 | -- |
| Ours (v1) | .824 | .406 | .844 | .864 | .820 | .742 | .682 | .77 | .524 | .298 | .967 / .434 |
| **Ours-v2** (from s1_simp_pz) | .918 | .646 | .920 | .911 | .880 | .861 | **.812** | **.88** | .396 | .375 | .975 / .528 |
| Ours-v2 draft (from s1_draft) | **.922** | **.678** | **.927** | **.917** | **.886** | **.866** | .806 | .87 | .388 | .345 | .973 / .534 |
| Ours-v2 tex (from s1_tex) | .907 | .659 | .926 | .910 | .877 | .848 | .772 | .85 | .412 | .360 | .961 / .522 |
| Ours (v1) + best-of-4 | .841 | .454 | .882 | .893 | .869 | .772 | .864 | .89 | .490 | .297 | -- |
| **Ours-v2 + best-of-4** | .931 | .672 | .944 | .931 | .914 | .886 | **.948** | **.93** | .367 | .372 | -- |
| Ours-v2 draft + best-of-4 | **.932** | **.705** | **.951** | **.935** | **.919** | **.892** | .939 | .93 | .360 | .356 | -- |

Reading:
- **Rule-based RL was not failing because of the rule idea, but because of a saturating reward plus a too
  conservative update.** Replacing R_harm by chord recognisability and letting the policy move (lr ×2.5, β ÷4)
  lifts every content metric at once (no MA↔CA trade-off as with re-weighting) and also condition following
  (monotonicity .77 → .88, CSR T2 .68 → .81). Ours-v2 beats the B2 rule system on base (.911 vs .888) while
  following difficulty conditions, which B2 cannot.
- No collapse into B2-style block shapes: diversity stays ≈ .40 (B2: 0), mean fret 2.2 (B2: 7.3), the bass share
  doubles. The price is idiom distance (.30 → .37): the texture moves away from the GAPS feature distribution.
- Per-component advantage normalisation over-weights the easiest-to-move component (melody: MA .881, CA .325).
- New Stage-1 targets alone change little (±.03); after RL, the draft-refinement start gives the best content
  scores and the most idiomatic texture of the three, the texture-conditioned start the highest diversity.
- With best-of-4 reranking Ours-v2 reaches CSR beg/int/adv .97/.88/.99 (v1: .91/.70/.98); "int" is no
  longer the failure case.
- KL to Stage 1 grows to ≈ .45 at step 800 with β .01; the GAPS reconstruction metrics (MA .97) are unaffected.

## Related work and how our numbers compare

No published system does symbolic piano → guitar *arrangement* with conditions; the closest work covers one
sub-problem each, so we compare on the sub-problem where a common protocol exists.

| Work | Task | Method | Reported evaluation | Relation to our pipeline |
|---|---|---|---|---|
| Song2Guitar (Ariga, Fukayama, Goto, ISMIR 2017) | pop audio → guitar solo cover, 3 difficulty levels | HMM over fingerings with melody/bass/chord emission terms, hand-set parameters; difficulty = hard limits on index-finger movement a_move and fingers per onset a_string | 1 guitarist, 1 song, qualitative; the guitarist found EASY *harder* than NORMAL | closest task; our B1/B2 are of this kind. We measure difficulty ordering quantitatively (below) |
| Fretting-Transformer (Hamberger et al., 2025) | MIDI → tab (fixed notes) | T5 (d=128) + post-hoc pitch correction; capo/tuning tokens | tab accuracy: GuitarToday 98.4 %, DadaGP 81.6 %, Leduc 72.2 % (A* 89.4 / 78.9 / 62.6 %); a difficulty formula (fret stretch + locality + string skip) | fingering sub-problem only; we reuse its difficulty formula as an independent check |
| MIDI-to-Tab (Edwards et al., ISMIR 2024) | MIDI → tab | BERT masked LM, pretrain DadaGP (≈26 k tabs) → fine-tune 281 tabs | string agreement 73.6 % (commercial tools 55–63 %); pretraining +4.0 pts; user study playability 6.0/10 vs real 7.5 | pretraining on large noisy tabs helps; we only use GAPS |
| Ou et al. (arXiv 2408.15176, 2024–25) | multitrack arrangement incl. piano reduction | self-supervised track reconstruction (content → target tracks), 80 M decoder, pretrain 405 k MIDI | piano reduction note F1 85.5 (UNet 58.3; w/o pretraining 78.4); rule baselines: faithful-but-unplayable vs playable-but-incomplete | same self-supervised reconstruction idea as our Stage 1 and same size class; no RL, no playability metric |
| Ramoneda et al. (arXiv 2511.16228, 2025) | difficulty-controlled piano simplification | synthetic (hard, easy) pairs mined from model variations + difficulty classifier | 72–78 % of outputs judged easier; pianists prefer filtered pairs on easiness (44 vs 16) | analogous to our simplification augmentation + hindsight conditions |
| SMART (2025), SymphonyGen (2026) | symbolic music generation | GRPO with *learned* audio/embedding rewards | report diversity loss / instability under reward optimisation | we see the same diversity drop (.52 → .40) with rule rewards |

Our numbers on the comparable sub-problems (`scripts/fingering_bench.py`, `scripts/indep_difficulty.py`):

**Fingering only, GAPS test (491 windows, 20,606 notes), tab accuracy (same string as the real tab):**
lowest-fret baseline **80.1 %**, our physics DP (B1 / R_play) with low-position bias .05 **81.2 %**, .01 76.2 %, pure
physics cost 51.7 %. Classical GAPS sits between Fretting-Transformer's DadaGP (81.6 %) and Leduc (72.2 %) settings.
Pure hand-physics cost prefers positions real players do not use; the low-position prior is what makes it
competitive. This is also why the RL policy drifts to open position (mean fret 2.2 vs ≈ 4 in GAPS).

**Difficulty control checked with measures we did not optimise** (POP909 test, 128 segments × G 2, full mask;
share of segment-wise pairs ordered beg < int < adv):

| System | our D | FT difficulty | a_move (Song2Guitar) | a_string (Song2Guitar) | note density |
|---|---|---|---|---|---|
| Stage 1 (s1_simp_pz) | .86 | .88 | .61 | .77 | .73 |
| Ours v1 | .95 | .96 | .77 | .83 | .66 |
| Ours-v2 | .99 | .99 | .79 | .84 | .59 |
| Final simple β .01 | .99 | .99 | .83 | .92 | .76 |
| **Final (simple, no KL)** | **1.00** | **1.00** | **.84** | .89 | .74 |

The ordering holds under independent measures, so the difficulty control is not an artefact of rewarding our own
estimator (Song2Guitar's hand-set limits did not even order EASY < NORMAL in its own user test). The caveat: RL
controls difficulty through hand position/movement, not note count; beginner outputs of Ours-v2 are as dense as
advanced ones (2.7 vs 2.8 notes/beat), unlike human simplifications. Real GAPS tabs split by the same D terciles
(`scripts/gaps_level_stats.py`) do thin out: 3.30 / 3.70 / 4.25 notes per beat, chord share .10 / .14 / .19,
mean fret 1.9 / 3.5 / 5.8 for beg / int / adv.

## Recovering guitar idiom: batch distribution matching

Diagnosis of the v2 idiom drift (per-feature histogram distance to GAPS, rw_fast vs Stage 1): mean fret .18 → .34
(collapse to open position), chord share .58, density .39, bass share .26. R_idiom (rule check) sits at .97 and the
[p10, p90] band reward R_style scores a simulated collapse .96 vs real tabs .91: per-sample rewards cannot see a
*distribution* collapse, because every individual sample is plausible.

`--style_match w` (`p2g/rewards/style.py: match_rewards`) is a non-parametric GAIL-style discriminator: for each of
the 7 idiom features, a sample gets r = min(1, p_GAPS(bin) / p_batch(bin)), averaged over features. The batch mean
of r equals the histogram overlap with real tabs (1 − idiom distance), so samples in over-crowded bins are pushed
toward under-used ones. No learned critic, no extra model; applied to unconditioned T1 samples.
`--style_level` additionally matches T2 samples against GAPS tabs of the requested difficulty level.

| Run (800 steps) | MA | CA | CC | base | Worst MA | Div. | Idiom dist | mean-fret / density / chord / bass dist | CSR T2 | Mono |
|---|---|---|---|---|---|---|---|---|---|---|
| Stage 1 (s1_simp_pz) | .775 | .282 | .763 | .794 | -- | -- | .281 | -- | -- | -- |
| rw_fast (v2) | **.902** | **.595** | .898 | **.898** | **.835** | .410 | .367 | .34 / .39 / .58 / .26 | **.769** | **.84** |
| β .03 (stronger KL) | .872 | .505 | .869 | .878 | .795 | .500 | .292 | .19 / .34 / .53 / .09 | .722 | .80 |
| + style match .5 | .884 | .580 | **.904** | .886 | .806 | .593 | .172 | .13 / .24 / .21 / .11 | .748 | **.84** |
| + style match 1.0 | .866 | .555 | .897 | .875 | .781 | **.629** | **.151** | .10 / .21 / .19 / .08 | .761 | **.84** |

Distribution matching halves the idiom distance (.367 → .172, below Stage 1's .281 and v1's .30) and raises
diversity (.41 → .59, v1 .52), for −.018 MA / −.015 CA; a stronger KL buys less idiom at a larger content cost.

## Is each pipeline part needed? (ablations of the v2 recipe)

All rows: 800 GRPO steps, v2-fast recipe, one component removed (`scripts/queues/abl_lab*.sh`), POP909-CL test.

| Variant | MA | CA | CC | base | Worst MA | Div. | Idiom dist | CSR T2 | Mono T2 | D beg/int/adv |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 (rw_fast) | .902 | .595 | .898 | .898 | .835 | .410 | .367 | .769 | .844 | .40 / .65 / 1.00 |
| − task rewards (R_diff, R_hand) | .920 | .667 | .929 | .914 | .869 | .385 | .364 | .377 | .156 | .50 / .55 / .58 |
| − T1b/T1c context tasks | .911 | .598 | .900 | .899 | .850 | .402 | .371 | .791 | .859 | .39 / .65 / 1.02 |
| − Stage-1 simplify/pianoize aug (from s1_noaug) | .802 | .564 | .857 | .850 | .732 | .431 | .397 | .345 | .039 | 1.10 / 1.12 / 1.13 |
| minimal reward (strict mel F1 + chord recog. + play) | .914 | .596 | .881 | .879 | .853 | .441 | .330 | .785 | .852 | .40 / .63 / 1.02 |
| − KL (β 0) | .929 | .648 | .914 | .906 | .883 | .283 | .430 | .820 | .874 | .39 / .66 / 1.00 |
| G 4 × 64 prompts (same compute) | .906 | .579 | .891 | .894 | .843 | .419 | .356 | .753 | .823 | .40 / .63 / 1.01 |

Reading — what is load-bearing and what can go:
- **Stage-1 simplify + pianoize augmentation: essential.** Without it RL cannot discover the condition tokens at
  all (monotonicity .04, all levels D ≈ 1.1, high on the neck at mean fret 7.5) and MA drops .10. RL sharpens
  behaviour Stage 1 can already sample; it does not create it.
- **Task reward R_diff: essential** for difficulty control (CSR .77 → .38). It costs content (CA .667 → .595): the
  difficulty constraint and chord completeness pull against each other, as expected.
- **R_hand and the T3 task: redundant.** CSR(T3) is 1.000 for every system with grammar-constrained decoding,
  including Stage 1 without RL (B4): the hand-profile constraints are already enforced by the decoder mask.
- **T1b/T1c context (continuity, repetition consistency) and the cache: removable** (all metrics ±.02, slightly
  better without). They add a cache and two prompt formats for no measurable gain.
- **Reward terms: a 3-term reward is enough.** Strict melody F1 + chord recognisability + playability matches the
  6-term v2 reward on MA/CA/CSR and is more idiomatic (.330 vs .367); only CC drops .017. R_tex, R_idiom, the
  role-weighted R_harm and DTW alignment are not needed once the two content terms are recognition-based.
- **KL: trades content for texture.** β 0 gives the best content (.929/.648) and CSR, but the lowest diversity
  (.28) and worst idiom (.43). Tested again below together with style matching, which targets the same failure.
- **Group size 8 vs 4 at equal compute: 8 slightly better** (CA +.016, CSR +.016); kept.

Simplified final pipeline under test (`scripts/queues/fin_*.sh`, 1500 steps, eval at 800 and best):
Stage 1 (simplify + pianoize aug) → GRPO without T1b/T1c context (T3 still sampled; R_hand is redundant but harmless), reward = strict mel F1 + chord recognisability + play
(+ R_diff on T2) + batch style matching (per difficulty level on T2), β .01 vs β 0; and the unsimplified v2
reward + per-level style matching as the control.

## Final system: simpler and better

Result of the ablations above: one 1500-step run each (`scripts/queues/fin_*.sh`), best-on-dev checkpoint,
POP909-CL test (400 × G 8), GAPS test for the last column.

| System | MA | CA | CC | Worst MA | CSR T2 (beg/int/adv) | Mono | Div. | Idiom dist | notes/beat beg→adv | GAPS MA / CA |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (v1, spec) | .824 | .406 | .844 | .742 | .682 | .77 | .524 | .298 | -- | .967 / .434 |
| Ours-v2 (6-term reward, ctx, β .01) | .918 | .646 | .920 | .861 | .812 (.93/.58/.92) | .88 | .396 | .375 | 2.71 → 2.82 | .975 / .528 |
| v2 reward + style match/level (control) | .889 | .640 | **.928** | .814 | .772 (.89/.53/.90) | .85 | .595 | .176 | -- | -- |
| Simple, β .01 | .902 | .658 | .913 | .830 | .795 (.92/.56/.90) | .87 | **.602** | **.164** | 2.78 → 3.31 | -- |
| **Final: simple, β 0** | **.931** | **.706** | .925 | **.880** | **.856** (.93/.70/.93) | **.90** | .504 | .174 | 2.90 → 3.43 | .969 / **.583** |
| Final + best-of-4 | .944 | .726 | .946 | .907 | .951 (.97/.90/.99) | .93 | .476 | .185 | -- | -- |
| GAPS real tabs | -- | -- | -- | -- | -- | -- | -- | 0 | 3.30 → 4.25 | 1.0 / .99 |

Final pipeline: **Stage 1** (self-supervised reconstruction on GAPS + simplify/pianoize augmentation and hindsight
conditions) → **GRPO** on T1 (no conditions) / T2 (difficulty) / T3 (hand, kept only because it is free) with
reward = strict melody F1 + chord recognisability + playability (+ R_diff on T2) + batch style matching against
GAPS histograms (per difficulty level on T2); **no KL and no reference model**, no context cache, no R_tex /
R_idiom / alignment DP / role weights.

Reading:
- **Simplification costs nothing.** With the same β, the 3-term reward without context tasks (Simple β .01) is at
  least as good as the full v2 reward (control) on MA/CA/CSR/idiom; CC −.015.
- **Style matching replaces KL.** In v2, dropping KL bought content at the cost of diversity (.28) and idiom
  (.43). With the batch distribution reward the policy cannot collapse to one texture anyway, so β 0 keeps
  idiom at .174 and diversity at .50 while giving the best content (CA .706, +.06 over Ours-v2) and condition
  following (CSR .856, mono .90). This also removes the reference model (half the GRPO memory).
- **Beginner versions now thin out like human ones.** Per-level matching makes density rise with level
  (2.90 / 3.19 / 3.43 notes per beat; GAPS 3.30 / 3.70 / 4.25); density ordering under the independent check
  goes .59 → .74, finger count .84 → .89, hand movement .79 → .84.
- `base` (our composite of the 6 v1 terms, incl. R_tex / R_idiom) drops .911 → .887 because those terms are no
  longer optimised; the ablations show they do not track any behaviour we can measure independently.
- Remaining gaps: "int" is still the hardest level (.70 without reranking); outputs are still ≈ 20 % sparser than
  real tabs; all metrics are automatic, no listening/playing test yet (audio can be rendered, see below).

## Whole songs, melody fidelity against humans, melody lock

(Sections 1–4 use the previous default `fin_simple_nokl`; "Round 3" below repeats the key numbers for the new one.)

### 1. How much of the gap is the piano extractor? (`scripts/oracle_content.py`, 200 test segments × G 4)

All MA numbers above are measured against **E's own melody** (the sustain-aware skyline of the piano). Here the
final model gets human annotations as input instead, and every output is scored against both E and the human
POP909 MELODY track / expert chord labels (`results/oracle_content*.json`).

| Model input (melody / chords) | input melody F1 vs human | MA vs E | **MA vs human** | CA vs E | **CA vs human** | + melody lock: MA vs human / CA vs human |
|---|---|---|---|---|---|---|
| E: skyline / E chords (the system) | .655 | .942 | .630 | .685 | .665 | .636 / .673 |
| learned melody / E chords | .731 | .579 | .653 | .609 | .592 | .673 / .585 |
| human melody / E chords | 1 | .611 | .854 | .642 | .602 | .890 / .600 |
| skyline / human chords | .655 | .940 | .628 | .644 | .720 | .635 / .719 |
| human / human (oracle extractor) | 1 | .613 | .859 | .602 | .644 | .891 / .644 |

PR = 1.0 everywhere. E vs human on these segments: melody F1 .655, chord root .922, full chord .788.

- **The real melody fidelity is ≈ .63, not .93.** The model follows whatever melody it is given (≈ .86–.89 of it,
  given a perfect melody), so the end-to-end error is dominated by the skyline picking accompaniment notes above
  the tune. Better chords help little (+.05 CA with expert labels).
- **A learned extractor helps the extractor, not yet the arrangement.** `p2g/melody_model.py` (4-layer
  Transformer over note features, trained on POP909 train MELODY tracks) raises note-level melody F1 on POP909 test
  windows from **.589 (skyline) to .783** (`results/melody_extractor.json`), but end-to-end MA vs human only
  .630 → .653 (.673 with lock) and CA drops ≈ .07. The same CA drop appears with the human melody: Stage 1 only
  ever saw melodies that are the top voice (E on a guitar tab is a skyline), so an inner-voice melody squeezes the
  accompaniment. Section 4 tests a Stage-1 fix for this; the skyline stays the default, `--melody_ckpt` is optional.

### 2. Melody lock (decoding constraint, `--lock`)

Every melody onset of the input must be played with the right pitch class (`p2g/generate.py`, relaxed only when
no legal fingering exists). Final system, POP909 test 400 × G 8 (`results/fin_lock.json`):

| | MA | worst MA | CA | CC | CSR T2 (beg/int/adv) | mono | notes/beat beg→adv | div. | idiom |
|---|---|---|---|---|---|---|---|---|---|
| Final | .931 | .880 | .706 | .925 | .856 (.93/.70/.93) | .90 | 2.92 → 3.49 | .504 | .174 |
| Final + lock | **.950** | **.910** | .703 | **.940** | .818 (.88/.65/.93) | .87 | 3.04 → 3.68 | .509 | **.161** |

Lock removes dropped melody notes at no CA cost, but beginner versions can no longer thin out the melody, so
difficulty following drops a little. Use it when melody completeness matters more than the level.

### 3. Whole songs and seams (`scripts/join_eval.py`, 40 POP909 test songs, 886 segments, G 4)

The model sees 4 bars; a song is arranged segment by segment and stitched. Seam metrics on the Viterbi hand
path of the stitched tab: mean hand movement (mm) and share of ≥ 5-fret jumps across a seam vs inside segments,
and melody octave leaps (output interval differs from the piano interval by ≥ 9 semitones). Reference: real
GAPS test pieces stitched from consecutive windows (`results/join_eval*.json`).

| Seam handling | MA | CA | move mm seam / inside | ≥5-fret jumps seam / inside | octave leaps seam / inside |
|---|---|---|---|---|---|
| independent segments | **.920** | **.710** | 17.7 / 12.7 (×1.39) | 1.28 % / .61 % | .332 / .193 |
| + capo fixed to the first segment | .919 | .706 | 18.1 / 12.9 | 1.63 % / .65 % | .362 / .195 |
| + hand-continuity term in selection (`join`) | .912 | .704 | 16.1 / 12.4 | 1.44 % / .53 % | .322 / .202 |
| + melody-octave term (`oct`) | .916 | .698 | 20.7 / 13.0 | 2.15 % / .61 % | .268 / .192 |
| join + oct | .911 | .708 | 17.5 / 12.5 | 1.30 % / .54 % | .258 / .203 |
| previous bar of tab as context (`ctx`) | .915 | .706 | 14.4 / 12.1 | .81 % / .47 % | .316 / .197 |
| ctx + join | .913 | .709 | 14.6 / 11.4 | 1.14 % / .37 % | .322 / .205 |
| ctx + oct | .914 | .704 | 15.1 / 11.9 | .86 % / .40 % | .265 / .197 |
| **ctx + join + oct (CLI default)** | .910 | .701 | **12.8 / 11.6 (×1.10)** | **.59 %** / .45 % | **.251** / .205 |
| GAPS real tabs (reference) | -- | -- | 17.3 / 16.0 (×1.08) | 1.83 % / 1.49 % | -- |

- Independently generated segments are measurably worse at seams (hand movement ×1.39, twice the big jumps,
  +.14 octave leaps); the capo is never the problem (0 capo changes in every mode: the model plays POP909 at capo 0).
- Conditioning on the previous bar (the Stage-1 T1b `<ctx>` format, even though the final GRPO run did not train
  on it) fixes most of the hand problem; the hand and octave selection terms fix the rest. With all three, seams
  are as smooth relative to the inside as in real tabs, for −.010 MA / −.009 CA.
- Octave leaps inside segments (.19–.20) are partly measurement noise: the output melody is itself a skyline.

### 4. Decoupling melody from texture density (Stage-1 melody thinning)

**Why the CA drop in section 1.** `scripts/diag_melody_input.py` on the final model: when the input melody is the
human or learned one instead of the skyline, the output still puts the given melody on top (.96–.99 of top notes
match it), but it plays **fewer notes** (3.29 → 2.81 notes/beat with the human melody, 2.68 with the learned one).
In Stage 1 the content melody is always the skyline of the target tab, so "melody notes per beat" doubled as a
density cue: a sparser (true) melody means a sparser arrangement, and chord recognition suffers.

**Fix.** `--p_tmel 0.5` in Stage 1 (`p2g/data.py: thin_melody`): with prob. .5 the content melody of a training
window is thinned (keep on-beat or ≥ 1-beat notes with p .95, others with p .6) while the target tab stays dense.
Fine-tuned from `s1_simp_pz` for 4000 steps (`runs/s1_tmel`); with the human melody as input Stage 1 alone already
plays 13 % more notes (2.16 → 2.45 notes/beat). GRPO then uses the final recipe plus `--p_lmel 0.5`: half of the
prompts carry the learned extractor's melody (`scripts/precompute_lmel.py`), so RL also sees non-skyline melodies.
Control: the same GRPO from the original Stage 1 (`fin_lmel_s`). Queues: `scripts/queues/x_tmel_s.sh`,
`x_lmel_s.sh`.

Standard suite (POP909 test 400 × G 8; MA/CA vs E as in all earlier tables):

| | MA | worst MA | CA | CC | CSR T2 | mono | notes/beat beg / int / adv | div. | idiom |
|---|---|---|---|---|---|---|---|---|---|
| Final (`fin_simple_nokl`) | .931 | .880 | .706 | .925 | .856 | .90 | 2.92 / 3.22 / 3.49 | .504 | .174 |
| + learned-melody prompts in GRPO (`fin_lmel_s`) | **.935** | **.885** | .706 | .925 | .855 | .89 | 2.91 / 3.27 / 3.43 | .505 | .176 |
| + Stage-1 melody thinning (`fin_tmel_s`) | .913 | .856 | **.734** | **.939** | .855 | .90 | 3.11 / 3.40 / 3.63 | **.556** | **.174** |
| GAPS real tabs (reference) | | | | | | | 3.30 / 3.70 / 4.25 | | |

Against human annotations (section-1 protocol, 200 segments × G 4; MA / CA vs human, notes/beat):

| Model ↓ / input melody → | skyline (E) | learned (L) | human (H) |
|---|---|---|---|
| Final | .630 / .666 / 3.27 | .654 / .596 / 2.71 | .859 / .648 / 2.82 |
| `fin_lmel_s` | **.633** / .671 / 3.27 | **.672** / .596 / 2.68 | **.893** / .662 / 2.75 |
| `fin_tmel_s` | .620 / **.686** / 3.54 | .654 / **.659** / 3.16 | .864 / **.710** / 3.16 |

- **The density coupling was the cause, and Stage-1 thinning removes most of it.** With a non-skyline melody CA vs
  human rises by .06 (L .596 → .659, H .648 → .710), and outputs for a non-skyline melody are about as dense as the
  final model's outputs for the skyline (3.16 vs 3.27 notes/beat). Learned-melody
  prompts in GRPO alone do not do this (CA unchanged); they only make the model follow a given melody more
  closely (MA vs human +.03 with the human melody). So the CA gain comes from Stage 1, not from RL.
- **Side effects of `fin_tmel_s`:** denser outputs everywhere, closer to real tabs (10 % sparser than GAPS on
  average instead of 14 %), +.028 CA and +.05 diversity on the standard suite, for −.018 MA vs E.
- **End to end the extractor is now the limit.** Best learned-extractor pipeline (`fin_tmel_s` + `--melody_ckpt`):
  MA vs human .654, CA vs human .659, vs .630 / .666 for the default; the remaining gap to a perfect melody
  (.86–.89) is the extractor's own melody F1 (.731 vs human). The default stays the final system;
  `p2g_tmel_s.pt` (release v1.0) is the better choice when chords and fuller texture matter more than the last
  .02 of strict MA, especially together with `--melody_ckpt`.
- **Reward hacking found on the way.** A first run (`fin_tmel`, `results/fin_tmel.json`) used a "cover" melody F1
  whose precision only counted output top notes at source-melody onsets (`mel_cover`, kept in
  `p2g/rewards/total.py` for reference). RL immediately filled the gaps between melody notes with higher filler
  notes: 4.6 notes/beat, CA .756 but strict MA .646. The strict F1 (every top-voice onset counts) is required.
- The learned extractor cannot label GAPS tabs (it returns ≈ 8 % as many melody notes as the skyline; it is
  trained on piano textures), which is why the Stage-1 augmentation is rule-based thinning rather than extractor melodies.

## Round 3: longer GRPO, a better melody extractor, sampling temperature

Everything below starts from the two models of the previous sections and changes one thing at a time. Queues:
`scripts/queues/x_long_nokl.sh`, `x_long_tmel.sh`, `x_long_decay.sh`, `x_melext2.sh`, `x_melext3.sh`,
`x_lab2_next.sh`, `x_mx3_e2e.sh`, `x_nokl3k_final.sh`, `x_seam.sh`, `x_seam2.sh`.

### 1. Longer GRPO (+1500 steps) and the late collapse

Both final models were still improving on dev at step 1500, so each was continued for 1500 more steps with the
same recipe (fresh AdamW, constant lr 5e-6, best-on-dev checkpoint). `fin_nokl3k` continues `fin_simple_nokl`;
`fin_tmel_s3k` continues `fin_tmel_s`; `fin_tmel_s3k_d` is the same continuation with linear lr decay to 0
(`--lr_decay`).

Dev curve (POP909 dev, T1; MA / CA at each eval, steps counted from the start of the continuation; bold = the
checkpoint kept, chosen by the dev score over T1 + condition tasks, not by T1 alone):

| step | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1500 |
|---|---|---|---|---|---|---|---|---|
| `fin_nokl3k` | .936 / .725 | .940 / .722 | .941 / .738 | .949 / .745 | .952 / .765 | .950 / .757 | **.949 / .757** | .953 / .743 |
| `fin_tmel_s3k` | .923 / .750 | .927 / .761 | **.928 / .774** | .930 / .790 | .932 / .795 | .824 / .629 | .622 / .487 | .711 / .572 |
| `fin_tmel_s3k_d` (lr decay) | .918 / .748 | .918 / .763 | **.928 / .780** | .923 / .767 | .913 / .741 | .691 / .485 | .579 / .381 | .576 / .387 |

Standard suite (POP909 test 400 × G 8, best-on-dev checkpoints):

| | MA | worst MA | CA | CC | CSR T2 (int) | mono | notes/beat beg / int / adv | div. | idiom |
|---|---|---|---|---|---|---|---|---|---|
| `fin_simple_nokl` (previous default) | .931 | .880 | .706 | .925 | .856 (.703) | .90 | 2.92 / 3.22 / 3.49 | .504 | .174 |
| **`fin_nokl3k` (new default)** | **.949** | **.910** | .765 | .945 | **.870 (.749)** | **.91** | 3.16 / 3.34 / 3.48 | .459 | **.170** |
| `fin_tmel_s` | .913 | .856 | .734 | .939 | .855 (.698) | .90 | 3.11 / 3.40 / 3.63 | **.556** | .174 |
| `fin_tmel_s3k` | .926 | .879 | .768 | .946 | .862 (.740) | .91 | 3.51 / 3.69 / 3.83 | .521 | .194 |
| `fin_tmel_s3k_d` | .924 | .878 | **.773** | **.950** | .863 (.736) | .91 | 3.46 / 3.72 / 3.92 | .524 | .203 |
| GAPS real tabs (reference) | | | | | | | 3.30 / 3.70 / 4.25 | | |

- **Longer training helps everything except diversity.** `fin_nokl3k` gains +.018 MA, +.059 CA, +.014 CSR and
  +.046 on the weakest level (int), with idiom distance unchanged; beg / int outputs are 4–8 % denser (now ≈ 11 %
  sparser than GAPS on average instead of 14 %). Diversity drops .504 → .459. It replaces `fin_simple_nokl` as the default.
- **The melody-thinning models collapse late; lr decay does not prevent it.** Both `fin_tmel_s` continuations
  fall apart ≈ 1000–1200 steps into the continuation (dev MA .93 → .58–.62); with lr decay the collapse comes at
  about the same step even though the lr is already down to a third, so it is not an lr-size effect.
  `fin_nokl3k`, trained without melody thinning and without learned-melody prompts, does not collapse over the
  same horizon. Best-on-dev checkpointing makes the collapse harmless for the released models (kept steps
  600 and 600, before the decline), but long GRPO runs on the tmel recipe need early stopping.
- **The monitored KL is not a collapse detector.** The k3 estimate of KL to the start policy exploded in all
  three runs (10⁹ in `fin_nokl3k`, which did not collapse; 10¹⁴–10¹⁹ in the tmel runs), dominated by a few
  tokens with extreme log-ratios. The dev metrics and a rising clip fraction (.001 → .01) were the signals that
  mattered.
- `fin_tmel_s3k_d` and `fin_tmel_s3k` are equivalent within noise; `fin_tmel_s3k_d` is released as
  `p2g_tmel_s3k.pt` (best CA / CC, densest, closest to GAPS for int/adv).

### 2. Melody extractor v2 / v3 (`p2g/melody_model.py`, `scripts/train_melody.py`)

v1 (section "Whole songs" 1) is a 4-layer d 256 Transformer note classifier trained on stride-4 windows. Tried:
stride-1 windows (4× data), a larger net (d 384, 6 layers), local-context features (`--feat 2`: highest / lowest
pitch within ±1 beat, interval to the top note of the previous / next onset, octave doubling), stronger
regularisation, and Viterbi decoding with a leap penalty (`--lams`; per chosen note logit(p) − logit(thr), minus
λ·|interval|/12 between consecutive chosen notes; thr and λ chosen on dev).

| Extractor | features | size / data | test note F1 (P / R) | dev F1 | thr / λ |
|---|---|---|---|---|---|
| skyline (E) | | | .589 (.485 / .749) | | |
| v1 `melody_ext` | 1 | d256 L4, stride 4 | .783 (.766 / .802) | .789 | .4 / – |
| `melody_ext2_f1` | 1 | d384 L6, stride 1 | **.809** (.799 / .819) | .822 | .3 / .5 |
| `melody_ext2` | 2 | d384 L6, stride 1 | .799 (.806 / .792) | .817 | .3 / 2.0 |
| `melody_ext3` | 2 | + dropout .3, wd .05 | .801 (.815 / .789) | **.825** | .3 / 1.0 |

- The +.02–.03 F1 comes from more windows and a larger net. The hand-made local features and the leap-penalty
  decoding add nothing measurable (−.01 to +.00); the Transformer already sees the whole window.
- `melody_ext3` (best on dev, released as `p2g_melody_ext3.pt`) agrees with the human melody on the
  oracle-content segments at .758 (v1 .731).

### 3. End to end against human annotations (section-1 protocol, 200 segments × G 4)

MA / CA vs human, notes/beat; L = learned extractor melody (v1 or v3):

| Model | skyline (E) | L v1 | L v3 | human (H) |
|---|---|---|---|---|
| `fin_simple_nokl` | .630 / .666 / 3.27 | .654 / .596 / 2.71 | .672 / .582 / 2.58 | .859 / .648 / 2.82 |
| `fin_nokl3k` | **.638** / .708 / 3.53 | .666 / .627 / 2.89 | **.689** / .625 / 2.71 | **.884** / .707 / 2.96 |
| `fin_tmel_s` | .621 / .676 / 3.55 | .654 / .659 / 3.16 | .672 / .656 / 3.04 | .863 / .720 / 3.16 |
| `fin_tmel_s3k_d` | .629 / **.717** / 3.93 | .665 / **.692** / 3.42 | .684 / **.684** / 3.30 | .877 / **.756** / 3.45 |

(The E / H columns are re-sampled in every run; differences ≤ .005 between repeated runs are noise.)

- Longer training moves every cell up: vs the previous default, `fin_nokl3k` gains +.008–.025 MA and +.03–.06 CA
  vs human for every input.
- The better extractor converts into end-to-end melody (+.018–.023 MA vs human over v1), but not into chords:
  the non-thinning models still play sparser for a non-skyline melody (2.71 notes/beat), so their CA drops by
  .08 when the learned melody is used. Melody thinning (`fin_tmel_s3k_d`) keeps CA at .684–.692.
- **Best end-to-end pipeline:** `p2g_tmel_s3k.pt` + `--melody_ckpt` v3: MA / CA vs human .684 / .684 (previous
  default .630 / .666). For a single default without the extractor, `fin_nokl3k` (.638 / .708).

### 4. Sampling temperature (`--temperature`, no retraining)

| | MA | worst MA | CA | CSR T2 (int) | div. |
|---|---|---|---|---|---|
| `fin_simple_nokl` T 1.0 | .931 | .880 | .706 | **.856 (.703)** | **.504** |
| T 0.85 | .936 | .892 | .706 | .836 (.676) | .465 |
| T 0.7 | .936 | .896 | .707 | .836 (.677) | .415 |
| `fin_tmel_s` T 1.0 | .913 | .856 | .734 | **.855 (.698)** | **.556** |
| T 0.85 | .919 | .869 | .741 | .845 (.688) | .513 |
| T 0.7 | .921 | .874 | .740 | .842 (.688) | .470 |

Lower temperature buys +.005–.008 MA and better worst-case MA, but loses difficulty following (−.01–.02 CSR,
the int level gets worse, not better) and diversity. T 1.0 stays. The int-level weakness is a bias of the policy,
not sampling noise.

### 5. New default: reranking and whole songs (`scripts/queues/x_nokl3k_final.sh`)

Best-of-4 reranking (rule-based total reward), POP909 test 400 × G 8:

| | MA | worst MA | CA | CC | CSR T2 beg / int / adv | mono | div. | idiom |
|---|---|---|---|---|---|---|---|---|
| `fin_simple_nokl` + rerank 4 | .944 | .907 | .726 | .946 | .951 (.97 / .90 / .99) | .93 | **.476** | .185 |
| **`fin_nokl3k` + rerank 4** | **.957** | **.930** | **.779** | **.962** | **.967 (.98 / .93 / .99)** | **.94** | .430 | **.174** |

Whole songs (40 POP909 test songs, 886 segments, G 4; protocol of "Whole songs" section 3):

| Model, seam handling | MA | CA | move mm seam / inside | ≥5-fret jumps seam / inside | octave leaps seam / inside |
|---|---|---|---|---|---|
| `fin_simple_nokl`, independent | .920 | .710 | 17.7 / 12.7 (×1.39) | 1.28 % / .61 % | .332 / .193 |
| `fin_simple_nokl`, ctx + join + oct | .910 | .701 | 12.8 / 11.6 (×1.10) | .59 % / .45 % | .251 / .205 |
| `fin_nokl3k`, independent | **.931** | **.759** | 20.3 / 12.0 (×1.69) | 3.12 % / .78 % | .453 / .233 |
| `fin_nokl3k`, ctx + join + oct (CLI default) | .926 | .751 | 13.5 / 9.7 (×1.39) | 1.77 % / .30 % | .300 / .242 |
| GAPS real tabs (reference) | -- | -- | 17.3 / 16.0 (×1.08) | 1.83 % / 1.49 % | -- |

- Per-segment gains carry over to whole songs (+.016 MA, +.050 CA with the default seam handling).
- **Seams got worse with longer training.** Inside segments the hand moves less (9.7 vs 11.6 mm), but seams do
  not improve with it: relative to the inside, seam movement is ×1.39 instead of ×1.10 and octave leaps at seams
  rise .251 → .300. The seam tools still remove most of the independent-segment penalty (×1.69 → ×1.39), and
  absolute seam movement and big-jump rate stay within the GAPS range, but the model trained without context
  tasks (`--no_ctx`) for 2900 steps follows the `<ctx>` prompt less. Open: GRPO with a share of `<ctx>`
  prompts, or stronger `join_w` / `oct_w` at selection time.

### 6. Fixing the seams: selection weights vs context tasks in GRPO (`x_seam.sh`, `x_seam2.sh`; RTX 4090)

Two routes: (a) stronger seam terms at candidate selection, no training; (b) continue `fin_nokl3k` with GRPO
and the T1b/T1c context tasks switched back on (no `--no_ctx`: 70 % of T1 prompts carry the previous segment's
last tab bar, rewarded by `R_cont` = hand continuity − octave-leap penalty, weight `w_cont` .3), 800 steps,
`--micro 16` (24 GB). `fin_ctx_w1` is the same with `w_cont` 1.0.

Whole songs (40 POP909 test songs, G 4 unless noted):

| Model, selection | MA | CA | move mm seam / inside | ≥5-fret jumps seam / inside | octave leaps seam / inside |
|---|---|---|---|---|---|
| `fin_nokl3k`, ctx + join + oct (join_w 1, oct_w .5) | .925 | .746 | 13.3 / 9.9 (×1.34) | .96 % / .35 % | .307 / .244 |
| `fin_nokl3k`, oct_w 1 | .926 | .752 | 14.7 / 9.9 (×1.49) | 1.44 % / .31 % | .299 / .244 |
| `fin_nokl3k`, join_w 2, oct_w 1 | .924 | .749 | 13.0 / 9.7 (×1.34) | 1.39 % / .30 % | .293 / .244 |
| `fin_nokl3k`, join_w 2, oct_w 1, G 8 | .929 | .757 | **12.6** / 9.8 (×1.29) | .88 % / .32 % | **.271** / .235 |
| **`fin_ctx`, ctx + join + oct (default)** | **.931** | **.758** | 13.4 / 9.7 (×1.38) | **.76 %** / .20 % | .285 / .241 |
| `fin_ctx`, join_w 2, oct_w 1 | .926 | .760 | 13.0 / 9.7 (×1.35) | .75 % / .26 % | .282 / .244 |
| `fin_ctx_w1`, ctx + join + oct | .933 | .755 | 15.1 / 10.2 (×1.48) | 1.32 % / .36 % | .290 / .234 |
| `fin_simple_nokl`, ctx + join + oct (previous) | .910 | .701 | 12.8 / 11.6 (×1.10) | .59 % / .45 % | .251 / .205 |
| GAPS real tabs | -- | -- | 17.3 / 16.0 (×1.08) | 1.83 % / 1.49 % | -- |

(The first row repeats the section-5 setting on a different machine: ×1.34 / .307 vs ×1.39 / .300, the run-to-run noise.)

Standard suite (POP909 test 400 × G 8):

| | MA | worst MA | CA | CC | CSR T2 (int) | mono | notes/beat beg / int / adv | div. | idiom |
|---|---|---|---|---|---|---|---|---|---|
| `fin_nokl3k` | .949 | .910 | .765 | .945 | .870 (.749) | .91 | 3.16 / 3.34 / 3.48 | .459 | .170 |
| **`fin_ctx` (new default)** | .949 | .906 | **.776** | **.949** | .880 (.764) | .91 | 3.19 / 3.36 / 3.55 | **.481** | **.162** |
| `fin_ctx_w1` | **.951** | **.912** | .764 | .946 | **.890 (.785)** | **.92** | 3.14 / 3.28 / 3.42 | .473 | .177 |

- **Selection weights barely matter; more candidates do.** Doubling `join_w` / `oct_w` moves seam metrics by
  less than the run-to-run noise; G 8 instead of 4 is the only selection change that helps (octave leaps at seams
  .307 → .271, MA / CA +.004 / +.011), at twice the generation cost.
- **Context tasks in GRPO help the model more than the seams.** `fin_ctx` (kept step 400) improves CA (+.011),
  CSR (+.010; int +.015), diversity (+.022) and idiom distance, and halves big hand jumps at seams
  (1.77 % / .96 % → .76 %), but the seam/inside movement ratio and seam octave leaps change little. `R_cont`
  itself hardly moves during training (.70 → .72 with `w_cont` .3; flat at .71 with `w_cont` 1.0, whose
  kept checkpoint is step 200 and whose seams are no better): the group-relative advantage sees little seam
  variation within a group of 8 samples that share the same context.
- **The remaining "seam regression" is mostly a smoother inside.** Absolute seam movement (13.4 mm) and big
  jumps at seams (.76 %) are below real tabs (17.3 mm, 1.83 %); the ratio is high because inside-segment
  movement fell to 9.7 mm (GAPS 16.0). The one real leftover is melody octave leaps at seams (.285 vs .251
  for the previous default).
- Late degradation shows up here too: dev MA .952 → .931 (`fin_ctx`) and .955 → .889 (`fin_ctx_w1`) at step
  800 of the continuation, with clip fraction rising. ≈ 2900–3300 GRPO steps in total is the useful limit of
  this recipe without a KL anchor.
- `fin_ctx` becomes the default (`scripts/arrange.py`, release `p2g_final_ctx.pt`): equal MA, better chords,
  difficulty following, diversity, idiom and whole-song numbers than `fin_nokl3k`.

## Round 4: is every reward term useful, and which GRPO settings matter? (short runs first)

All runs: 300 GRPO steps from Stage 1 (`s1_simp_pz`), no context tasks, POP909 test, G 1 (`--parts base,cond`).
Seed spread (`ab_full` seed 0 vs 1): ≤ .003 on MA / CA, up to .07 on adv CSR — smaller differences are not results.
Queues: `x_abl3.sh`, `x_explore1*.sh`, `x_confirm1.sh`, `x_p2a.sh`, `x_p2b.sh`. Training logs now carry per-term
signal diagnostics (share of zero-variance groups, saturation, correlation with the total), evals carry shortcut
probes (`mel_P`, `mono_frac`, …), and `scripts/reward_probe.py` scores hand-made degenerate outputs with the reward.

### 1. Reward ablations (one term removed or one heuristic swapped)

| run | MA | CA | div | idiom dist | mel_P | CSR beg / int / adv |
|---|---|---|---|---|---|---|
| Stage 1, no RL | .773 | .281 | .620 | .281 | .745 | .52 / .35 / .63 |
| full recipe (2 seeds) | .887 / .889 | .486 / .487 | .62 | .17 | .87 | .84 / .48 / .67 · .81 / .47 / .74 |
| − R_mel | **.707** | .518 | .686 | .183 | .651 | .76 / .43 / .66 |
| − R_harm | .929 | **.300** | .628 | .195 | .919 | .89 / .46 / .84 |
| − R_diff | .895 | .510 | .605 | .179 | .875 | .73 / .42 / **.39** |
| − style matching | .905 | .489 | **.490** | **.293** | .887 | .83 / .44 / .77 |
| lenient melody F1 instead of strict | .836 | .476 | .645 | .164 | **.781** | .81 / .42 / .73 |
| other harmony heuristic instead of chord recognisability | .897 | **.434** | .647 | .175 | .874 | .86 / .45 / .74 |
| **− R_play (2 seeds)** | .894 / .896 | **.548 / .539** | .62 | .17–.19 | .88 | .78 / .48 / .68 · .79 / .44 / .68 |

Every term carries the behaviour it is meant to: without it that behaviour collapses (and the lenient melody F1 is
gamed through precision, as predicted). The exception is playability. **R_play is an effort cost that
anti-correlates with harmonic content** (each extra chord tone costs effort), so "easier is better" buys sparse,
melody-only texture: without it CA rises by .05 on both seeds at the same MA / mel_P / idiom distance, while the
outputs stay playable (grammar + gate; r_play .93 → .91, the real-tab level is .90). Turning it into a constraint
(hinge, effort below a threshold is free) helps only as far as the threshold is loose: at the p75 real-tab effort
(R .9) CA .490, at R .8 .501, weight .3 .517, removed .548. R_diff stays sparse (≈ 60 % of conditioned samples
saturated, 25 % of groups without variance), but removing it loses the adv condition.

### 2. Advantage estimators and GRPO hyper-parameters (around the base without R_play)

| change | MA | CA | div | idiom | CSR beg / int / adv | reading |
|---|---|---|---|---|---|---|
| base (z-score, lr 5e-6, style .5, G 8 × 32, T 1.0) | .894 | .548 | .617 | .186 | .78 / .48 / .68 | |
| rank advantages (2 seeds) | .892 / .893 | .557 / .550 | .61 | .18 | .77 / .47 / .66 | +.01 on top of no-R_play: not worth it (alone it gave +.03 with R_play) |
| RAFT (best sample only, with R_play) | .877 | .444 | .673 | .166 | .76 / .42 / .61 | too little signal per group |
| lr 1e-5 | **.910** | **.625** | .544 | .183 | .84 / .51 / .79 | moves faster; diversity pays |
| lr 3e-6 | .887 | .458 | .630 | .184 | .74 / .42 / .57 | slower |
| style weight .25 / 1.0 | .892 / .886 | .544 / .508 | .613 / .637 | .201 / .155 | | .5 is the balance |
| temperature 1.2 | .898 | .523 | .564 | .179 | .81 / .44 / .54 | worse (noisier rollouts, not more diverse outputs) |
| G 16 × 16 prompts (same compute) | .893 | .542 | .602 | .187 | .76 / .46 / .72 | no gain |

### 3. Best-of-N: does the reward keep tracking human-referenced quality? (`scripts/bon_scaling.py`, 200 segments × 32)

| model | N | proxy reward | MA vs human | CA vs human | coverage@N MA_h / CA_h |
|---|---|---|---|---|---|
| Stage 1 | 1 / 8 / 32 | .791 / .847 / .867 | .509 / .526 / .530 | .264 / .311 / .329 | .509 / .576 / .605 · .264 / .444 / .528 |
| 300-step RL (`ab_full`) | 1 / 8 / 32 | .856 / .899 / .915 | .606 / .619 / .621 | .442 / .490 / .510 | .606 / .650 / .665 · .442 / .628 / .704 |
| `fin_ctx` (default) | 1 / 8 / 32 | .896 / .921 / .930 | .637 / .643 / .645 | .711 / .729 / .737 | .637 / .656 / .664 · .711 / .803 / .834 |

- No over-optimisation up to N 32 (KL ≈ 2.5 nats from each model): the human-referenced metrics rise with the proxy
  for all three models (Gao et al. 2023 would show them turning down).
- RL adds behaviour rather than only re-weighting Stage 1: a single `fin_ctx` sample beats the best of 32 Stage-1
  samples on both MA and CA vs humans (contrary to the pass@k result of Yue et al. 2025 for LLM reasoning, at least
  up to k 32).
- MA vs human saturates at ≈ .66 even for coverage@32: the melody ceiling is on the input side (extractor), not in
  the policy.

### 4. Melody extractor context (`x_mel_ctx.sh`)

| window | test F1 | per-note melody accuracy |
|---|---|---|
| 4 bars | .803 | .916 |
| 8 bars | **.812** | **.920** |
| 16 bars | .788 | .906 |

Longer context helps a little up to 8 bars and then hurts; the gap to MIDI-BERT-Piano (97.1 %) is not context length.

### 5. Hand model (`scripts/fit_hand.py`)

Fitting travel cost, position prior, comfortable span and free hand speed on GAPS val: only the low-position prior
matters (string accuracy 55.9 % → 83.5 % as it goes 0 → .2); the physical terms move it by ≤ .6 pt. Test: fitted
81.35 % vs hand-set 81.15 %. Real players' string choice is a position habit; the physics act as feasibility
constraints — consistent with §1, where effort works better as a constraint than as a target.

A second seed of lr 1e-5 (300 steps) repeats the gain: MA .902, CA .634, div .535 (seed 0: .910 / .625 / .544).

### 6. Phase 3: long training with the Round-4 reward and a moving KL anchor (`x_p3.sh`)

3000 steps from Stage 1, context tasks on, no R_play, β .01 with the per-token log-ratio clipped at ±5 and the
reference reset to the policy every 200 steps (ProRL-style), dev-selected `best.pt`. Standard suite (POP909 test
400 × G 8), same table as "Round 3" §6:

| | MA | worst MA | CA | CC | CSR T2 (int) | mono | div. | idiom |
|---|---|---|---|---|---|---|---|---|
| `fin_ctx` (current default, ≈ 3.4k steps over two runs) | .949 | .906 | .776 | .949 | .880 (.764) | .91 | .481 | **.162** |
| `p3_lr5e6` (3000 steps) | .955 | .917 | .799 | .956 | .887 (.775) | .91 | **.498** | .176 |
| **`p3_lr1e5`** (3000 steps) | **.962** | **.924** | **.824** | **.964** | **.892** (.771) | .92 | .486 | .184 |

Dev curves (MA / CA every 200 steps) rise monotonically for both runs; no late degradation within 3000 steps
(every β-0 run so far degraded around this point). lr 1e-5 reaches the `fin_ctx` level by step ≈ 1000 and
plateaus from ≈ 2400 (dev score 1.364–1.367) while diversity keeps falling (.53 → .47 on dev); lr 5e-6 is still
rising at 3000 (dev CA .787 → .803 over the last 400 steps). The price of dropping R_play is a slightly larger
idiom distance (.162 → .18; mean fret 2.9–3.5 vs ≈ 3); playability stays at the real-tab level (r_play .89–.91 vs
.90).

Whole songs (`join_eval.py`, 40 songs, G 4, ctx + join + oct; table of "Whole songs" §3):

| | MA | CA | move mm seam / inside | ≥5-fret jumps seam / inside | octave leaps seam / inside |
|---|---|---|---|---|---|
| `fin_ctx` | .931 | .758 | 13.4 / 9.7 | .76 % / .20 % | .285 / .241 |
| `p3_lr5e6` | .938 | .793 | 17.1 / 14.7 | 1.03 % / 1.02 % | .250 / .198 |
| `p3_lr1e5` | **.943** | **.819** | 21.7 / 18.4 | 2.33 % / 1.80 % | **.236** / .188 |
| GAPS real tabs | -- | -- | 17.3 / 16.0 | 1.83 % / 1.49 % | -- |

End to end vs human (section-1 protocol, 200 segments × G 4; MA / CA vs human; L = extractor v3):

| | skyline (E) | L v3 | human (H) |
|---|---|---|---|
| `fin_ctx` | .637 / .716 | .688 / .623 | .885 / .716 |
| `p3_lr1e5` | .639 / **.739** | **.693 / .649** | **.902 / .772** |

- **With R_play the hand moved far less than real players** (13 mm vs 17 mm per change, under half their big
  jumps): the effort target made the model static, not just sparse. Without it, `p3_lr5e6` lands inside the
  real-tab range for movement and jumps; `p3_lr1e5` overshoots by ≈ 25 % — faster learning spends hand continuity.
- Gains hold end to end for every melody source, so they are not an artefact of evaluating against our own E.

### 7. 6000 steps, and a saturated selection score (`x_p3_eval.sh`, `x_p3_x2eval.sh`)

`p3_lr5e6` continued from step 3000 with the same recipe for 3000 more steps (`p3_lr5e6_x2`). Dev, every 200 steps:
MA .956 → .972, CA .791 → .880, CSR flat at .94–.98, diversity .506 → .465 — no degradation anywhere (every β-0
continuation so far degraded 800–1200 steps in). But the dev **selection score (base + CSR) is flat from +200 steps**
(1.358–1.373, noise), so `best.pt` landed at +1000. The end point dominates it on dev (CA +.051, MA +.007, CSR equal),
so it was taken by that dev rule; test confirms:

| | MA | worst MA | CA | CC | CSR T2 (int) | mono | div. | idiom | whole songs MA / CA | move mm seam / inside | ≥5-fret jumps seam / inside |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fin_ctx` (previous default) | .949 | .906 | .776 | .949 | .880 (.764) | .91 | **.481** | **.162** | .931 / .758 | 13.4 / 9.7 | .76 % / .20 % |
| `p3_lr5e6_x2` best.pt (+1000) | .964 | **.937** | .824 | .960 | .890 (.780) | .92 | .464 | .180 | .946 / .819 | 15.5 / 13.9 | .80 % / .76 % |
| **`p3_6k`** = end point (+3000) | **.967** | .935 | **.872** | **.968** | **.907 (.806)** | **.93** | .459 | .174 | **.953 / .857** | 14.4 / 14.7 | .90 % / 1.22 % |
| GAPS real tabs | | | | | | | | | | 17.3 / 16.0 | 1.83 % / 1.49 % |

- 6000 steps under the moving anchor keep improving chords (+.096 CA over `fin_ctx`, +.099 on whole songs) at the
  same melody precision, with seams as smooth as inside segments (×0.98) and hand movement within the human range.
- Costs: diversity −.02 and idiom distance +.012 vs `fin_ctx`; both drift slowly with steps.
- The selection score no longer sees the improvements (base saturates, CSR is near its ceiling): the next dev
  criterion should weight CA (or use a per-term Pareto rule).

### 8. What made long training stable: the anchor, not the reward change (`x_p3_attr.sh`)

Phase 3 changed two things at once against the Round-3 runs that collapsed (reward without R_play, and the moving KL
anchor). Single-factor control: the same 3000-step continuation from `p3_lr5e6/step3000.pt`, same reward and seed,
with β 0 and no reference reset (`p3_lr5e6_x2_b0`). Dev MA / CA (curves and training stats in
`results/p3_attr_curves.json`):

| continuation step | 400 | 800 | 1200 | 1400 | 1600 | 1800 | 2200 | 2600 | 3000 |
|---|---|---|---|---|---|---|---|---|---|
| anchor (`p3_lr5e6_x2`) | .959 / .820 | .965 / .835 | .966 / .828 | .970 / .845 | .968 / .846 | .969 / .863 | .966 / .862 | .971 / .874 | .972 / .880 |
| β 0 (`p3_lr5e6_x2_b0`) | .966 / .805 | .966 / .827 | .970 / .829 | .967 / .826 | .938 / .820 | **.725 / .640** | .698 / .604 | .539 / .440 | .699 / .571 |

- Without the anchor the same run collapses at +1600–1800 (4600–4800 steps from Stage 1), as every earlier β-0
  run did; with it, nothing degrades in 3000 steps. Even before the collapse, β 0 stops gaining CA at ≈ .83
  while the anchored run keeps climbing to .88. The reward change raised CA (Round 4 §1: +.06 at 300 steps)
  but did not remove the instability; **the anchor did**.
- β-0 test (best.pt = +1200, chosen before the collapse): MA .965, CA .824, CSR .93 / .78 / .92 vs `p3_6k`
  .967 / .872 / .94 / .81 / .97.
- Mechanism (reading of the training log): drift from the start reference grows from step 100 on (KL estimate
  .08 → 2 → 79 at steps 100 / 200 / 400, then 10⁴–10¹⁸), long before the dev metrics move; at the collapse
  reward std within groups rises .04 → .30 and diversity .44 → .70, so the policy gets noisier, not narrower.
  With the reward mostly saturated (melody ≈ 45 %, difficulty ≈ 75–95 % of groups), z-scored advantages amplify
  tiny differences and push the policy along directions no reward term pins down; the anchor pulls those back
  every 200 steps (per-window KL stays at .03–.07). One seed; the control starts from an anchored checkpoint, so
  it shows the anchor is needed to go past ≈ 4.5k steps, not that the first 3000 needed it.
- Practical rule: the KL to the start checkpoint is an early warning (it explodes ≈ 1000 steps before dev drops).

### 9. Is the β-0 collapse caused by per-group std normalisation? Partly: it sets the speed, not the outcome (`x_mech.sh`)

Hypothesis after §8: the reward is mostly saturated, so dividing each group by its tiny std blows sub-noise
differences up to unit-scale advantages and the policy random-walks. Test: the same β-0 continuation with the
amplification removed. `--adv_norm batch` divides by one std over the whole batch (Dr. GRPO-style; the overall
advantage scale stays the same, only its split across groups changes); `--adv_norm floor` floors each group std at
.05 (about the mean). Dev T1 MA / CA (curves in `results/mech_curves.json`):

| continuation step | 1000 | 1400 | 1600 | 1800 | 2000 | 2400 | 2600 | 3000 |
|---|---|---|---|---|---|---|---|---|
| group std (control, seed 0) | .967 / .830 | .967 / .826 | .938 / .820 | **.725 / .640** | .791 / .698 | .729 / .628 | .539 / .440 | .699 / .571 |
| group std (control, seed 1) | .966 / .843 | .966 / .837 | .960 / .848 | **.847 / .741** | .753 / .662 | .727 / .620 | .544 / .445 | .714 / .630 |
| std floor .05 | .964 / .829 | .963 / .831 | .965 / .839 | .941 / .828 | **.791 / .668** | .599 / .493 | (stopped) | |
| batch std | .964 / .814 | .963 / .820 | .964 / .829 | .965 / .832 | .965 / .830 | .971 / .834 | **.794 / .681** | .208 / .245 |
| moving anchor (§8) | .965 / .829 | .970 / .845 | .968 / .846 | .969 / .863 | .972 / .860 | .968 / .873 | .971 / .874 | .972 / .880 |

- The collapse reproduces (2 / 2 seeds at +1600–1800). Removing the amplification **delays** it (floor ≈ +200
  steps, batch std ≈ +800) but every β-0 run still collapses; only the anchor prevents it. Before collapsing, the
  unanchored runs also gain less CA (≈ .83–.85 vs .86–.88).
- Every collapse is preceded by the KL to the start checkpoint growing without bound (batch std: 205 → 4.5·10⁴ →
  2·10¹⁶ at +2000 / 2400 / 2600; group std: ≈ 10⁸–10⁹ at +1400–1600); anchored runs stay at .03–.07 per window.
- Reading: AdamW moves the weights by ≈ lr per step whatever the gradient size, so once the reward is saturated
  the update is mostly noise and the weights random-walk at constant speed; per-group normalisation only makes the
  noise larger. A second seed of batch std collapses at +2400 (seed 0 at +2600), so the delay is real. §10 shows
  the moving anchor also only delays the collapse (it limits the drift per 200-step window, but the windows add up).
- Checkpoint selection now defaults to `--select mac` (mean over tasks of (MA + CA) / 2 + .5 CSR): on the
  `p3_lr5e6_x2` log it rises steadily (1.356 → 1.400) and picks +2400 instead of +1000; both scores are logged.
- Batch std stacked with the anchor (`m_bnorm_kl`) is stable for 3000 steps but learns chords more slowly than
  group std + anchor (dev CA .857 vs .880 at +3000; test MA .966, CA .853, CSR .95 / .86 / .95, idiom .202): not
  adopted.

### 10. The anchored recipe collapses too, at ≈ 7.6k steps (`x_mech.sh`, `p3_lr5e6_x3`)

`p3_6k` continued for another 3000 steps with the same anchored recipe. Dev T1 MA / CA:

| continuation step (total) | 200 (6.2k) | 1000 (7k) | 1200 (7.2k) | 1400 (7.4k) | 1600 (7.6k) | 1800 (7.8k) |
|---|---|---|---|---|---|---|
| `p3_lr5e6_x3` | | .974 / .888 | .977 / **.903** | **.978** / .892 | .778 / .709 | .616 / .573 |

- The run peaks at the best dev numbers so far (MA .978, CA .903) and then collapses within 200 steps. Test at the
  peak (+1400, `--select mac`): MA .973, CA .878, CC .968, CSR .93 / .83 / .92, div .452, idiom .166 — vs `p3_6k`
  better MA / CA / int CSR / idiom but worse adv CSR (.92 vs .97), so the default stays `p3_6k`.
- **So the anchor delays the collapse (≈ 1.7k → ≈ 4.6k+ steps after an anchor-free start, here 7.6k in total) but does
  not remove it.** The cause is something that accumulates under every setting tried.
- Precursors in the training log, ≈ 150 steps before rewards drop (steps 1430–1470): the per-window KL jumps from
  ≈ .05 to .9–3.3 and the clip fraction from ≈ .0003 to .014–.017, while rewards are still at their peak. A few
  tokens move a lot in single updates, i.e. a sudden instability, not only a slow drift.
- Three more runs from `p3_6k` (anchored, 2400 steps; new logs: pre-clip gradient norm, max per-token log-ratio,
  share of tokens whose log-ratio moved by > 1). Dev T1 MA / CA:

| continuation step | 1000 | 1600 | 1800 | 2000 | 2200 | 2400 | collapse |
|---|---|---|---|---|---|---|---|
| anchor, seed 1 (`x3_s1`) | .973 / .894 | .975 / .881 | .544 / .517 | .707 / .632 | .803 / .709 | .823 / .692 | +1700 (reproduces) |
| + AdamW β2 .999 (`x3_b2`) | .975 / .886 | .977 / .899 | .979 / .890 | .977 / .890 | .916 / .818 | .388 / .398 | +2200 |
| + dual-clip 3 (`x3_dc`) | .976 / .889 | .976 / .895 | .977 / .903 | .976 / .893 | .977 / .900 | .964 / .874 | ≈ +2400 (precursors on) |

  Both changes only delay the collapse (by ≈ 500–700 steps). In every run the pre-clip gradient norm climbs from
  ≈ .28 to .5–1 about 300 steps before the rewards drop, then explodes (10²–10⁴). `x3_dc` best (+2200, 8.2k steps
  in total): test MA .974, CA .892, CC .972, CSR .97 / .82 / .94, div .467, idiom .177.

### 11. What accumulates: probability on grammar-illegal tokens (`scripts/diag_stability.py`)

Sampling is grammar-constrained (the softmax is renormalised over the legal tokens), but GRPO's log-probs, ratios and
KL used the **full-vocabulary** softmax. Updates can therefore move probability onto tokens the grammar never lets the
sampler pick, so they are never penalised. Measured on 64 dev prompts × 2 samples per checkpoint
(`results/diag_stability.json`; illegal mass = full-softmax probability on forbidden tokens at each sampled step):

| checkpoint | illegal mass mean / p99 | log-prob of sampled token, full / legal | max logit | attention logit max | bf16 gap p99 |
|---|---|---|---|---|---|
| Stage 1 | .002 / .03 | −.40 / −.40 | 15.9 | 34.6 | .040 |
| 3k (anchor) | .009 / .24 | −.24 / −.22 | 18.0 | 31.4 | .044 |
| 6k = `p3_6k` | .014 / .52 | −.21 / −.17 | 18.9 | 30.0 | .047 |
| 7k (anchor, β2 .999) | .015 / .64 | −.23 / −.18 | 19.1 | 31.6 | .049 |
| 8.4k collapsed | **.55 / 1.0** | **−27.9** / −1.77 | **37.0** | 33.0 | .135 |
| 4k (no anchor) | .035 / .99 | −.32 / −.18 | 18.6 | 31.6 | .054 |
| 5k (no anchor) | .11 / 1.0 | −4.9 / −.49 | 22.4 | 32.3 | .122 |
| 6k collapsed (no anchor) | .14 / 1.0 | −6.3 / −.43 | 23.6 | 35.3 | .309 |

- Illegal mass grows monotonically with training (p99 .03 → .24 → .52 → .64), about 3× faster without the anchor,
  and is near 1 after every collapse. Weight norms (281.0 ± .1), attention logits (30–35) and the bf16/fp32 gap barely
  move before the collapse, so attention-logit growth and numerical mismatch are ruled out.
- Mechanism: once a forbidden token takes most of the mass at some step, the full-vocabulary log-prob of the sampled
  (legal) token is tiny (−28 on average after collapse), so small logit changes give huge ratios and KL terms. That is
  the clip-fraction / window-KL / gradient-norm spike seen ≈ 150–300 steps before every collapse. The anchor slows the
  leak because its KL is computed on the full-vocabulary log-prob, which falls as illegal mass rises; std
  normalisation, β2 and dual clip only change how fast the spike grows.
- Fix (`--masked_lp`): compute training log-probs, ratios and KL under the same grammar-renormalised softmax the
  sampler uses; forbidden tokens then get no gradient and cannot affect the loss.

### 12. The fix works: no collapse with or without the anchor (`--masked_lp`)

Dev T1 MA / CA; "max grad norm" = largest pre-clip gradient norm in the last 100 steps (≈ .28 when healthy, 10²–10⁴
in every collapse so far):

| run | start | +1000 | +1600 | +2000 | +2400 | +3000 | collapse? | max grad norm |
|---|---|---|---|---|---|---|---|---|
| β 0, full-vocab (2 seeds, §9) | 3k | .967 / .830 | .938–.960 | .73–.85 at +1800 | | | +1700 | 10³–10⁴ |
| **β 0, masked** (`b0_mlp`) | 3k | .966 / .827 | .967 / .855 | .970 / .855 | .973 / .862 | .971 / .872 | **no** | .25 |
| anchor, full-vocab (2 seeds, §10) | 6k | .973–.974 / .888–.894 | .975–.978 | collapsed | | | +1600–1700 | 10³–10⁴ |
| **anchor, masked** (`x3_mlp`) | 6k | .974 / .888 | .976 / .898 | .976 / .906 | .976 / .903 | (running) | no | .47 |
| **anchor, masked, seed 1** (`x3_mlp_s1`) | 6k | .977 / .893 | .977 / .892 | .979 / .891 | .977 / .898 | **.981 / .907** | **no** | .28 |

- Every masked run trains through the point where its full-vocabulary twin collapsed, with the gradient norm
  flat at ≈ .24 throughout. The β-0 masked run is stable for 3000 steps from the same start where both β-0 seeds
  collapsed at +1700: the leak, not the missing anchor, was the cause; the anchor only slowed the leak.
- 9k steps (`x3_mlp_s1`) still improve dev CA (.876 → .907) and MA (.973 → .981). Test of its best checkpoint
  (+2800 = 8.8k steps): **MA .974, CA .895, CC .973, CSR .95 / .84 / .96, div .477, idiom .172** vs `p3_6k`
  .967 / .872 / .968 / .94 / .81 / .97 / .459 / .174 — better on every metric except adv CSR (−.01) and with
  higher diversity. β-0 masked best (+3000 from 3k): MA .968, CA .869, CSR .95 / .82 / .92.
- **New default `mlp8k8`** (= `x3_mlp_s1` best). Whole songs (40 songs, context chaining, `results/join_eval_x3_mlp_s1.json`)
  and end to end against POP909 annotations (`results/oracle_content_x3_mlp_s1_mx3.json`; melody from E / learned
  extractor L / human H, MA / CA vs human):

| | whole songs MA / CA | move mm seam / inside | ≥5-fret jumps seam / inside | octave jumps seam / inside | E | L | H |
|---|---|---|---|---|---|---|---|
| `fin_ctx` | .931 / .758 | 13.4 / 9.7 | .76 % / .20 % | .285 / .241 | .637 / .716 | .688 / .623 | .885 / .716 |
| `p3_lr1e5` | .943 / .819 | 21.7 / 18.4 | 2.33 % / 1.80 % | .236 / .188 | .639 / .739 | .693 / .649 | .902 / .772 |
| `p3_6k` | .953 / .857 | 14.4 / 14.7 | .90 % / 1.22 % | .253 / .226 | | | |
| **`mlp8k8`** | **.961 / .884** | 13.7 / 14.4 | .75 % / 1.01 % | .263 / .239 | **.649 / .755** | **.715 / .674** | **.920 / .824** |
| GAPS real tabs | | 17.3 / 16.0 | 1.83 % / 1.49 % | | | | |

  Better on every content metric, hand movement still within the real-tab range and fewer big jumps than `p3_6k`.
  The leak stays flat under `--masked_lp` (illegal mass mean .010–.011, p99 .32–.33 at 7k / 8k / 9k,
  `results/diag_stability_mlp.json`; full-vocabulary training reached p99 .52 at 6k and .64 at 7k).

### 13. Scaling the stable recipe (`x_r7.sh`) and best-of-N on the new models

Dev T1 MA / CA at equal GRPO steps from Stage 1 (`results/r7_curves.json`):

| recipe | 1k | 2k | 3k | 4k | 5k | 6k |
|---|---|---|---|---|---|---|
| lr 5e-6, anchor, full vocab (`p3_lr5e6` → `_x2`) | .926 / .682 | .945 / .749 | .960 / .803 | .965 / .829 | .972 / .860 | .972 / .880 |
| lr 5e-6, **β 0**, masked (`p4_b0_mlp`) | .932 / .678 | .955 / .758 | .962 / .813 | .965 / .850 | .971 / .876 | .973 / .871 |
| **lr 1e-5**, anchor, masked (`p4_lr1e5_mlp`) | **.946 / .738** | **.965 / .806** | **.970 / .854** | **.974 / .881** | **.977 / .887** | **.978 / .904** |

- With the leak removed, the anchor is no longer needed for stability: β 0 trains 6000 steps from Stage 1 without
  a collapse (gradient norm .22–.25 throughout; every earlier β-0 run collapsed by ≈ 4.7k). It learns as fast as
  the anchored full-vocabulary recipe.
- The stable recipe takes twice the learning rate: lr 1e-5 reaches in 4000 steps what lr 5e-6 reached in 6000.
  Test of its end point (6000 steps): **MA .977, CA .899, CC .974, CSR .97 / .85 / .93, div .486, idiom .154**
  (lowest idiom distance of any model) vs `mlp8k8` (8800 steps) .974 / .895 / .973 / .95 / .84 / .96 / .477 / .172.
- 12k steps (`x4_mlp`, `x3_mlp` 9k → 12k): dev CA .914 → .917–.920 (slowing), diversity rises .465 → .512, no
  instability. Test best: MA .978, CA .925, CC .975, CSR .94 / .82 / .92, div .482, idiom .167. Dev CSR stays at
  .96–.99 for beginner / advanced throughout, so the lower test CSR of the newer models (adv .92–.93 vs .96) is
  within the spread seen across checkpoints (.92–.97); the default stays `mlp8k8` until a larger CSR test.
- Best-of-N against human annotations (`results/bon_scaling_mlp.json`, 200 test segments, N samples ranked by the
  rule reward):

| model | N = 1: MA_h / CA_h | N = 32: MA_h / CA_h | proxy N 1 → 32 | best of 32 by the human metric (coverage) CA_h |
|---|---|---|---|---|
| `fin_ctx` | .637 / .716 | .645 / .739 | .897 → .931 | .837 |
| `mlp8k8` | .649 / .757 | .651 / .762 | .896 → .933 | .821 |
| `x4_mlp` | .651 / .761 | .652 / .776 | .896 → .931 | .819 |

  One sample of the RL models now beats best-of-32 of `fin_ctx`. But ranking by the rule reward barely helps them
  any more (CA_h +.005–.015 while the proxy rises as much as before), although better samples exist (coverage .82):
  the reward cannot tell which ones they are. **The rule reward has reached its ceiling as a proxy for
  human-referenced quality**; it is defined by the content extractor E, whose melody / chords agree with the
  POP909 annotations only at F1 .655 / .788 (§1). Further behaviour gains have to come from the input side (a better
  E), not from more RL on this reward.

### 14. Selective sample replay hurts here (`x_ssr.sh`, `ssr50`)

VL-Rethinker's SSR (replay recent non-zero-advantage samples, priority |r − group mean|, half a batch, age ≤ 16
steps, behaviour log-probs from rollout time) on the stable recipe, same start and lr as `p4_lr1e5_mlp`.

| dev (mean of T1 / beg / adv / T3) | 1000 | 2000 | 3000 |
|---|---|---|---|
| `p4_lr1e5_mlp` MA / CA | .946 / .738 | .965 / .806 | .970 / .854 |
| `ssr50` MA / CA | .882 / .641 | .895 / .714 | .910 / .734 |

Test (3000 steps): MA .940, CA .783, div .675 (vs `p4_lr1e5_mlp` at 6000: .977 / .899 / .486). It learns markedly
slower; the higher diversity is that of a less converged policy, not a better one. SSR targets vanishing advantages
(all-tied groups; Pixel Reasoner reports 90% of groups tied without it). Our reward is continuous and never has a
tied group (`dead_total` = 0), so replay only adds stale, off-policy gradient: clipfrac .02–.035 vs .0001 on-policy,
gradient norm rises .19 → .30. Not pursued further.

### 15. Pixel Reasoner's clipped constraints and the T3 "learning trap" (`scripts/diag_hand.py`, `x_hand.sh`)

Under every hand constraint `mlp8k8` plays at D .34–.36 (span60 … span80_fret7) vs .80 unconstrained, diversity
.23–.28: it ignores how loose the constraint is (`results/diag_hand.json`, 64 dev segments × 8). R_hand =
exp(−effort) rewards every bit of extra ease, which is the over-satisfaction Pixel Reasoner (Wang et al. 2025, eq. 10)
removes by clipping constraint terms. On the converged policy the clipped forms (`hand_mode` hinge / ok) change
nothing (all feasible samples already score ≥ .9), so they are tested from Stage 1 (`hand_hinge`), and together with
the paper's rate-gated bonus (`--rb_alpha`: feasible samples with D ≥ d_q33 earn α·max(H − rate, 0) while their
per-prompt rate is below H = .3; `hand_rb`).

Results (3000 steps from Stage 1, test; same recipe, `hand_rb` = `hand_hinge` + rate-gated bonus):

| | T1 MA / CA | CSR beg / int / adv | monotonicity | T3 D span60 / 70nb / 80f7 / tight | T3 poly (same order) | T3 CA (same order) |
|---|---|---|---|---|---|---|
| `hand_hinge` | .966 / .862 | .93 / .81 / .92 | .911 | .465 / .451 / .440 / .388 | 1.50 / 1.61 / 1.61 / 1.45 | .834 / .852 / .851 / .805 |
| `hand_rb` | .966 / .846 | .93 / .83 / .97 | .927 | .613 / .525 / .506 / .423 | 1.44 / 1.58 / 1.62 / 1.43 | .817 / .844 / .853 / .797 |
| `p4_lr1e5_mlp` (6000) | .977 / .899 | .97 / .85 / .93 | .925 | .342 / .350 / .354 / .340 | 1.62 / 1.66 / 1.69 / 1.61 | .864 / .876 / .889 / .868 |

Dev at equal steps `hand_hinge` = `p4_lr1e5_mlp` (2800: .967 / .840 vs .971 / .849): clipping costs nothing but
does not stop the T3 D decline (.48 → .42). The bonus does: per-prompt rate of D ≥ .54 feasible samples .28 → .50
over training while the mean bonus stays ≤ .0025 (it acts as a floor, as in the paper), and test T3 D rises at every
profile with the same T3 CA. But part of it is indicator hacking, the analogue of Pixel Reasoner's "no-correction"
failure: D includes position height, and under span60 (narrow stretch) the policy moves up the neck where frets are
narrower — D .465 → .613 while voicings get thinner (poly 1.50 → 1.44, CA .834 → .817). Where the fret limit forbids
that (span80_fret7) D rises with no loss (.440 → .506, CA .851 → .853). The indicator must measure fullness
(chord-tone coverage / polyphony), not the scalar D.

### 16. Learned chord recogniser as the input E (`scripts/train_chord.py`, `scripts/oracle_content.py --chord_ckpt`)

Chord sweep (dev full / root over beats with a human chord; rule E .798 / .923): `chord_e100` .858 / .937,
`chord_e100_c256` .844 / .932, `chord_e100_d384` .859 / .937, **`chord_e200_d384_c256` .860 / .938** (test .849 /
.932 vs E .790 / .915). Plugged into `mlp8k8` at inference only (no retraining; 200 test segments × 4,
`results/oracle_content_mlp8k8_lc.json`):

| input to the arranger | MA_h | CA_h |
|---|---|---|
| E (rule melody + rule chords) | .650 | .755 |
| **Lc (rule melody + learned chords)** | .649 | **.814** |
| L (learned melody) / LLc (learned melody + chords) | .714 / .715 | .670 / .701 |
| Hchord / H (human chords / both, oracle) | .648 / .925 | .897 / .828 |

Learned chords agree with the annotations at root / full .946 / .865 on these windows (E .922 / .788) and lift
end-to-end CA_h by +.059 with MA_h unchanged — 42% of the gap to the human-chord oracle, the largest behaviour gain
since the RL rounds, and consistent with §13's conclusion that the remaining headroom is on the input side.

Fixing the indicator (`scripts/diag_tc.py`, `results/diag_tc.json`, 64 dev segments × 8): tone coverage TC = share
of each source chord's tones (root / 3rd / 5th / 7th) sounding in the output during the chord. It is the same in
T1 and under every hand constraint (`mlp8k8` .923 vs .907–.910; `hand_rb` .905 vs .885–.911) and uncorrelated with D
inside a group (ρ −.05 … +.19). So the low-D T3 mode is **not harmonically thinner**: what drops is stretch and neck
position, i.e. what an easier arrangement should change. TC itself is not trapped either: Stage 1 starts at
.69 on T3 and RL lifts it to ≈ .9 with no bonus. `hand_rb2` keeps the bonus and swaps the indicator to TC ≥ .95
(rate ≈ .05–.09 at Stage 1, so it fires early) as a clean A/B against `hand_rb`.

`hand_rb2` result (3000 steps, test; `results/hand_rb2.json`): T1 MA / CA .969 / .851, CSR .94 / .81 / .94, mono .917;
T3 D .485 / .434 / .443 / .398, poly 1.44 / 1.55 / 1.59 / 1.42, CA .821 / .854 / .856 / .803, TC .893 / .912 / .917 /
.889 (span60 / 70nb / 80f7 / tight). The bonus moved its indicator (per-prompt rate of TC ≥ .95 feasible samples
.07 → .35, past H, so the bonus switched itself off) but not the behaviour: T3 CA equals `hand_hinge` and poly is
slightly lower. With TC already ≈ .9 and uncorrelated with D, there is no trapped skill for the bonus to rescue;
this line is closed. The T1 CA spread of the three runs (.846–.862) is one seed each.
