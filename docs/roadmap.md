# Roadmap: best behaviour under the current assumptions

Assumptions kept fixed: symbolic piano input; GAPS tabs (no paired piano–guitar data) for Stage 1; rule-based
rewards; POP909 MELODY labels allowed only for the melody extractor; one model for all conditions.
Selection is always on POP909 **dev** (and GAPS val); test is touched once per finalist.

Principle: every change must (a) target a measured problem, (b) scale with compute or data (no per-case hand
tuning), and (c) be confirmed by a short run before a long one.

## Phase 0 — is each reward term needed, and can it be gamed? (running, `x_abl3.sh`)
- Offline shortcut probes (`reward_probe.py`), 300-step ablations (one term removed / one heuristic swapped),
  per-term signal diagnostics in the GRPO log (dead / sat / share).
- Output: the minimal reward that is not gameable; which terms are sparse.

## Phase 1 — input side (largest end-to-end gap: MA vs human .63, ceiling .88)
- Same-metric comparison with MIDI-BERT-Piano: our extractor 91.9 % per-note melody accuracy vs 97.1 %
  (skyline 78.2 % vs their 78.5 %, so the metrics agree). Official checkpoints are gone (Drive 404); their
  fine-tuned model also trained on 69 / 90 of our test songs, so it could not be used anyway.
- Scalable levers, in order: context length (`x_mel_ctx.sh`: 4 / 8 / 16 bars) → self-supervised pre-training of
  the extractor encoder on unlabeled piano MIDI (masked notes), then fine-tuning on POP909 train labels.
- Integrate the best extractor into E for inference and into the GRPO prompts (`--p_lmel`).

## Phase 2 — systematic hyper-parameter search for GRPO (short runs, successive halving)
- Search space (one factor at a time around the base, then the best 2–3 combined):
  lr {3e-6, 5e-6, 1e-5}; style-match weight {.25, .5, 1}; difficulty reward shape {flat band, band-centred};
  group × prompts at equal compute {8 × 32, 16 × 16}; rollout temperature {1.0, 1.2}; clip-high {.28, .35}.
- Noise floor first: the base config with 2 seeds; a difference smaller than the seed spread is not a result.
- Budget: 150 steps for all → best half to 300 → best two to 600; objective = dev score (base + CSR) under
  constraints (diversity, idiom distance, mel_P / shape_rep probes not worse than the base).

## Phase 3 — stable long training
- Best Phase-2 config from Stage 1, with a moving KL anchor (β .01, clipped log-ratio, reference reset every
  200–400 steps, ProRL) and early stopping on dev; checkpoint every 200 steps.
- Goal: keep improving past the ≈ 3k-step wall where every β 0 run so far degraded.

## Phase 4 — inference-time scaling (no training)
- Best-of-G with G sweep (4 / 8 / 16) and Viterbi over the G candidates of consecutive segments
  (AccoMontage-style chaining) instead of greedy selection.

## Exploration track (hypotheses with a physical / mechanistic reading)

| # | Hypothesis | Why (physical reading) | Test | Literature |
|---|---|---|---|---|
| H1 | Playability should be a constraint, not a target | R_play is an effort cost; real tabs spend effort to carry music (R_play .903 < melody-only .956), so "easier is better" pushes towards sparse, open-position output | hinge at the p75 real-tab effort: offline probe + 300-step GRPO (`x_explore1.sh`) | Nakamura & Yoshii 2018 (difficulty as a constraint on fidelity) |
| H2 | The rule reward is a proxy that stops tracking quality when pushed hard (Goodhart) | best-of-N moves the policy by a known KL (log N − (N−1)/N); if MA/CA vs humans flatten or fall while the proxy rises, RL beyond that KL is overoptimisation | `bon_scaling.py`: proxy vs human-referenced metrics for N = 1…32, Stage 1 vs RL | Gao et al. 2023 (reward overoptimisation scaling) |
| H3 | RL only re-weights what Stage 1 can already sample | if coverage@32 (best of 32 by the human metric) of Stage 1 ≥ RL, the ceiling is set by Stage 1 data, not by RL | same script, coverage curves | Yue et al. 2025 (pass@k: base ≥ RL at large k) |
| H4 | One reward term dominates the advantage by its spread, not by its importance | diagnostics: style matching carries 64–77 % of the within-group signal | rank advantages (scale-free) and RAFT (best-only) vs z-scores | RAFT / RAFT++ (Dong 2023; Xiong 2025) |
| H5 | Real players follow a different hand model than our hand-set one | DP with pure physics matches only 51.7 % of human strings; the low-position prior lifts it to 81.2 % | grid fit of move cost, position prior, comfortable span, free speed on GAPS val (`fit_hand.py`) | Sayegh 1989; Radisavljevic & Driessen 2004 |
| H6 | The melody error is mostly a context problem | MIDI-BERT (512 tokens, pre-trained) 97.1 % vs ours (4 bars) 91.9 % per-note accuracy | 4 / 8 / 16-bar windows (`x_mel_ctx.sh`); then masked-note pre-training | Chou et al. 2021 |
| H7 | Data scale for Stage 1 | MIDI-to-Tab: pre-training on DadaGP (26 k tabs) +4 pts | needs DadaGP (CC BY 4.0, access on request) | Edwards et al. 2024; Sarmento et al. 2021 |
| H8 | Population-based training instead of a fixed grid | GRPO is non-stationary (the right lr / style weight changes as the policy moves) | PBT over lr and style weight once more than one GPU is available | Jaderberg et al. 2017 |
