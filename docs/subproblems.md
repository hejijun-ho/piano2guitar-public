# Sub-problems of the pipeline and the closest work with the same assumptions

Purpose: before spending GPU time on a component, check whether work with the *same assumptions* (symbolic input,
same data, same output constraints) already answers how good that component can be and which design works.
"Same assumptions" is stated per row. Numbers from different metrics or splits are not compared directly.

| # | Sub-problem (where it is used) | Ours now | Closest work, same assumptions | What it tells us | Decision |
|---|---|---|---|---|---|
| 1 | Melody of symbolic pop piano (E: content melody; prompts, R_mel reference) | skyline: note F1 .589 vs POP909 MELODY; learned (`melody_ext3`, 6-layer from scratch): .801 | **MIDI-BERT-Piano** (Chou et al. 2021): POP909 MIDI, same MELODY / BRIDGE / PIANO track labels; 3-class note accuracy 96.4 %, melody vs non-melody 97.1 %; skyline 78.5 % | Same data and labels. Large-scale pre-training (4 symbolic piano corpora) is what closes the gap; our extractor is small and trained on POP909 only. The released fine-tuned checkpoint can be scored on our split without any training of ours. Metric differs (all-note accuracy vs melody F1): measure it with our F1 first. | **Highest payoff, no training**: evaluate the MIDI-BERT melody checkpoint on our test windows (note F1, then end-to-end MA vs human). The end-to-end ceiling with a perfect melody is .88 (vs .63 now). |
| 2 | Chord labels of symbolic piano (E: content chords; R_harm / chord-recognisability reference) | template + Viterbi: POP909-CL test root 91.5 %, full 79.0 % | **BACHI** (Yao et al. 2025): same POP909-CL labels; full chord 82.3 %, quality 86.8 % (state of the art); a rule-based baseline in their table ≈ 86 % root (per-piece macro) | Our rule extractor is within ≈ 3 points of the best learned model on the same labels. | **Do not spend experiments here.** Chord accuracy limits are in the arrangement, not in E. |
| 3 | Playability of a fingering (R_play; difficulty D; B1/B2 DP) | hand-set physics cost (mm, mm/s) + Viterbi; tab accuracy on GAPS: pure physics 51.7 %, + low-position prior 81.2 % | **Sayegh 1989** (Viterbi over positions), **Radisavljevic & Driessen 2004** (learn the path-cost coefficients from real fingerings, "path difference learning"), **Hori & Sagayama 2016** (minimax Viterbi: minimise the hardest transition) — all symbolic notes → positions in standard tuning, as ours | Hand-set costs are known to need fitting to real tabs; our own 51.7 % → 81.2 % shows it. Learning the weights from GAPS is an offline fit, no RL. The minimax view says perceived difficulty is driven by the hardest move, not the sum. | Fit R_play weights on GAPS (offline, check with `fingering_bench.py` + E0 AUC) **only if** the ablation shows R_play matters (`ab_no_play`, `ab_h_play`). |
| 4 | Difficulty measure and control (R_diff; T2 levels) | D = Viterbi-cost based, 3 bands by GAPS terciles; reward flat inside the band | **Nakamura & Yoshii 2018** (piano reduction: maximise fidelity s.t. a difficulty value; difficulty from a fingering-motion model; subjective difficulty rises monotonically with the controlled value); Song2Guitar (hard limits); ISMIR 2023 guitar playability rubric | Same framing (fidelity vs difficulty trade-off, fingering-motion difficulty). They control a **continuous** target value, not 3 flat bands. Our flat in-band reward is exactly the sparse signal the diagnostics show (67–80 % of T2 groups carry no R_diff gradient). | Replace the band reward by a continuous target (sample a target quantile, reward −|q(D) − target|), keep the 3 levels as ranges of targets. One short GRPO run. |
| 5 | RL fine-tuning of a pre-trained music model with rule rewards (Stage 2) | GRPO, β 0, style matching instead of KL; collapses ≈ 3k steps | **RL-Tuner / Sequence Tutor** (Jaques et al. 2017): pre-trained note RNN + music-theory rule rewards; rule-only RL drifts towards a near-random policy, KL-control to the pre-trained model prevents it | Same assumptions (pre-trained symbolic LM, hand-written rewards). Predicts our late collapse without an anchor. | Keep an anchor. From the LLM-RL side (same algorithm): **ProRL** (KL + reference reset every 200–500 steps), **DAPO** (dynamic sampling: drop zero-variance groups and resample; clip-higher, which we already use). `st_short` tests ref reset; dynamic sampling targets the R_diff sparsity. |
| 6 | Joining 4-bar segments into a song (arrange.py, R_cont) | greedy: best of G per segment given the previous choice; R_cont in GRPO does not train | **AccoMontage** (Zhao & Xia 2021): phrase-wise candidates chained by dynamic programming over a transition score; **Hori et al. 2013** (IO-HMM: whole-piece Viterbi over hand forms) | Same structure (candidate segments + transition cost); the published fix is global search over candidates at inference, not training a transition reward. Our G 4 → 8 result already shows more candidates help. | Replace greedy selection by Viterbi / beam over the G candidates of every segment with the existing join + octave cost. **No training.** Stop tuning R_cont. |
| 7 | Whole arrangement with difficulty (B1/B2, task framing) | B1/B2 rule DP; GRPO model | Song2Guitar (Ariga et al. 2017), Hori et al. 2013 — decoding, no learning, no paired data | Rule decoders are a strong fidelity baseline (B2 base .888) but cannot follow conditions. | Keep as baselines and as shortcut probes (`reward_probe.py`). |

## What this changes in the plan (to save training time)

- No more experiments on chord extraction (row 2), sampling temperature, or R_cont weights (row 6).
- Three items need **no training**: score the MIDI-BERT melody checkpoint (row 1), Viterbi selection across
  segments (row 6), and, if needed, an offline fit of the playability weights (row 3).
- Short GRPO runs are kept only where a published remedy targets a measured problem: continuous difficulty
  reward + dynamic sampling (rows 4–5, sparse R_diff) and the reference reset (row 5, late collapse).
- The running reward ablations (`x_abl3.sh`) stay: no paper answers whether *our* reward terms are each needed
  or gameable; they decide rows 3–5.

## Sources

- MIDI-BERT-Piano: https://arxiv.org/abs/2107.05223, code/checkpoints https://github.com/wazenmai/MIDI-BERT
- BACHI (POP909-CL chord recognition): https://arxiv.org/abs/2510.06528
- Radisavljevic & Driessen, Path Difference Learning for Guitar Fingering: https://www.mistic.ece.uvic.ca/publications/2004_icmc_pdl.pdf
- Hori & Sagayama, minimax Viterbi for guitar fingering (ISMIR 2016): https://archives.ismir.net/ismir2016/paper/000285.pdf
- Hori, Kameoka, Sagayama, Input-Output HMM applied to automatic arrangement for guitars (JIP 2013): https://www.jstage.jst.go.jp/article/ipsjjip/21/2/21_264/_article/-char/en
- Nakamura & Yoshii, Statistical piano reduction controlling performance difficulty: https://arxiv.org/abs/1808.05006
- Rhythm-guitar playability rubric (ISMIR 2023): https://archives.ismir.net/ismir2023/paper/000086.pdf
- Jaques et al., Sequence Tutor / RL Tuner: https://arxiv.org/abs/1611.02796
- ProRL: https://arxiv.org/abs/2505.24864
- DAPO: https://arxiv.org/abs/2503.14476
- AccoMontage: https://arxiv.org/abs/2108.11213
