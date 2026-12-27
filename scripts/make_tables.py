"""Collect results/*.json into the §8 tables (markdown) -> results/tables.md"""
import glob
import json
import os
import sys

ROWS = [("B1", "b1"), ("B2", "b2"), ("B3", "b3_rerank"), ("B4", "b4_mask"), ("A1", "a1_noconstr"),
        ("A3", "a3_stage1"), ("A4 @800", "a4_basereward"), ("A2 @800", "a2_noaug"), ("A5 @800", "a5_grpo_only"),
        ("Ours @800", "ours_800"), ("Ours", "ours"), ("Ours+rerank", "ours_rerank"), ("Ours-206M (harm↑)", "ours_big_h"),
        ("Ours (harm↑)", "ours_h"), ("Ours-v2", "ours_v2"), ("Ours-v2 draft", "ours_v2_draft"),
        ("Ours-v2 tex", "ours_v2_tex"),
        ("Ours-v2+rerank", "ours_v2_rerank"), ("Ours-v2 draft+rerank", "ours_v2_draft_rerank"),
        ("Final v2+style (control)", "fin_v2lvl"), ("Final simple β .01", "fin_simple"),
        ("**Final (simple, no KL)**", "fin_simple_nokl"), ("**Final + rerank**", "fin_simple_nokl_rerank")]


def f(x, k, nd=3):
    v = x.get(k) if x else None
    return "--" if v is None else f"{v:.{nd}f}"


def main(d="results"):
    res = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{d}/*.json")}
    if "a3_stage1" not in res and "b4_mask" in res:  # A3 (Stage 1 only, full-mask decoding) == B4
        res["a3_stage1"] = res["b4_mask"]
    lines = ["## 8.1 Baselines & ablations (POP909-CL test)", "",
             "| ID | PR | MA | CA | CC | Pass@1 | Worst base | Worst MA | CSR(T2) | CSR(T3) | Div. | Idiom dist ↓ |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, key in ROWS:
        r = res.get(key)
        if not r:
            continue
        b = r.get("base", {})
        t2 = r.get("T2", {}).get("csr")
        t3 = r.get("T3", {}).get("csr")
        lines.append(f"| {rid} | {f(b,'PR')} | {f(b,'MA')} | {f(b,'CA')} | {f(b,'CC')} | {f(b,'pass1')} | "
                     f"{f(b,'worst_base')} | {f(b,'worst_MA')} | {'--' if t2 is None else f'{t2:.3f}'} | "
                     f"{'--' if t3 is None else f'{t3:.3f}'} | {f(b,'diversity')} | {f(b,'idiom_dist')} |")
    up = next((r["upper_gaps_real"] for r in res.values() if "upper_gaps_real" in r), None)
    if up:
        lines.append(f"| Upper (GAPS real) | {f(up,'PR')} | {f(up,'MA')} | {f(up,'CA')} | {f(up,'CC')} | -- | -- | -- | -- | -- | -- | 0 |")
    lines += ["", "## Condition following (E5)", "",
              "| ID | beg CSR | int CSR | adv CSR | D beg/int/adv | Monotonicity | span60 CSR/CC | span70 nobarre CSR/CC | span80 fret7 CSR/CC | tight CSR/CC |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for rid, key in ROWS:
        r = res.get(key)
        if not r or "T2" not in r:
            continue
        t2, t3 = r["T2"], r["T3"]
        ds = "/".join(f(t2.get(lv), "D", 2) for lv in ("beg", "int", "adv"))
        cells = " | ".join(f"{f(t3.get(p),'csr_hand',2)}/{f(t3.get(p),'CC',2)}"
                           for p in ("span60", "span70_nobarre", "span80_fret7", "tight"))
        lines.append(f"| {rid} | {f(t2.get('beg'),'csr_diff')} | {f(t2.get('int'),'csr_diff')} | "
                     f"{f(t2.get('adv'),'csr_diff')} | {ds} | {t2.get('monotonicity', float('nan')):.3f} | {cells} |")
    lines += ["", "## E2 / E6 (GAPS test, guitar-derived content)", "",
              "| ID | Recon note F1 | Tab acc | MA | CA | PR | base |", "|---|---|---|---|---|---|---|"]
    for rid, key in ROWS:
        if key == "b3_rerank":  # GAPS part is greedy G=1, no reranking: identical to B4
            continue
        g = (res.get(key) or {}).get("gaps")
        if g:
            lines.append(f"| {rid} | {f(g,'recon_note_f1')} | {f(g,'tab_accuracy')} | {f(g,'MA')} | {f(g,'CA')} | "
                         f"{f(g,'PR')} | {f(g,'base')} |")
    rd = sorted(k for k in res if k.startswith("rd"))
    if rd:
        lines += ["", "## 8.2 Reward design ablations (trained with the variant, evaluated with the standard metrics)", "",
                  "All runs 800 GRPO steps from the same Stage-1 checkpoint; reference = Ours @800.", "",
                  "| Run | PR | MA | CA | CC | Pass@1 | Worst base | CSR(T2) | CSR(T3) | Div. | Idiom dist |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in ["ours_800"] + rd:
            r = res.get(k) or {}
            b = r.get("base")
            if b:
                t2 = r.get("T2", {}).get("csr")
                t3 = r.get("T3", {}).get("csr")
                lines.append(f"| {k} | {f(b,'PR')} | {f(b,'MA')} | {f(b,'CA')} | {f(b,'CC')} | {f(b,'pass1')} | "
                             f"{f(b,'worst_base')} | {'--' if t2 is None else f'{t2:.3f}'} | "
                             f"{'--' if t3 is None else f'{t3:.3f}'} | {f(b,'diversity')} | {f(b,'idiom_dist')} |")
    v2 = [("Stage 1: s1_simp_pz (B4)", "b4_mask"), ("Stage 1: + draft in prompt", "s1_draft_mask"),
          ("Stage 1: pseudo-piano content", "s1_pseudo_mask"), ("Stage 1: + texture cond", "s1_tex_mask"),
          ("GRPO reward v1 (Ours @800)", "ours_800"), ("rw_align: v2 (mel_strict+chordrec .5)", "rw_align"),
          ("rw_center: v2 + centred diff", "rw_center"), ("rw_comp: v2 + per-component adv", "rw_comp"),
          ("rw_fast: chordrec 1.0, lr 5e-6, β .01", "rw_fast"), ("rw_draft: v2 from draft Stage 1", "rw_draft"),
          ("rw_tex: v2 from texture Stage 1", "rw_tex"), ("kl03: rw_fast, β .03", "kl03"),
          ("sm05: rw_fast + style match .5", "sm05"), ("sm10: rw_fast + style match 1.0", "sm10"),
          ("sm05_lvl: sm05 + per-level match on T2", "sm05_lvl")]
    if any(k in res for _, k in v2[1:]):
        lines += ["", "## 8.3 Iteration v2: new Stage-1 targets and redesigned rewards (POP909-CL test)", "",
                  "Stage-1 rows: no RL, full-mask decoding. GRPO rows: 800 steps.", "",
                  "| Run | MA | CA | CC | base | Worst MA | Notes | Bass-frac dist | Div. | Idiom dist | Mono (T2) | CSR(T2) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, k in v2:
            r = res.get(k) or {}
            b = r.get("base")
            if b:
                lines.append(f"| {name} | {f(b,'MA')} | {f(b,'CA')} | {f(b,'CC')} | {f(b,'base')} | {f(b,'worst_MA')} | "
                             f"{f(b,'n_notes',1)} | {f(b,'f_bass_frac',2)} | {f(b,'diversity')} | {f(b,'idiom_dist')} | "
                             f"{r['T2'].get('monotonicity', float('nan')):.3f} | {r['T2'].get('csr', float('nan')):.3f} |")
    abl = [("v2 (rw_fast)", "rw_fast"), ("− task rewards (R_diff, R_hand)", "va4_notask"),
           ("− T1b/T1c context tasks", "vnoctx"), ("− Stage-1 simplify/pianoize aug", "va2_noaug"),
           ("minimal reward (mel_strict + chordrec + play)", "vmin_reward"), ("− KL (β 0)", "vnokl"),
           ("G 4 × 64 prompts (same compute)", "vg4")]
    if any(k in res for _, k in abl[1:]):
        lines += ["", "## 8.4 Is each pipeline part needed? (v2 recipe, 800 steps, POP909-CL test)", "",
                  "| Variant | MA | CA | CC | base | Worst MA | Div. | Idiom dist | CSR(T2) | Mono (T2) | CSR(T3) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, k in abl:
            r = res.get(k) or {}
            b = r.get("base")
            if b:
                t3 = r.get("T3", {}).get("csr")
                lines.append(f"| {name} | {f(b,'MA')} | {f(b,'CA')} | {f(b,'CC')} | {f(b,'base')} | {f(b,'worst_MA')} | "
                             f"{f(b,'diversity')} | {f(b,'idiom_dist')} | {r['T2'].get('csr', float('nan')):.3f} | "
                             f"{r['T2'].get('monotonicity', float('nan')):.3f} | {'--' if t3 is None else f'{t3:.3f}'} |")
    open(f"{d}/tables.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
