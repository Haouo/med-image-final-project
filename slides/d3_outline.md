# Day 3 Presentation — Slide Outline

**Length**: 10–13 min talk + Q&A.  Target word-count per slide: ~80–120 spoken words.

Working title: *Which Preprocessing Actually Helps? A Shapley-Value Audit of Chest-X-ray Pipelines Across Three Pretraining Regimes*

---

## Slide 1 — Title (10 s)
- Title + team
- Course: 醫學影像處理 Final Project
- One-line subtitle: *Quantifying the marginal contribution of each preprocessing step under random-init / ImageNet / SSL-on-CXR backbones*

## Slide 2 — From Mid-term to Now (1 min)
- Recap: mid-term we built MAE + ViT for CXR classification
- **Professor's question at mid-term** (quote it verbatim if you can): "你們提到那麼多 preprocessing,怎麼知道哪個對 prediction 最有用?"
- That question is sharper than it looks — most CXR papers list CLAHE / lung-crop / hist-norm as a recipe but rarely quantify *which* matters or *under what conditions*.
- Decision: pivot the final from "another MAE result" to **a methodology study answering this question**.

## Slide 3 — Methodology Gap (1 min)
- Scan of recent CXR papers: preprocessing is reported as a fixed pipeline, almost never ablated
- When ablated, only single-factor "drop one out" — misses interactions
- Need: principled per-factor attribution that **accounts for redundancy between preprocessings** and **probes whether the answer depends on the backbone**

## Slide 4 — Research Question + Hypothesis H1 (1.5 min)
- **RQ**: Given a 5-factor preprocessing space, what is the marginal contribution of each factor — and does it depend on the pretraining regime?
- **H1**: Marginal utility of preprocessing **decreases as backbone representation strengthens**.
  - Expected ordering: $S(\text{random}) > S(\text{ImageNet}) > S(\text{Rad-DINO})$
  - Intuition: a domain-aligned SSL backbone already absorbs the work conventional preprocessing was doing manually
- Show the 3 possible outcomes (monotone ordering / complementary / inverted) and say all three are publishable findings

## Slide 5 — Design Matrix (1.5 min)
- 5 preprocessings × 3 regimes
- Factor list: `denoise → CLAHE → gamma → hist_norm → lung_crop` (canonical fixed order)
- Regimes: `random init`, `ImageNet ViT-B/16`, `Rad-DINO (SSL on chest X-rays)`
- For each (regime, subset $\in 2^5$) measure macro AUROC on test
- Then compute exact Shapley over 5 factors → one $\phi \in \mathbb{R}^5$ per regime

## Slide 6 — Why Shapley + Why Linear Probe (2 min)
- Shapley uniquely satisfies efficiency + symmetry + null-player; it's what "fair attribution" means in cooperative game theory
- Crucially, it discounts redundancy: if CLAHE and hist-norm overlap, Shapley splits the credit; ablation double-counts
- **Linear probe (frozen backbone) is intentional, not a compromise**: we're measuring *how robust the pretrained representation is to preprocessing*. Full fine-tuning would let the backbone re-adapt and wash out the signal we're trying to measure.
- Linear probe also makes the experiment tractable on CPU (we have no GPU)

## Slide 7 — Pipeline Diagram (1 min)
- Image → preprocessing-subset (5-bit id) → resize/normalize 224×224 → frozen ViT-B → CLS token (768-d) → sklearn LogisticRegression (balanced) → AUROC per disease
- Repeat for each (regime, subset). Cache features so re-running the probe is free.

## Slide 8 — Preliminary Preview (2 min)
- **Embed `results/figures_mini/macro_auroc.png` here**
  - Caption: "Macro AUROC for 3 regimes × 4 subsets (baseline / +CLAHE / +lung-crop / all-five) on 1000-image patient-disjoint subset"
- **Embed `results/figures_mini/marginal_vs_baseline.png` here**
  - Caption: "Δ AUROC vs baseline (subset 00000) per regime. Y-axis sign tells us whether preprocessing helps or hurts."
- Talking points (fill in once mini run completes):
  - Direction of effect for each preprocessing per regime
  - Whether H1's ordering is already visible at 4 subsets / 1k images
  - Caveat: this is a 1000-image preview, not the 12k full run

## Slide 9 — What's Coming + Timeline (1 min)
- Full run (32 subsets × 3 regimes × 12k images) currently extracting; ETA `2026-06-08`
- Once complete: exact Shapley vector per regime, per-disease heatmap, statistical CIs
- Show a mock of the expected main figure (e.g. annotated sketch of Shapley bar chart)

## Slide 10 — Take-aways + Q&A Anchor (3 min, mostly Q&A)
- We re-framed the professor's question as a falsifiable hypothesis with a principled estimator
- Mini preview confirms the pipeline is correct and produces non-degenerate AUROCs
- Three outcome paths and what each would mean for CXR practitioners
- Hand off to Q&A with prepared backup slides

---

## Q&A Backup Slides (use as needed)

### Backup A — "Why not full fine-tuning?"
- Frozen probe isolates the representation. Full FT would change the variable we're studying.
- Also: 96 conditions × full FT on M1/CPU = weeks of compute. Frozen probe = 1–2 days.

### Backup B — "Rad-DINO is not really MAE — what changed?"
- Both are SSL on CXR; Rad-DINO uses DINOv2 objective, MAE uses masked reconstruction.
- For our H1, what matters is "in-domain SSL on CXR", not the specific objective.
- We standardize input to 224×224 (Rad-DINO native is 518) with `interpolate_pos_encoding=True`. Trades a small absolute-AUROC drop on Rad-DINO for tractable CPU compute. The Shapley analysis is invariant to constant per-regime AUROC offset.

### Backup C — "How do you handle class imbalance?"
- `class_weight="balanced"` in sklearn LogisticRegression
- Per-disease one-vs-rest probes (14 binary classifiers, 1 per pathology)
- Drop diseases with <5 train positives (Hernia is borderline at ~22 positives in 8.5k train)

### Backup D — "Patient leakage check"
- HF mirror `BahaaEldin0/NIH-Chest-Xray-14` is not patient-disjoint across upstream train/test
- We download all shards, re-split by Patient ID with a fixed seed
- Verified disjointness across 5297 train / 1135 val / 1136 test patients before running anything

### Backup E — "Is 32-subset Shapley enough?"
- Yes: with $n=5$ factors, $2^n = 32$ is the *full* enumeration → exact Shapley, no sampling error
- For larger $n$, we'd use Monte Carlo permutation sampling instead

---

## Render checklist (before printing slides)

- [ ] `results/figures_mini/macro_auroc.png` exists and is readable on projector
- [ ] `results/figures_mini/marginal_vs_baseline.png` exists
- [ ] Backup slide D's actual patient-disjointness numbers match `scripts/download_nih_subset.py` log
- [ ] Dry-run timing: aim for 11–12 minutes spoken, leaving 3+ minutes for Q&A
- [ ] Mini preview AUROC numbers transcribed into Slide 8 talking points
