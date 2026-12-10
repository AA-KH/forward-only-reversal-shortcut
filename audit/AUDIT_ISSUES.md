# Audit of the original study (manuscript of 27 Oct 2026; code at commit `fb098d4`)

Scope: the manuscript *"Forward-Only Fine-Tuning Induces a Reversal Asymmetry in GPT-2: Behavioural and
Mechanistic Evidence Across Three Model Scales"* (`Reversal Asymmetry Aaradhya Khanna.docx`) and the
repository <https://github.com/AA-KH/Reversal-Curse-Mechanisms> at `fb098d4`. The local copy `Paper1/src`
is byte-identical to `fb098d4` (`diff -rq`); only README/docs/figures differ. No model checkpoints were
released, so every model was retrained.

Severity: **Critical** = invalidates a headline number or claim; **Major** = changes interpretation or
makes a claim unsupported; **Minor** = reporting/reproducibility.

## 0. Transcription check
All behavioural numbers in manuscript Tables 1–3 were recomputed from the committed CSVs
(`results/*/tables/eval_*.csv`) and match exactly (e.g. SFT reverse 9.33 / 64.00 / 40.00 %; replicate
table; 658 reverse errors = 423 head + 235 empty). The problems below are therefore methodological,
not clerical.

## 1. Implementation defects

| # | Issue | Evidence | Severity |
|---|---|---|---|
| 1.1 | **First answer token never supervised.** `RelationDataset` masks `len(tokenize("…A: "))` positions; the trailing space is a separate token in the prompt but merges into the first answer token in the full sequence, so the mask covers the first answer token. | `tests/test_core.py` reproduces the original code: the first answer token is dropped in **350/350** training examples. | Critical |
| 1.2 | **BOS mismatch between behaviour and mechanism.** HF training/evaluation never prepend BOS; TransformerLens 1.17 `to_tokens` prepends BOS by default (`default_prepend_bos=True`). All patching/DLA/ablation ran on a different input distribution from the one the models were trained and evaluated on. | `transformer_lens/HookedTransformerConfig.py:206` (v1.17.0). | Major |
| 1.3 | **Released ablation code cannot produce the reported exact-match ablation numbers.** `attention_ablation.py` calls `run_icl_evaluation` → `evaluate_exact_match` → `model.generate(..., pad_token_id=...)` on a `HookedTransformer`; in TL 1.17.0 `generate()` accepts neither `pad_token_id` nor `**kwargs` → `TypeError`. Provenance of manuscript Tables 11, 13, 14 (ICL ablated) is unverifiable. | TL 1.17.0 `HookedTransformer.generate` signature (inspected from the wheel). | Major |
| 1.4 | **Checkpoint selection.** 110 optimizer steps, evaluation/saving every 100 steps, `load_best_model_at_end=True` ⇒ the "final model" is the step-100 checkpoint of a 110-step schedule. Several runs were not converged (forward exact match 61.3–100 %). | `src/sft/train.py`; manuscript §3.4. | Major |
| 1.5 | **Order-dependent demonstration sampling.** `random.sample` on a global RNG in file order ⇒ demonstrations differ across models and conditions; comparisons are unpaired; the k=1 replay for Medium failed. | `src/icl/evaluate_icl.py`. | Minor |
| 1.6 | **R1 forward template inconsistent with the fact** ("What is [t] the capital of?" for "[h] is the capital of [t]"). | `data/generate_entities.py`. | Major (for R1) |
| 1.7 | **Undocumented / stale artifacts**: `wrong_label_controls.csv` (script missing; 5.78 % vs 0 % reported), `attention_ablation_sft.csv`, `base_dla.csv`, `sft_dla.csv`; Medium "epoch ablation" files come from a different, unrecorded run. | repository listing. | Minor |

## 2. Design and inference problems

| # | Issue | Consequence | Severity |
|---|---|---|---|
| 2.1 | **"Position-based rule" claim untested.** In every original prompt the head is simultaneously the first entity of the fact, the agent/subject role, and the forward answer. Errors equal to the head cannot distinguish a positional rule from a role rule. | Central interpretive claim unsupported. Requires a fact-order manipulation (added: tail-first paraphrases). | Major |
| 2.2 | **Base-model zero-shot baseline is a format artefact.** Base GPT-2 scores 0 % exact match because it continues the sentence (e.g. "Gasoz is the capital of the city of Gas"); measured for Medium only. "Fine-tuning raises reverse accuracy from zero" conflates learning the answer format with retrieval. | Needs a format-free metric (added: two-way forced choice over the two fact entities) and all scales. | Major |
| 2.3 | **Cross-model activation patching.** Clean = pre-trained model with demonstrations, corrupted = fine-tuned model zero-shot with filler text. Weights and prompt both differ; the analysis cannot attribute effects to demonstrations. Metric is a single target logit (not a logit difference). | Patching conclusions not interpretable as "where demonstration information enters". | Major |
| 2.4 | **Unnormalised DLA** (final LayerNorm scale omitted) compared **across prompts** with different residual norms. | Cross-condition DLA differences may be scale artefacts. | Major |
| 2.5 | **Inconsistent metrics.** Ablations score "top-1 token = first target token"; behaviour uses exact match. 850 names have only 360 distinct first tokens and 39/75 test targets share a first token with another entity. | Ablation and behavioural numbers not comparable. | Major |
| 2.6 | **Circular head selection.** Ablated heads are the top-10 by mean DLA on the 75 *test* items, then evaluated on the same items; zero-ablation (off-distribution); no random-head control; a fixed 10 heads is 6.9 / 2.6 / 1.4 % of heads across scales; Large at 100 % ceiling. | "Effect shrinks with scale" not interpretable. | Major |
| 2.7 | **MLP ablations on the pre-trained model** while all other comparisons concern fine-tuned models; ranges not depth-matched; zero-ablation of 13 consecutive layers; no general-capability control. | Results uninformative about the fine-tuned models. | Major |
| 2.8 | **Induction-head classification**: threshold 0.40 chosen post hoc; scores computed only for the 10 selected heads (no null distribution); repeated-token sequences without BOS. | Cannot support enrichment claims. | Minor–Major |
| 2.9 | **Wrong-label control** replaces labels by an out-of-vocabulary string ("ZXQFVB"); cannot separate copying from label-space effects or genuine retrieval. | Control does not test the stated question. | Major |
| 2.10 | **Statistics.** 75 test items, five relations; per-run bootstrap CIs ignore seed variance; scaling claims from one run per scale; Cohen's dz on binary differences; no correction across the behavioural test family; mechanistic analyses on one checkpoint per scale with N = 27–68 eligible items selected by an outcome-dependent filter. | Under-powered and selection-dependent. | Major |
| 2.11 | **Probing analysis** (since excluded by the author): 75 classes × 1 example, train-set evaluation. | Correctly excluded. | — |

## 3. Status of original claims after reconstruction
See `AUDIT_REPORT.md` §3 (filled in from the corrected experiments).
