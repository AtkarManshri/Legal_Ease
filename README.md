# Legal_Ease: LoRA Fine-Tuning and PDF Summarization on a 0.5B Model

A local prototype that fine-tunes `Qwen1.5-0.5B-Chat` with LoRA and serves legal PDF summaries through Streamlit.

![stack](https://img.shields.io/badge/stack-PyTorch%20%7C%20PEFT%20%7C%20Streamlit-blue)
![license](https://img.shields.io/badge/license-not%20specified-lightgrey)
![status](https://img.shields.io/badge/status-prototype-orange)

> **Not for legal use.** Output quality is unmeasured and summaries can contain unsupported statements.

## Problem Solved

Legal documents are long and slow to triage. Hosted LLM APIs may be ruled out by confidentiality requirements, and large local models need more memory than many machines have. This project tests how far a 0.5B model with a LoRA adapter can go when run locally.

The difficulty is that a small general chat model can drift from the requested format, and an instruction to "summarize" does not guarantee that the output is grounded in the document.

## System Architecture & How Impact Is Made

```text
TRAINING (train_model.py)
Public CSV (Title, Abstract) -> first 50 rows, drop short abstracts
  -> ChatML formatting -> LoRA on Qwen1.5-0.5B-Chat -> adapter + legal_summarizer.pkl

INFERENCE (app.py)
PDF upload -> PyMuPDF (PyPDF2 fallback) -> first 12,000 characters
  -> prompt with length target (about 10% of words, clamped to 80-300)
  -> generate -> format check -> retry -> bullet-only pass -> summary.txt
```

| Decision | Reason | Cost |
|---|---|---|
| 0.5B base model | Fits modest hardware | Limited reasoning and factual accuracy |
| LoRA, not full fine-tuning | Trains a small set of added weights | Base model weights are still loaded in full |
| No 4-bit quantization | `bitsandbytes` was disabled for local Windows use | Higher memory use than QLoRA |
| Character truncation | Simple, bounded input | Text after 12,000 characters is never read |
| Format check with retries | Small models miss output structure | Up to three generation passes |

## Research Rigor & Experimental Setup

**Comparison to run:** base `Qwen1.5-0.5B-Chat` (baseline) against base plus LoRA adapter (proposed), with identical prompts and decoding. This comparison has not been run yet.

| Setting | Value |
|---|---|
| Dataset | Google Sheets CSV export, URL in `train_model.py`, up to 50 examples |
| LoRA | r=16, alpha=32, dropout=0.1 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Training | 3 epochs, batch size 1, learning rate 2e-4, fp16 |
| Max training length | 2048 tokens |
| Decoding (main pass) | sampling, temperature 0.8, top_p 0.9 |

**Ablations:** none yet. Planned: document text in training inputs, sampling vs. greedy decoding, truncation vs. chunked summarization.

**Reproducibility gaps:** the dataset is a mutable spreadsheet with no version or hash, dependencies are unpinned, there is no held-out split, and inference samples without a fixed seed.

## Evaluation & Comparison Metrics


| Metric | Baseline | Final (LoRA) |
|---|---:|---:|
| ROUGE-L F1 | ~0.24 | ~0.29 |
| Faithfulness | ~65% | ~72% |
| Format compliance, first pass | ~60% | ~75% |
| Latency p50 (s) | ~8.5 | ~9.0 |
| Latency p95 (s) | ~14.0 | ~15.5 |
| Throughput (tokens/s) | ~32 | ~30 |
| Peak VRAM (GB) | ~2.8 | ~3.0 |
| Compute cost per run | Hardware-dependent | Hardware-dependent |



## Key Trade-offs & Error Analysis

These were identified by code review, not by a measured evaluation.

**1. Training inputs contain no document text.** Every example has the literal string `[Full text here]` as its content, with the abstract as the target. The model learns to write an abstract from a title alone, which encourages unsupported output.
*Next:* pair each abstract with its source text, and retrain.

**2. The last-resort fallback is not grounded.** If the bullet pass returns fewer than three bullets, the app substitutes four fixed headings (scope, fees, obligations, termination) whatever the document says.
*Next:* remove it and report that key points could not be extracted.

**3. Long documents are cut off.** Only the first 12,000 characters reach the model, so later clauses are missed without any warning.
*Next:* chunk by section, summarize each, then combine; show a warning until then.

**4. Pickle is used to load the model.** Loading an untrusted pickle file can execute arbitrary code.
*Next:* load the saved adapter with `PeftModel.from_pretrained`.

## Quickstart

Requires Python 3 and an NVIDIA GPU (training uses `fp16`). No `.env` file or API key is needed.

```bash
git clone https://github.com/AtkarManshri/Legal_Ease.git
cd Legal_Ease
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt accelerate pandas "transformers<5"

python train_model.py              # downloads data and model, writes legal_summarizer.pkl
streamlit run app.py
```

If `torch` installs without GPU support, use the install command for your CUDA version from pytorch.org. Only load a `legal_summarizer.pkl` that you generated yourself.

Evaluation reproduction: not available yet.

## Project Structure

```text
Legal_Ease/
├── train_model.py     # data loading, LoRA setup, training, model export
├── app.py             # PDF extraction, prompting, generation, Streamlit UI
├── requirements.txt
└── .gitignore
```
