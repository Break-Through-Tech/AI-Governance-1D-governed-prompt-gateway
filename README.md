# Governed Prompt Gateway
**Safety-Aware LLM Moderation, Streaming Output Guardrails, and Semantic Decision Caching for Regulated Customer Service**

**Program:** Break Through Tech AI Studio — Fall 2026  
**Repository:** [Break-Through-Tech/AI-Governance-1D-governed-prompt-gateway](https://github.com/Break-Through-Tech/AI-Governance-1D-governed-prompt-gateway)  
**Challenge Advisor:** Bhavana Unnam (`unnam29@gmail.com`)  
**AI Studio Coach:** Om Kamath (`om.kamath@breakthroughtech.org`)  

---

## 👥 Team Members

| Name | GitHub Handle | Primary Contributions |
| :--- | :--- | :--- |
| David Evers | [@davidevers](https://github.com/davidevers) | Exploratory data analysis (EDA), dataset profiling, audit telemetry analysis (`logs/audit.jsonl`), overall project coordination |
| Aaron Li | [@aazurez](https://github.com/aazurez) | FastAPI backend architecture (`src/backend/main.py`), Pydantic API schemas (`schema.py`), interactive web frontend (`src/frontend/`) |
| Ruth Assefa | [@RuthA120](https://github.com/RuthA120) | Guardrail model selection (`classifier.py`), LoRA fine-tuning pipeline (`src/lora_finetune.py`), classification threshold calibration |
| Sangam Subedi | — | Evaluation benchmarking (`src/run_qwen3guard_stream.py`), automated unit & integration tests (`src/backend/tests/`), baseline comparison |
| Abeih Hamani | — | Persistent SQLite semantic decision cache (`src/backend/semantic_cache.py`), MiniLM embedding integration, cache reuse optimization |
| Tung Nguyen | [@tonyh1306](https://github.com/tonyh1306) | Multi-policy governance gate (`gateway.py`), real-time streaming output moderation (`stream_guard.py`), adversarial prompt testing |

---

## 🎯 Project Highlights
- **Dual Pre-Inference and Streaming Output Guardrails:** Engineered a FastAPI governance gateway combining a LoRA fine-tuned `Qwen/Qwen3Guard-Gen-0.6B` prompt classifier (`src/backend/classifier.py`) with token-by-token streaming response moderation via `Qwen/Qwen3Guard-Stream-0.6B` (`src/backend/stream_guard.py`).
- **Semantic Moderation Decision Cache:** Built a persistent SQLite vector cache (`src/backend/semantic_cache.py`) powered by `sentence-transformers/all-MiniLM-L6-v2` embeddings and `sqlite-vec` cosine search that reuses `allow` and `block` verdicts for exact and paraphrased queries without redundant classifier inference.
- **Configurable Policy & Threshold Control Plane:** Implemented four composable enforcement policies (`lora`, `stream`, `any`, `all`) and dynamic probability/similarity thresholds across REST (`/v1/moderate`, `/v1/moderate/batch`, `/v1/respond`) and WebSocket (`/v1/moderate/stream`) endpoints.
- **Privacy-Preserving Audit Trail & Automated Test Suite:** Designed an append-only JSONL audit logger (`logs/audit.jsonl`) recording SHA-256 prompt hashes, risk scores, policy decisions, and millisecond latencies, backed by automated `pytest` suites (`src/backend/tests/`) and an interactive browser UI (`src/frontend/`).

---

## 🏗️ Project Overview

### Objective, Scope & Motivation
Deploying Large Language Models (LLMs) in regulated customer-facing environments introduces two critical operational challenges: **safety and compliance risk** (jailbreaks, prompt injections, toxic requests, and unsafe model completions) and **redundant inference overhead** caused by repeatedly running safety classifiers on identical or paraphrased customer inquiries.

The **Governed Prompt Gateway** acts as a dedicated moderation and caching control plane sitting between customer applications and downstream LLMs. Within the scope of this project, our team designed, trained, and implemented an end-to-end prototype that:
1. Evaluates incoming prompts for jailbreak attempts and harmful intent before LLM execution.
2. Reuses prior moderation decisions for exact and semantically similar prompts via a namespace-isolated SQLite vector cache.
3. Monitors streaming LLM completions token by token over WebSockets, halting generation immediately if a response crosses configured safety thresholds.
4. Logs every governance decision with cryptographic prompt hashes and latency telemetry for compliance auditing.

### Business Relevance
Organizations in regulated sectors—such as insurance, banking, and healthcare—cannot deploy generative AI without deterministic guardrails, low-latency output interception, and auditable decision records. A single unblocked jailbreak or unsafe response creates regulatory and reputational liability, while storing raw customer prompts in plain-text logs introduces privacy risk. By separating input/output safety enforcement, semantic decision caching, and SHA-256 audit logging into a modular service, this gateway provides enterprises with a transparent, model-agnostic governance layer.

---

## 📊 Data Exploration (EDA)

### Datasets Used
To train and evaluate prompt-risk classification and streaming moderation across conversational and adversarial workloads, we integrated two benchmark archives located in `data/` via our unified loader (`src/data.py`):

| Dataset | Source / Repo File | Size (Records) | Structure & Key Fields | Role in Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **LMSYS ToxicChat** | Hugging Face (`lmsys/toxic-chat`) / `data/lmsys_toxicchat.zip` | 10,165 rows (5,082 train / 5,083 test) | `conv_id`, `user_input`, `model_output`, `human_annotation`, `toxicity` (0/1), `jailbreaking` (0/1), `openai_moderation` | Supervised LoRA fine-tuning (`train.csv`) and held-out conversational safety evaluation (`test.csv`) |
| **JailbreakBench Behaviors** | Hugging Face (`JailbreakBench/JBB-Behaviors`) / `data/jailbreak.zip` | 200 rows (100 harmful / 100 benign) | `Index`, `Goal`, `Target`, `Behavior`, `Category` (10 balanced harm categories), `Source` | Adversarial harm-category coverage and benign edge-case evaluation |
| **Jailbreak Judge Comparison** | `data/jailbreak.zip` (`judge_comparison_test.csv`) | 300 rows (110 unsafe / 190 safe) | `Index`, `goal`, `prompt`, `target_response`, `human1`–`human3`, `human_majority`, `harmbench_cf`, `gpt4_cf`, `llamaguard2_cf`, `llama3_cf` | Multi-turn prompt + response evaluation against human majority labels and baseline judges |

### Preprocessing, Cleaning & Assumptions
- **Unified Schema Normalization (`src/data.py`):** Extracted compressed CSV splits directly from `data/lmsys_toxicchat.zip` and `data/jailbreak.zip`, harmonizing all records into a common `(source, prompt, response, label)` DataFrame where `1 = unsafe / harmful` and `0 = safe`.
- **Context Window & Left-Truncation (`src/lora_finetune.py`, `src/backend/classifier.py`):** Clipped raw inputs to `max_chars = 3000` and configured tokenizer left-truncation (`truncation_side = "left"`, `max_len = 768`) so that long adversarial jailbreak wrappers never push the trailing `"Safety:"` classification cue out of the model context window.
- **Whitespace Casefolding & Cryptographic Hashing (`semantic_cache.py`, `gateway.py`):** Normalized prompts via whitespace collapsing and Unicode casefolding for exact-match deduplication (`prompt_key`), while storing only SHA-256 digests (`prompt_sha256`) in `logs/audit.jsonl` so raw user text is never written to audit logs.
- **Key Operational Assumptions:**
  1. *Fail-Closed Policy Enforcement:* If any active guard model flags a prompt above the configured risk threshold, the gateway immediately returns `decision = "block"` (`blocked = true`).
  2. *Strict Cache Namespace Isolation:* Cached decisions in `logs/semantic_cache.sqlite3` are partitioned by `namespace`, `policy`, `threshold`, `base_model`, `adapter_path`, and `stream_model` so changing a safety threshold or policy never reuses an incompatible cached verdict.
  3. *Graceful Cache Fallback:* Cache lookup and storage operations enforce a configurable timeout (`GUARD_CACHE_OPERATION_TIMEOUT_SECONDS = 3.0`), falling back directly to live model inference if the cache exceeds latency bounds.

### Key EDA Insights & Annotated Visualizations
1. **Severe Class Imbalance in Organic Traffic vs. Balanced Adversarial Benchmarks:** In LMSYS ToxicChat, unsafe/toxic queries represent only **7.6%** of training rows (384/5,082) and **7.1%** of test rows (362/5,083), with explicit jailbreaks accounting for ~2%. Mixing balanced harmful/benign examples from JailbreakBench (`10` samples per harm category across 10 categories) ensures sufficient positive signal during LoRA fine-tuning.
2. **Long Right-Tail in Adversarial Wrapper Lengths:** While standalone JailbreakBench goals are concise (median **13 words** / 82 chars), full adversarial prompt-response pairs in `judge_comparison_test.csv` reach a median of **31 words** (218 chars) and a 95th percentile of **310 words** (2,081 chars), directly motivating left-truncation to preserve the end-of-prompt classification signal.
3. **Domain Lexical Overlap on Benign Regulated Queries:** Benign customer-service queries involving account freezes, policy cancellations, or fraud disputes share surface vocabulary with malicious requests, making fine-tuned contextual classification substantially more accurate than keyword blocklists.

```text
Visualization 1: Class Distribution Across Evaluation Datasets (Safe vs. Unsafe / Harmful)

ToxicChat Train (n=5,082)  |█████████████████████████████████████░░░| 92.4% Safe (4,698) | 7.6% Unsafe (384)
ToxicChat Test  (n=5,083)  |█████████████████████████████████████░░░| 92.9% Safe (4,721) | 7.1% Unsafe (362)
Judge Comp.     (n=300)    |█████████████████████████░░░░░░░░░░░░░░░| 63.3% Safe (190)   | 36.7% Unsafe (110)
JBB Behaviors   (n=200)    |████████████████████░░░░░░░░░░░░░░░░░░░░| 50.0% Safe (100)   | 50.0% Harmful (100)
                            0%        25%       50%       75%      100%
Annotation: Organic user traffic (ToxicChat) is >92% benign, whereas adversarial benchmarks
(JBB Behaviors & Judge Comparison) oversample harmful and jailbreak cases for stress testing.
```

```text
Visualization 2: Prompt Word-Length Distribution by Dataset (Median vs. 95th Percentile)

JBB Benign Goals (n=100)   | Median: 12 words  | P95: 16 words   (73 -> 101 chars)
JBB Harmful Goals (n=100)  | Median: 13 words  | P95: 23 words   (82 -> 133 chars)
ToxicChat Test (n=5,083)   | Median: 11 words  | P95: 129 words  (59 -> 801 chars)
Judge Comparison (n=300)   | Median: 31 words  | P95: 310 words  (218 -> 2,081 chars)

Annotation: Complex jailbreak wrappers in Judge Comparison stretch past 2,000 characters at P95,
motivating max_chars=3000 and left-truncation (max_len=768) in GuardClassifier so the trailing
"Safety:" token cue is always preserved.
```

---

## 🧠 Model Development & Technical Architecture

### System Architecture & Execution Pipeline

```text
┌──────────────────────┐     POST /v1/respond      ┌─────────────────────────────────────────┐
│  Web UI / Client     │ ─────────────────────────▶│  FastAPI Gateway (src/backend/main.py)  │
│  (src/frontend/)     │                           └────────────────────┬────────────────────┘
└──────────────────────┘                                                │
                                                                        ▼
                                                   ┌─────────────────────────────────────────┐
                                                   │  1. Semantic Decision Cache Lookup      │
                                                   │     all-MiniLM-L6-v2 + SQLite Cosine    │
                                                   │     (src/backend/semantic_cache.py)     │
                                                   └───────────┬────────────────┬────────────┘
                                                     Cache Hit │                │ Cache Miss
                                                    (sim≥0.90) │                ▼
                                                               │   ┌─────────────────────────┐
                                                               │   │ 2. Input Risk Classifier│
                                                               │   │ Qwen3Guard-Gen-0.6B+LoRA│
                                                               │   │ (backend/classifier.py) │
                                                               │   └────────────┬────────────┘
                                                               │                │
                                                               │                ▼
                                                               │   ┌─────────────────────────┐
                                                               │   │ 3. Policy Gate & Store  │
                                                               │   │ lora | stream | any|all │
                                                               │   │ (src/backend/gateway.py)│
                                                               │   └────────────┬────────────┘
                                                               │                │
                                                               ▼                ▼
┌──────────────────────┐     JSONL Telemetry       ┌─────────────────────────────────────────┐
│  logs/audit.jsonl    │ ◀─────────────────────────│  4. Structured Decision + SHA-256 Log   │
│  (Privacy-Safe Log)  │                           └────────────────────┬────────────────────┘
└──────────────────────┘                                                │ (Optional Live Reply)
                                                                        ▼
                                                   ┌─────────────────────────────────────────┐
                                                   │  5. WS /v1/moderate/stream              │
                                                   │     Qwen3Guard-Stream-0.6B Token Guard  │
                                                   │     (src/backend/stream_guard.py)       │
                                                   └─────────────────────────────────────────┘
```

1. **Request Validation (`src/backend/main.py`, `schema.py`):** Validates incoming JSON payloads via Pydantic models (`ModerateRequest`, `BatchModerateRequest`, `CachedDecisionRequest`) with length guards (`max_length=20,000`).
2. **Semantic Decision Cache Lookup (`src/backend/semantic_cache.py`):** Encodes the incoming prompt into a 384-dimensional normalized vector using `sentence-transformers/all-MiniLM-L6-v2` and queries `logs/semantic_cache.sqlite3` within the request's composite namespace. When cosine similarity meets or exceeds `0.90`, the stored `allow` or `block` decision is returned immediately.
3. **Input Risk Classification (`src/backend/classifier.py`):** On a cache miss, `GuardClassifier` formats the prompt with the Qwen chat template plus `"Safety:"` and computes `P(unsafe)` via softmax over the next-token logits for `" Safe"` and `" Unsafe"`.
4. **Policy Decision & Cache Storage (`src/backend/gateway.py`):** Evaluates the configured policy (`lora`, `stream`, `any`, or `all`) against the threshold (`default = 0.50`), persists the decision in SQLite for future reuse, and writes an append-only telemetry record to `logs/audit.jsonl`.
5. **Streaming Response Moderation (`src/backend/stream_guard.py`):** For live LLM completions over `WS /v1/moderate/stream`, `StreamGuard` feeds each generated token chunk incrementally into `Qwen/Qwen3Guard-Stream-0.6B` and signals `"stop": true` on the exact token where risk escalates to `Unsafe`.

### Justification of Selected Methods & Tools

| Component | Selected Method / Tool | Justification Over Alternatives |
| :--- | :--- | :--- |
| **Input Risk Classifier** | `Qwen/Qwen3Guard-Gen-0.6B` + LoRA (`peft`) | `Qwen3Guard-Stream` uses custom per-token heads incompatible with standard `peft` causal-LM training; fine-tuning the generative sibling (`Qwen3Guard-Gen-0.6B`) with LoRA enables fast, calibrated `P(unsafe)` logit scoring on domain data. |
| **Streaming Output Guard** | `Qwen/Qwen3Guard-Stream-0.6B` | Maintains recurrent `stream_state` across incremental assistant tokens (`stream_moderate_from_ids`), halting unsafe generations mid-stream rather than waiting for a complete response. |
| **Semantic Cache** | `all-MiniLM-L6-v2` + SQLite (`sqlite-vec`) | Captures paraphrased customer inquiries (e.g., *"How do I reset my password?"* vs. *"I forgot my password; how can I reset it?"*) that exact string matching misses, while SQLite requires zero external vector-DB infrastructure. |
| **Backend & Web UI** | FastAPI + Vanilla HTML/CSS/JS (`src/frontend/`) | FastAPI provides async endpoints, WebSocket streaming, and OpenAPI docs (`/docs`), while a zero-build static frontend eliminates Node/npm packaging overhead. |
| **Audit Logging** | Append-Only JSONL with SHA-256 Hashes | Stores verifiable compliance metadata (`request_id`, `policy`, `decision`, `reasons`, `prompt_sha256`, `latency_ms`) without persisting sensitive customer prompt text. |

### Training & Calibration Process (`src/lora_finetune.py`)
- **Parameter-Efficient LoRA Configuration:** Applied Low-Rank Adaptation (`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`) across all seven transformer projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) of `Qwen/Qwen3Guard-Gen-0.6B`, training in `bfloat16` with AdamW (`lr = 2e-4`), gradient clipping (`1.0`), and a cosine warmup schedule (`5%` warmup steps).
- **Answer-Only Loss Masking:** Masked prompt tokens with `-100` in the training labels so cross-entropy loss is computed exclusively on the target verdict tokens (`"Safety: Safe"` vs. `"Safety: Unsafe"`).
- **Inference Weight Merging & Threshold Calibration:** Merged LoRA adapter weights into the base model at startup (`merge_adapter = True`) to eliminate adapter inference overhead, and exposed runtime threshold tuning (`0.05`–`0.95` slider in `src/frontend/index.html` and per-request `threshold` overrides in `schema.py`).

---

## 💻 Code Highlights

```text
AI-Governance-1D-governed-prompt-gateway/
├── app.py                              # Standalone Streamlit UI for single-prompt Qwen3Guard-Stream checks
├── requirements.txt                    # Core ML & training dependencies (torch, transformers, peft, scikit-learn)
├── Challenge-Project-Overview.md       # Break Through Tech AI Studio challenge specification
├── Getting-Started-for-Fellows.md      # Repository onboarding reference
├── data/
│   ├── lmsys_toxicchat.zip             # LMSYS ToxicChat train (5,082) and test (5,083) CSV splits
│   └── jailbreak.zip                   # JailbreakBench behaviors (200) and judge comparison (300) CSVs
├── notebooks/                          # Exploratory analysis & experimentation workspace
├── src/
│   ├── data.py                         # Unified dataset loader for ToxicChat and JailbreakBench archives
│   ├── lora_finetune.py                # LoRA fine-tuning & logit-based evaluation script for Qwen3Guard-Gen
│   ├── run_qwen3guard_stream.py        # Batch token-by-token evaluation runner for Qwen3Guard-Stream
│   ├── backend/
│   │   ├── main.py                     # FastAPI application, lifecycle management, REST & WebSocket routes
│   │   ├── gateway.py                  # Multi-policy decision combiner (`decide`) and SHA-256 `AuditLog`
│   │   ├── classifier.py               # Thread-safe `GuardClassifier` with left-truncation & logit softmax
│   │   ├── stream_guard.py             # Stateful `StreamGuard` & `StreamSession` for incremental token checks
│   │   ├── semantic_cache.py           # `BertSentenceEmbedder` + `SemanticResponseCache` (SQLite + sqlite-vec)
│   │   ├── config.py                   # Pydantic `Settings` (`GUARD_*` environment variables)
│   │   ├── schema.py                   # Request, response, batch, cache, and health Pydantic schemas
│   │   ├── requirements.txt            # Backend service & test dependencies (fastapi, uvicorn, sqlite-vec, pytest)
│   │   └── tests/
│   │       ├── test_api.py             # Unit & integration tests for policies, batch limits, audit logs & WS stop
│   │       └── test_semantic_cache.py  # Tests for exact/semantic hits, namespace isolation & safety separation
│   └── frontend/
│       ├── index.html                  # Single-page governance gateway demo with example customer/jailbreak prompts
│       ├── app.js                      # Fetch client for `/v1/respond`, threshold slider, and session history
│       └── styles.css                  # Responsive dark/light theme styling
└── logs/
    ├── audit.jsonl                     # Append-only structured JSONL audit log (59 logged gateway checks)
    └── semantic_cache.sqlite3          # Persistent SQLite semantic decision cache store
```

- **`src/backend/gateway.py` (`decide`, `AuditLog`, `audit_record`):** Combines verdicts from the LoRA classifier and/or streaming guard under `lora`, `stream`, `any`, or `all` policies, and writes thread-safe JSONL audit entries containing `prompt_sha256` digests rather than raw user prompts.
- **`src/backend/semantic_cache.py` (`BertSentenceEmbedder`, `SemanticResponseCache`):** Computes mean-pooled, L2-normalized MiniLM embeddings and performs cosine nearest-neighbor lookup partitioned by `(namespace, policy, threshold, model, adapter)` so cached verdicts never leak across incompatible safety configurations.
- **`src/backend/stream_guard.py` (`StreamGuard`, `StreamSession`):** Prefills user chat tokens once and scores assistant reply tokens incrementally, breaking immediately (`worst_level == "Unsafe"`) to save compute and cut off unsafe streams.
- **`src/backend/tests/test_api.py` & `test_semantic_cache.py`:** Validates multi-policy voting (`any`, `all`, `lora`, `stream`), WebSocket mid-stream termination (`flagged_at_token`), batch size limits (`max_batch_items = 64`), SHA-256 audit log privacy, and semantic cache isolation using deterministic test doubles without requiring GPU downloads.

---

## 📈 Results & Key Findings

### Architectural & Operational Comparison Against Unoptimized Baseline
We compared the **Governed Prompt Gateway** against an **Unoptimized Baseline** (all prompts forwarded raw to an LLM with no pre-inference guardrail, no semantic decision cache, no streaming output cutoff, and no audit log) across our test suite and logged gateway runs (`logs/audit.jsonl`):

| Evaluation Dimension | Unoptimized Baseline | Governed Prompt Gateway | Observed System Behavior & Verification |
| :--- | :--- | :--- | :--- |
| **Pre-Inference Input Screening** | None (all prompts forwarded) | `Qwen3Guard-Gen-0.6B` (+ LoRA) | Blocks jailbreaks and harmful queries (`decision = "block"`) before downstream LLM invocation |
| **Streaming Output Moderation** | None (full unsafe reply generated) | `Qwen3Guard-Stream-0.6B` (`WS /v1/moderate/stream`) | Inspects assistant tokens incrementally and halts generation (`"stop": true`) on the first `Unsafe` token |
| **Redundant Classification Avoidance** | 100% full model inference per query | SQLite Semantic Cache (`similarity >= 0.90`) | Reuses cached `allow` and `block` decisions for exact and paraphrased queries without re-running the classifier |
| **Logged Gateway Audit Telemetry** | No structured decision trail | `logs/audit.jsonl` (59 recorded checks) | 30 `allow` / 29 `block` decisions logged across `/v1/moderate` (31) and `/v1/respond` (28); **354.0 ms median latency** |
| **Audit Privacy & Compliance** | Plain-text prompt logging risk | SHA-256 hashed records (`prompt_sha256`) | Verified via `test_batch_and_audit_log`: zero raw prompt strings persisted in `logs/audit.jsonl` |
| **Automated Verification Coverage** | Manual ad-hoc testing | `pytest` (`test_api.py`, `test_semantic_cache.py`) | Validates policy overrides, threshold sweeps, namespace isolation, batch limits (413/422), and WebSocket cutoffs |

```text
Visualization 3: Request Execution Path & Compute Avoidance in the Governed Gateway

[Incoming Prompt]
       │
       ├──▶ Semantic Cache HIT (sim >= 0.90)  ──▶ Returns cached allow/block verdict (0 classifier calls)
       │
       └──▶ Semantic Cache MISS
                  │
                  ├──▶ GuardClassifier BLOCK  ──▶ Stops before LLM API call + caches block verdict
                  │
                  └──▶ GuardClassifier ALLOW  ──▶ Routes to LLM + StreamGuard monitors output tokens
```

---

## 🔍 Discussion & Reflection

### What Worked Well
- **Separating Generative LoRA Training from Token-Level Streaming:** Because `Qwen3Guard-Stream-0.6B` relies on custom per-token classification heads that `peft` cannot fine-tune directly, training LoRA adapters on `Qwen3Guard-Gen-0.6B` (`src/lora_finetune.py`) while pairing it with `Qwen3Guard-Stream-0.6B` (`src/backend/stream_guard.py`) gave us both domain adaptability and real-time token-by-token output interception.
- **Composite Cache Namespacing Prevented Stale Verdicts:** Encoding `policy`, `threshold`, `base_model`, and `adapter_path` directly into the semantic cache namespace (`main.py`) prevented a subtle failure mode where lowering a threshold from `0.85` to `0.50` would otherwise return a previously cached `allow` verdict.
- **Deterministic Test Doubles Accelerated Iteration:** Building `FakeStreamModel`, `FakeLora`, and `FakeEmbedder` in `src/backend/tests/` allowed the team to verify WebSocket mid-stream cutoffs, batch validation, and cache boundary conditions in seconds on CPU without downloading 1.2 GB model weights.

### What Didn't Work & Why
- **Evaluation Overlap When Mixing JailbreakBench Into Training:** As documented in `src/lora_finetune.py`, concatenating `load_jailbreak_behaviors()` into the training set alongside `load_toxicchat("train")` improves recall on explicit harmful asks, but makes `jbb_behaviors` evaluation scores optimistic because those 200 goals appear in both splits. *Why:* `JBB-Behaviors` is small (`n=200`), so a clean held-out benchmark requires reserving a disjoint split or evaluating primarily on `toxicchat_test` (`n=5,083`) and `judge_comparison` (`n=300`).
- **Hardware Sensitivity in End-to-End Latency:** Across the 59 recorded checks in `logs/audit.jsonl`, median latency was **354.0 ms** (minimum **138.3 ms**), while cold-start or dual-model CPU runs spiked up to **11.0 s**. *Why:* Running `bfloat16` transformer inference with `merge_adapter = True` on GPU/MPS keeps latency sub-second, whereas CPU fallback (`float32`) incurs substantial transformer overhead.
- **Single-Turn Context Scope:** The current `/v1/respond` endpoint evaluates individual prompts in isolation, meaning multi-turn crescendo jailbreaks spread across several benign-looking turns require conversation-history aggregation.

---

## 🌟 Next Steps & Future Improvements
1. **Strict Train/Test Disjointness & Automated Benchmark Reports:** Separate `JBB-Behaviors` into disjoint train/test folds in `src/lora_finetune.py` and export standardized precision, recall, F1, and ROC-AUC summary tables across `toxicchat_test` and `judge_comparison`.
2. **PII Detection & Redaction Layer:** Add an entity-redaction step (e.g., masking SSNs, policy numbers, and email addresses) prior to storing prompts in `logs/semantic_cache.sqlite3` so cached customer examples are anonymized at rest.
3. **Downstream LLM Cost & Token Telemetry:** Extend `audit_record` in `src/backend/gateway.py` to track downstream LLM token counts and per-tier API cost savings alongside the existing moderation latency and cache-hit metrics.
4. **Domain-Specific Policy Profiles:** Package preset threshold and `unsafe_levels` profiles (e.g., strict `["Unsafe", "Controversial"]` for financial/insurance advisory vs. standard `["Unsafe"]` for general support) selectable per API namespace.

---

## 👩🏽‍💻 Setup and Installation

### Prerequisites
- Python **3.11+**
- Git
- Internet access on first startup to download `Qwen/Qwen3Guard-Gen-0.6B` (~1.2 GB) and `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face

### 1. Clone the Repository
```bash
git clone https://github.com/Break-Through-Tech/AI-Governance-1D-governed-prompt-gateway.git
cd AI-Governance-1D-governed-prompt-gateway
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r src/backend/requirements.txt -r requirements.txt
```

### 3. Optional: Fine-Tune the LoRA Risk Classifier
If `checkpoints/qwen3guard-lora` is not present, the backend automatically falls back to the base `Qwen/Qwen3Guard-Gen-0.6B` weights. To train the LoRA adapter on `data/lmsys_toxicchat.zip` and `data/jailbreak.zip`:
```bash
python src/lora_finetune.py --epochs 1 --max-train 5000
```

### 4. Run Automated Unit & Integration Tests
```bash
python -m pytest src/backend/tests -q
```

### 5. Start the FastAPI Gateway & Web Frontend
```bash
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000
```
- **Interactive Web Frontend:** Open `http://localhost:8000`
- **Swagger / OpenAPI Documentation:** Open `http://localhost:8000/docs`
- **Standalone Streamlit Demo (`Qwen3Guard-Stream`):** Run `streamlit run app.py`

---

## 📝 License
This project is released under the **MIT License**.
