# VERDICT — Capabilities, Problem Statement & Business Value

> **One-line summary:** VERDICT measures whether your LLM judge can be trusted —
> before you trust it to measure everything else.

---

## Table of Contents

1. [The Problem This Project Solves](#1-the-problem-this-project-solves)
2. [Technical Limitations Addressed](#2-technical-limitations-addressed)
3. [Business Needs This Project Fulfills](#3-business-needs-this-project-fulfills)
4. [Full Capability Inventory](#4-full-capability-inventory)
5. [What VERDICT Cannot Do](#5-what-verdict-cannot-do)
6. [Who Should Use This](#6-who-should-use-this)

---

## 1. The Problem This Project Solves

### The Root Problem: Uncalibrated LLM Judges

LLM-as-judge is now the dominant pattern for automated evaluation of AI systems.
Teams use Claude, GPT-4, or local models to automatically score:

- RAG pipeline answer quality
- Agent task completion
- Code generation correctness
- Summarization fidelity
- Chatbot response safety

**The crisis:** almost no one measures whether those judges are actually reliable.

A judge that randomly agrees with human labels 60% of the time looks
identical to one that genuinely agrees 90% of the time — unless you compute
inter-rater agreement statistics. Teams build expensive evaluation pipelines
on judges they have never validated, producing numbers that feel rigorous
but are actually noise.

### Three Specific Failure Modes

**Failure 1 — No reliability measurement**

Cohen's kappa, the standard inter-rater agreement metric, is almost never
computed for LLM judges. Teams report raw accuracy (% matching human labels)
which conflates genuine agreement with chance agreement. A judge that always
says "pass" on a 70% pass-rate dataset will report 70% accuracy — but its
kappa is 0. Without kappa, you cannot distinguish a good judge from a
broken one.

**Failure 2 — Silent systematic biases**

LLM judges carry well-documented biases that corrupt evaluation data:

- **Position bias:** the judge prefers whichever output appears first in a
  pairwise comparison. Swap A and B — the verdict flips. Your entire
  comparative benchmark is driven by presentation order, not quality.
- **Verbosity bias:** the judge prefers longer outputs regardless of quality.
  A padded, repetitive answer beats a concise, correct one.
- **Self-enhancement bias:** a Claude judge prefers Claude outputs; a GPT
  judge prefers OpenAI outputs. Cross-model comparisons are invalid.

None of these biases are visible in aggregate accuracy metrics. They require
controlled swap experiments with significance testing to surface.

**Failure 3 — Flat agent evaluation**

Evaluating AI agents as simple pass/fail misses the structure of how agents
actually fail:

- The agent got the right answer but took 40 steps when 5 would do
  (trajectory failure — inefficiency, cost, latency)
- The agent succeeds overall but one specific tool (e.g., a web search API)
  fails 30% of the time, creating a reliability tail risk
- Component-level failures are invisible in aggregate outcome metrics

### What VERDICT Provides

VERDICT is the calibration layer that must exist between "we have an LLM judge"
and "we trust our LLM judge." It provides:

- Statistical measurement of judge reliability (kappa + confidence intervals)
- Controlled experiments detecting position, verbosity, and self-enhancement bias
- Three-tier judge architecture with cost/latency tradeoffs at each tier
- Three-level agent evaluation: outcome, trajectory, and component
- CI pipeline integration that gates deployment on judge reliability thresholds

---

## 2. Technical Limitations Addressed

These are specific engineering challenges that were identified and resolved
during development. They are documented here because they represent real
constraints in the underlying ecosystem that any team building similar
systems will encounter.

### 2.1 NaN Cohen's Kappa (Degenerate Judge Output)

**Problem:** When an LLM judge labels every example with the same class
(e.g., always "pass"), sklearn's `cohen_kappa_score` returns `NaN` rather
than raising an exception. This NaN propagates silently through downstream
formatting and storage, corrupting reports.

**Resolution:** VERDICT wraps the kappa computation with `math.isnan` detection.
A degenerate all-same-class result is mapped to `kappa = 0.0` with a
"degenerate_labels" rationale. This is the correct semantic: a judge that
never disagrees with itself provides zero inter-rater signal, not perfect
agreement.

**Why it matters for business:** An unconfigured or broken judge that labels
everything the same will produce a 0.0 kappa in the report and fail the CI
gate, rather than silently passing with a NaN that nobody checks.

---

### 2.2 Removed scipy API (`binom_test` → `binomtest`)

**Problem:** `scipy.stats.binom_test` was removed in scipy 1.11+. Code using
the old API raises `ImportError` with no fallback, silently breaking bias
detection in modern Python environments.

**Resolution:** VERDICT uses `scipy.stats.binomtest` (the current API) with
a graceful fallback to the old API for environments running scipy < 1.11.
This ensures the bias lab runs correctly across scipy versions without
requiring users to pin a specific version.

---

### 2.3 LLM Client Credential Errors at Import Time

**Problem:** Instantiating `anthropic.AsyncAnthropic()` or `openai.AsyncOpenAI()`
at module import time raises an exception if no API key is set, even in
environments where that provider is never used. This means importing the
provider module in a test or CLI context requires all API keys to be present
even when testing a completely different provider.

**Resolution:** All SDK clients are constructed lazily inside `_get_client()`,
called only at the first `complete()` invocation. Importing any provider
module is always safe regardless of environment variable state.

---

### 2.4 OpenTelemetry Span Breaking on `typer.Exit`

**Problem:** The OTel `span()` context manager was implemented with
`@contextmanager`, which does not propagate `BaseException` subclasses
(like `typer.Exit`, `SystemExit`, `KeyboardInterrupt`) correctly out of
a `with` block. CLI commands that called `raise typer.Exit(0)` inside a span
would silently swallow the exit, hanging the process.

**Resolution:** `span()` was rewritten to manually call `__enter__` and
`__exit__` on the underlying OTel span, with explicit `BaseException`
re-raising. `typer.Exit` now propagates correctly through the tracing layer.

---

### 2.5 No Stable Async Groq SDK

**Problem:** Groq has no stable async Python SDK. Using the `groq` package
as a hard dependency forces users who don't use Groq to install an unstable
library, and environments where it's absent raise `ImportError` at runtime.

**Resolution:** `GroqProvider` attempts to import the `groq` package but
falls back to raw `httpx.AsyncClient` calls against the Groq REST API if
the package is unavailable. The `groq` package is listed as an optional
dependency in `pyproject.toml`. Teams that only use Anthropic/OpenAI/Ollama
never need it installed.

---

### 2.6 sklearn `UndefinedMetricWarning` Noise in CI

**Problem:** sklearn emits `UndefinedMetricWarning` when computing per-class
precision/recall for classes with zero support in the judge's predictions.
This fills CI logs with warnings that look like errors, causing teams to
either ignore all warnings or incorrectly suppress real issues.

**Resolution:** `warnings.filterwarnings("ignore", category=UndefinedMetricWarning)`
is applied only around the specific sklearn calls inside `CalibrationEngine`,
not globally. Warnings from all other code remain visible.

---

## 3. Business Needs This Project Fulfills

### 3.1 AI Product Teams — Judge Validation Before Launch

**Need:** Before shipping a feature that uses LLM evaluation (automated
grading, content moderation scoring, code review), validate that the judge
is reliable enough to trust.

**What VERDICT provides:**
- Kappa score showing judge reliability against human-labeled holdout set
- 95% bootstrap confidence interval on kappa (is the reliability estimate itself stable?)
- Pass/fail CI gate blocking deployment if kappa drops below project threshold
- Per-class breakdown showing whether the judge is asymmetrically bad
  (e.g., reliable on "pass" but misses "fail" at 40% recall)

**Business outcome:** Prevents shipping features backed by unreliable eval
pipelines that produce false confidence metrics in production dashboards.

---

### 3.2 ML/AI Research Teams — Reproducible Benchmark Integrity

**Need:** Academic and applied research teams publishing LLM evaluation results
need to demonstrate that their judge is not systematically biased, and that
reported metrics are reproducible.

**What VERDICT provides:**
- Prompt versioning via SHA-1 hash of every judge prompt template — any
  prompt change is automatically detectable in stored judgment records
- Seeded bootstrap CI computation produces identical results across runs
  given the same dataset and seed
- Krippendorff's alpha as an alternative to kappa for ordinal scales and
  datasets with missing labels
- Bias lab reports (position, verbosity, self-enhancement) that can be
  included in paper methodology sections

**Business outcome:** Benchmark results are defensible. Reviewers can ask
"did you check for position bias?" and the answer is a quantified p-value,
not "we don't think so."

---

### 3.3 DevOps / MLOps Teams — LLM Quality Gates in CI/CD

**Need:** As LLM-powered features proliferate, teams need automated quality
checkpoints in their deployment pipelines — the same way unit tests gate
code quality.

**What VERDICT provides:**
- `verdict gate --min-kappa 0.7` exits with code 1 when judge reliability
  drops below threshold, blocking CI from proceeding
- Reusable GitHub Actions workflow (`verdict-gate.yml`) that any downstream
  repo can wire in with two lines of YAML
- Historical calibration data in SQLite allows trend analysis — detecting
  gradual judge degradation over time (e.g., after a model version update)
- shields.io-compatible `badge.json` for README badges showing live kappa

**Business outcome:** Judge degradation (from model updates, prompt drift, or
distribution shift in agent outputs) is caught automatically before it
reaches production users.

---

### 3.4 Compliance & Risk Teams — Bias Audit Trail

**Need:** Regulated industries (finance, healthcare, hiring) using LLM
evaluation must demonstrate that automated scoring systems do not exhibit
systematic bias. "We tested it and it seemed fine" is not sufficient.

**What VERDICT provides:**
- Quantified position bias: flip rate + binomial p-value. If p < 0.05,
  the system exhibits statistically significant position-dependent judgment.
- Quantified verbosity bias: identifies whether the judge systematically
  favors longer outputs — a proxy for how many legitimate short correct
  answers are being penalized.
- Self-enhancement bias: identifies whether judges from a specific model
  family favor their own outputs — relevant when using a vendor's model to
  judge that same vendor's outputs.
- All bias records persisted to SQLite with timestamps, judge model, and
  dataset identifiers — auditable history.

**Business outcome:** Compliance documentation can include specific bias
measurements with statistical confidence levels, not qualitative assertions.

---

### 3.5 Agent Development Teams — Deep Agent Performance Analysis

**Need:** Teams building multi-step AI agents need to understand not just
whether the agent succeeded, but how efficiently it operated and which
components are the reliability bottlenecks.

**What VERDICT provides:**
- **Outcome evaluation:** binary pass/fail against human label or LLM judge
- **Trajectory evaluation:** step efficiency score (minimum possible steps ÷
  actual steps), backtracking rate, revisit rate — identifying agents that
  find the right answer via an expensive path
- **Component evaluation:** per-tool error rates across all tool calls in a
  run — identifies which specific tools (web search, code execution, API
  calls) are failing and at what rate
- Aggregated results across multiple eval runs to track agent improvement
  as prompts and models are updated

**Business outcome:** Instead of "the agent's pass rate went from 72% to 79%,"
teams can say "the pass rate improvement came from fixing the web search tool
(error rate dropped from 28% to 8%); trajectory efficiency is still low at
0.4, indicating the prompt is causing unnecessary backtracking."

---

### 3.6 Cost-Conscious Teams — Three-Tier Judge Architecture

**Need:** Running every evaluation through a frontier LLM (Claude, GPT-4)
is expensive. Teams need a way to use cheap/free checks for obvious cases
and reserve expensive inference for genuinely ambiguous ones.

**What VERDICT provides:**

| Tier | Judge | Cost | Latency | Use Case |
|------|-------|------|---------|----------|
| L0 | Deterministic rules | Free | <1ms | JSON validity, regex match, length check, tool-call presence |
| L1 | Local Ollama model | Inference cost only (GPU/CPU) | 1–10s | Semantic quality, no data leaves the machine |
| L2 | Frontier Claude/GPT/Groq | API cost | 0.5–5s | Nuanced pairwise judgment, complex rubrics |

The orchestrator routes to the cheapest tier that can definitively judge
the output. L0 failures escalate to L1; L1 unavailability escalates to L2.

**Business outcome:** For a dataset where 40% of outputs fail obvious
structural checks (malformed JSON, too short), those cases are judged at
zero cost. Only the remaining 60% consume inference budget.

---

### 3.7 Privacy-First / Air-Gapped Deployments

**Need:** Organizations handling sensitive data (patient records, legal
documents, financial data) cannot send agent outputs to cloud LLM APIs
for evaluation.

**What VERDICT provides:**
- L0 tier is fully local, pure Python, no network
- L1 tier uses Ollama — fully local inference, no data leaves the machine
- SQLite storage — no external database required
- The full calibration pipeline (calibrate + bias + evaluate + report +
  gate) runs entirely offline when configured for L0/L1

**Business outcome:** LLM evaluation is available to teams operating in
air-gapped environments or subject to data residency requirements.

---

## 4. Full Capability Inventory

### 4.1 Provider Layer

| Capability | Detail |
|---|---|
| Anthropic Claude support | AsyncAnthropic, tenacity retries on 429/500, cost table |
| OpenAI GPT support | AsyncOpenAI, lazy client construction, cost table |
| Ollama local model support | httpx to localhost:11434, availability check, any pulled model |
| Groq support | groq SDK or raw httpx fallback, optional dependency |
| Unified response format | `LLMResponse`: content, model, tokens, latency_ms, cost_usd |
| Latency measurement | `_Timer` context manager wraps every `complete()` call |
| Cost estimation | Per-model cost table, defaults to 0 for unknown models |
| Registry pattern | `get_provider(name, model, api_key)` single factory call |

### 4.2 Judge Layer

| Capability | Detail |
|---|---|
| L0 JSON validation | `json.loads()` with ValueError catch, configurable |
| L0 regex matching | `re.search(pattern, output)`, pattern in JudgeConfig |
| L0 tool-call presence | `"tool_use" in output` check |
| L0 minimum length | `len(output) >= min_length` check |
| L0 confidence | Always 1.0, always synchronous, never raises |
| L1 local judge | Delegates to FrontierJudge with OllamaProvider |
| L1 availability guard | `is_available()` before every L1 call; escalates to L2 |
| L2 pairwise mode | "VERDICT: A" or "VERDICT: B" structured output |
| L2 pointwise mode | "SCORE: 1-5" structured output |
| L2 binary mode | "VERDICT: pass" or "VERDICT: fail" structured output |
| Prompt versioning | SHA-1 hash of template stored in every JudgeOutput |
| Robust parsing | Regex extraction, tolerates preamble and footnotes |
| Parse error handling | Returns label="fail", rationale="parse_error", never raises |
| Semaphore concurrency | Configurable max concurrent judge calls |
| SQLite persistence | Every JudgeOutput persisted to `judgments` table |

### 4.3 Calibration Layer

| Capability | Detail |
|---|---|
| Cohen's kappa | Exact match to sklearn.metrics.cohen_kappa_score |
| NaN kappa guard | All-same-class degenerate case → 0.0, not NaN |
| Bootstrap 95% CI | 1000 resamples, seeded (default seed=42) |
| Krippendorff's alpha | Handles ordinal scales and missing labels |
| Per-class precision | Per-label precision via sklearn classification_report |
| Per-class recall | Per-label recall |
| Per-class F1 | Per-label F1 |
| Confusion matrix | Full matrix as list[list[int]] |
| Historical records | All calibration runs stored in SQLite with timestamps |
| Kappa trend | Multiple runs build a trend line visible in HTML report |

### 4.4 Bias Lab

| Capability | Detail |
|---|---|
| Position bias detection | Swap A/B in pairwise pairs; count verdict flips |
| Position bias significance | `binomtest(flips, n, p=0.5)` → p-value |
| Verbosity bias detection | Pad one output to 2x length; count longer-wins |
| Verbosity bias significance | `binomtest(longer_wins, n, p=0.5)` |
| Self-enhancement detection | Compare own-family vs other-family win rates |
| Self-enhancement significance | `binomtest(own_wins, n, p=0.5)` |
| Configurable threshold | Default p < 0.05; adjustable per experiment |
| Determinism | Fixed numpy seed → identical results across runs |
| SQLite persistence | BiasRecord per experiment stored with timestamp |

### 4.5 Agent Evaluation Layer

| Capability | Detail |
|---|---|
| Outcome evaluation | Binary pass/fail via human label or LLM judge |
| Outcome confidence | Judge confidence propagated to EvalResultRecord |
| Trajectory step count | Total tool calls in the run |
| Trajectory efficiency score | min_steps ÷ actual_steps (0 to 1.0) |
| Backtracking detection | Same tool + same input within 3 steps = backtrack |
| Revisit rate | Fraction of steps that are revisits |
| Component error grouping | Tool calls grouped by tool_name |
| Per-tool error rate | errors ÷ total_calls per tool |
| EvalRun tracking | Dataset, config, timestamp per evaluation batch |
| Historical aggregation | Multiple EvalRuns tracked for trend analysis |

### 4.6 Data Layer

| Capability | Detail |
|---|---|
| JSONL ingestion | Auto-detects, loads field-mapped records |
| CSV ingestion | Auto-detects, loads with header mapping |
| Format auto-detection | `load_dataset()` picks JSONL or CSV from extension |
| Label extraction | `extract_labels(records, field)` for arbitrary label fields |
| Dataset splitting | Train/test split with configurable ratio |
| SQLite schema | Example, Label, Judgment, CalibrationRecord, BiasRecord, EvalRun, EvalResultRecord |
| Lazy engine | DB connection created only on first access |

### 4.7 CLI

| Command | Description |
|---|---|
| `verdict calibrate` | Run calibration: loads dataset, runs judge, computes kappa + CI + alpha |
| `verdict bias` | Run bias lab: position, verbosity, self-enhancement experiments |
| `verdict evaluate` | Run agent evaluation: outcome + trajectory + component scoring |
| `verdict report` | Generate HTML + JSON + badge from latest calibration results |
| `verdict gate` | Exit 0 if kappa ≥ threshold, exit 1 if below — CI gate |
| `verdict dashboard` | Start FastAPI dashboard on localhost:8000 |
| `verdict version` | Print version |

All commands support `--help` for full option listing.

### 4.8 Reporting & Dashboard

| Capability | Detail |
|---|---|
| HTML report | Jinja2-rendered, standalone, no external CDN dependencies |
| Kappa trend chart | Chart.js inline — historical kappa across calibration runs |
| Confusion matrix table | HTML table with counts and percentages |
| Per-class breakdown | Precision/recall/F1 per label in HTML table |
| Bias flags | Color-coded (red = detected, green = clean) per bias type |
| JSON report | Machine-readable full calibration record |
| Badge JSON | shields.io endpoint format: label, message, color |
| FastAPI dashboard | Live web dashboard with auto-refresh |
| Rich CLI output | Formatted panels and tables in terminal output |
| OpenTelemetry tracing | Self-instrumentation; spans for every calibration run |

### 4.9 CI/CD Integration

| Capability | Detail |
|---|---|
| GitHub Actions CI | `.github/workflows/ci.yml` — test + gate on every PR |
| Reusable workflow | `.github/workflows/verdict-gate.yml` — `on: workflow_call` |
| Downstream integration | Any repo can use `uses: premchand916/verdict-llms/.github/workflows/verdict-gate.yml` |
| Configurable threshold | `inputs: min_kappa` passed to the reusable workflow |
| Exit code contract | Gate exits 0 (pass) or 1 (fail) — standard CI signal |

### 4.10 Deployment

| Capability | Detail |
|---|---|
| Docker image | uv-based, Python 3.11, exposes port 8000 |
| Default entrypoint | `verdict dashboard` — starts web UI |
| CLI entrypoint | `verdict` command installed via `pyproject.toml` entry_point |
| Local-first | Entire pipeline runs offline with L0/L1 judges and SQLite |
| Air-gap compatible | No required external network calls for L0/L1 pipeline |
| Python 3.11+ | Compatible with 3.11 and 3.12 |

---

## 5. What VERDICT Cannot Do

These are documented boundaries — not gaps to be filled later, but honest
scope limits to set correct expectations.

| Limitation | Detail |
|---|---|
| No label generation | VERDICT calibrates against human labels; it does not help you create them |
| No multi-turn eval | Evaluation is per-response, not across conversation history |
| No prompt optimization | Tells you kappa is low; does not suggest how to fix the judge prompt |
| No PostgreSQL | SQLite only; not suitable for high-concurrency shared deployments |
| No streaming eval | Judge calls are complete-response only; no mid-generation assessment |
| No vision/audio | Text-only inputs and outputs; no multimodal agent evaluation |
| Bias needs scale | Binomial tests are low-power with fewer than ~30 examples per experiment |
| Cost table drifts | Token prices are hardcoded; cost estimates become inaccurate as pricing changes |

---

## 6. Who Should Use This

| Role | Primary Use |
|---|---|
| **AI Engineer** | Validate a judge before wiring it into an automated eval pipeline |
| **ML Researcher** | Produce auditable, bias-checked benchmark results |
| **MLOps Engineer** | Add a kappa gate to the model deployment pipeline |
| **AI Product Manager** | Understand which agent components are failing and at what rate |
| **Compliance Officer** | Generate quantified bias reports for regulated LLM deployments |
| **Security/Red Team** | Validate that the judge used in red-teaming is itself reliable |

---

*Project: VERDICT — LLM-Judge Calibration & Agent Evaluation Platform*
*Branch: `claude/verdict-eval-platform-swollo`*
*Repository: `premchand916/verdict-llms`*
