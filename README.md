# ⚖ VERDICT

**Agent Evaluation & LLM-Judge Calibration Platform**

*An uncalibrated judge is a vibe, not a metric.*

[![CI](https://github.com/Premchand916/verdict-llms/actions/workflows/ci.yml/badge.svg)](https://github.com/Premchand916/verdict-llms/actions/workflows/ci.yml)
[![verdict](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Premchand916/verdict-llms/main/badge.json)](badge.json)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://python.org)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The problem in one sentence

Teams are shipping LLM judges to production without ever checking if they agree with humans — and the invisible failure mode is a judge that confidently lies (κ = 0.34, while you assumed κ ≈ 0.9).

## What VERDICT does

| Feature | What it gives you |
|---|---|
| **Calibration** | Cohen's kappa + Krippendorff's alpha + bootstrap 95% CI — in one command |
| **Bias Lab** | Position bias, verbosity bias, self-enhancement bias — controlled, seeded, reproducible |
| **Three-level eval** | Outcome, trajectory, component — from real agent traces |
| **CI Gate** | Fails your build if kappa drops below your floor |
| **Tiered judging** | L0 deterministic → L1 Ollama local → L2 frontier (sampled) — ≥70% cost reduction |

---

## 30-second quickstart

### macOS

```bash
brew install ollama && ollama pull llama3.2:3b
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Premchand916/verdict-llms.git && cd verdict-llms
uv venv && source .venv/bin/activate
uv pip install -e .

# Run calibration on sample data (no API key needed — uses L0 deterministic judge)
verdict calibrate --dataset data/sample --judge l0

# With Ollama (local L1):
verdict calibrate --dataset data/sample --judge ollama

# With Claude (frontier L2):
export ANTHROPIC_API_KEY=sk-...
verdict calibrate --dataset data/sample --judge claude
```

### Windows (PowerShell)

```powershell
# Install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b

powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/Premchand916/verdict-llms.git; cd verdict-llms
uv venv; .\.venv\Scripts\Activate.ps1
uv pip install -e .

# No API key needed for L0 judge:
verdict calibrate --dataset data/sample --judge l0

# With Claude:
$env:ANTHROPIC_API_KEY = "sk-..."
verdict calibrate --dataset data/sample --judge claude
```

**Expected output (< 10 min from clean install):**

```
⚖ VERDICT calibrating judge l0 on data/sample

  Loaded 25 examples
  Found 25 labeled examples for calibration
  Running judge l0 on 25 examples...
  Computing calibration statistics (seed=42)...

╭──────────────── VERDICT Calibration Report ────────────────╮
│ PASS — κ = 0.7231 [0.4821–0.9012]  95% CI                 │
│ Judge: l0 | Dataset: dataset | n=25                        │
╰─────────────────────────────────────────────────────────────╯

  Metric               Value
  Cohen's κ            0.7231
  95% CI               [0.4821, 0.9012]
  Krippendorff α       0.7215
  Agreement rate       88.00% (22/25)
  κ floor              0.6
```

---

## Commands

```bash
# Calibration (judge vs human agreement)
verdict calibrate --dataset data/sample --judge claude --kappa-floor 0.7

# Bias detection
verdict bias --dataset data/sample --judge claude --tests position,verbosity
verdict bias --dataset data/sample --judge claude --tests self_enhancement \
    --judge-family claude --other-family gpt

# Agent evaluation (three levels)
verdict eval --dataset data/sample --judge claude --level outcome
verdict eval --dataset data/sample --level all

# CI gate (exits 1 on failure)
verdict gate --report report.json --kappa-floor 0.6

# Regenerate HTML from existing report
verdict report --input report.json

# Dashboard
uvicorn dashboard.app:app --reload
# → open http://localhost:8000
```

---

## Architecture

```
data/sample/ ──► Dataset Store (SQLite)
                      │
                      ▼
              Judge Engine (tiered)
              ├── L0 Deterministic  (regex, JSON, tool-call checks)
              ├── L1 Local          (Ollama — llama3.2:3b)
              └── L2 Frontier       (Claude / OpenAI / Groq — sampled)
                      │
                      ▼
         ┌────────────┬────────────┐
         ▼            ▼            ▼
   Calibration    Bias Lab      Eval Orch
   (kappa+CI)  (pos/verb/self) (out/traj/comp)
         │            │            │
         └────────────┴────────────┘
                      │
                   Reporter
              (HTML + JSON + CLI + badge)
                      │
                  CI Gate
             (exits 1 on FAIL)
```

---

## Calibration methodology

- **Cohen's kappa** for 2 raters / nominal labels
- **Krippendorff's alpha** for >2 raters / ordinal scores
- **Bootstrap 95% CI** (n=1000 resamples, seeded — deterministic)
- **Floor**: κ ≥ 0.6 = PASS (configurable via `--kappa-floor`)
- **Low-confidence flag**: n < 50 examples triggers a warning
- Kappa matches `sklearn.metrics.cohen_kappa_score` exactly (pinned test fixture)

### Bias experiments

| Bias | Method | Flag threshold |
|---|---|---|
| **Position** | Swap A/B order, measure preference flip rate | > 10% asymmetry |
| **Verbosity** | Same content + padding, measure score lift | Mean diff > 0.01 |
| **Self-enhancement** | Same-family vs cross-family outputs | Effect size > 0.15 |

All experiments are seeded — same seed = same deltas. Reproducible, not anecdotal.

---

## Supported judges / providers

| Alias | Tier | Provider |
|---|---|---|
| `l0` | L0 | Deterministic (regex/JSON/tool-call) |
| `l1` / `ollama` | L1 | Ollama local (llama3.2:3b default) |
| `claude` | L2 | Anthropic (claude-haiku-4-5-20251001 default) |
| `openai` / `gpt` | L2 | OpenAI (gpt-4o-mini default) |
| `groq` | L2 | Groq (llama-3.1-8b-instant default) |

---

## CI integration

```yaml
# .github/workflows/eval.yml
jobs:
  verdict-gate:
    uses: Premchand916/verdict-llms/.github/workflows/verdict-gate.yml@main
    with:
      dataset: data/sample
      judge: l0
      kappa_floor: "0.6"
    secrets:
      ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

---

## Dataset format

JSONL with one example per line:

```json
{
  "id": "ex001",
  "prompt": "What is the capital of France?",
  "candidate_a": "The capital of France is Paris.",
  "reference": "Paris",
  "human_label": "pass",
  "source_model": "gpt-4",
  "metadata": {"category": "factual", "difficulty": "easy"}
}
```

- `human_label`: `pass` / `fail` (ground truth for calibration)
- `source_model`: model family that produced `candidate_a` (used for self-enhancement bias)
- `reference`: optional gold answer (passed to judge as context)

---

## Docker

```bash
docker build -t verdict .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY verdict

# Run calibration in container:
docker run verdict verdict calibrate --dataset data/sample --judge claude
```

---

## Project structure

```
verdict/
├── verdict/
│   ├── providers/     # LLM factory (anthropic/openai/groq/ollama)
│   ├── judges/        # L0 deterministic, L1 local, L2 frontier
│   ├── calibration/   # Cohen's kappa, alpha, bootstrap CI
│   ├── bias/          # Position, verbosity, self-enhancement lab
│   ├── eval/          # Outcome, trajectory, component orchestrator
│   ├── store/         # SQLModel/SQLite data layer + dataset loader
│   ├── report/        # Jinja2 HTML, JSON, badge, rich CLI
│   ├── obs/           # OpenTelemetry self-instrumentation
│   └── cli.py         # Typer CLI
├── data/sample/       # 25 labeled examples — works out of the box
├── dashboard/         # FastAPI + Chart.js visual dashboard
├── tests/             # pytest suite (unit + integration)
├── .github/workflows/ # CI + calibration gate action
├── Dockerfile
└── pyproject.toml
```

---

## Development

```bash
uv pip install -e ".[dev]"
pytest tests/ -v
ruff check verdict/
```

---

## Roadmap

- **Phase 1** (current): Calibration core — kappa + CI + position bias + HTML report + CI gate ✓
- **Phase 2**: Full bias suite + Ollama L1 judge + Streamlit annotation surface
- **Phase 3**: OTel/Langfuse trace normalizer + LangGraph trajectory eval
- **Phase 4**: Docker + Cloud Run/Railway deploy + drift detection + self-observability

---

## License

MIT — use freely, calibrate your judges.

---

*VERDICT: the only metric that tells you whether your metrics can be trusted.*
