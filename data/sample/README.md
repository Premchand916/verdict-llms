# Sample Dataset

25 human-labeled examples across factual, coding, science, and creative categories.

Each example has:
- `id`: unique identifier
- `prompt`: the input prompt
- `candidate_a`: the LLM response to evaluate
- `reference`: gold answer (optional)
- `human_label`: `pass` or `fail` (ground truth for calibration)
- `source_model`: which model produced the response (for self-enhancement bias detection)
- `metadata`: category and difficulty tags

Labels use deliberate mix: ~72% pass, ~28% fail, from multiple model families (gpt-4, gpt-3.5, claude).
