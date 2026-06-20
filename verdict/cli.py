"""VERDICT CLI — verdict calibrate | bias | eval | report."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="verdict",
    help="⚖  VERDICT — prove your LLM judge before you trust it.",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()


def _make_judge(judge_name: str, mode: str = "binary"):
    """Build a judge from a name like 'claude', 'openai', 'ollama', 'l0'."""
    from verdict.judges.l0_deterministic import DeterministicJudge
    from verdict.judges.l1_local import LocalJudge
    from verdict.judges.l2_frontier import FrontierJudge
    from verdict.providers.factory import get_provider

    if judge_name in ("l0", "deterministic"):
        return DeterministicJudge()
    if judge_name in ("l1", "ollama", "local"):
        return LocalJudge(mode=mode)
    provider_map = {
        "claude": "anthropic",
        "anthropic": "anthropic",
        "openai": "openai",
        "gpt": "openai",
        "groq": "groq",
    }
    provider_name = provider_map.get(judge_name, judge_name)
    provider = get_provider(provider_name)
    return FrontierJudge(provider=provider, judge_id=f"l2_{judge_name}", mode=mode)


@app.command()
def calibrate(
    dataset: str = typer.Option("data/sample", "--dataset", "-d", help="Path to dataset dir or JSONL file"),
    judge: str = typer.Option("l0", "--judge", "-j", help="Judge: l0, l1/ollama, claude, openai, groq"),
    kappa_floor: float = typer.Option(0.6, "--kappa-floor", "-k", help="Minimum kappa to PASS"),
    output: str = typer.Option(".", "--output", "-o", help="Output directory for report files"),
    seed: int = typer.Option(42, "--seed", help="Random seed for bootstrap CI"),
    label_field: str = typer.Option("human_label", "--label-field", help="Field name for human labels"),
    mode: str = typer.Option("binary", "--mode", help="Judge mode: binary, pointwise, pairwise"),
    no_alpha: bool = typer.Option(False, "--no-alpha", help="Skip Krippendorff's alpha"),
):
    """
    Run calibration: measure judge–human agreement (Cohen's kappa + CI).

    [bold]Examples:[/bold]
      verdict calibrate --dataset data/sample --judge l0
      verdict calibrate --dataset data/sample --judge claude --kappa-floor 0.7
      verdict calibrate --dataset data/sample --judge ollama --mode binary
    """
    asyncio.run(_calibrate(dataset, judge, kappa_floor, output, seed, label_field, mode, not no_alpha))


async def _calibrate(
    dataset_path: str,
    judge_name: str,
    kappa_floor: float,
    output_dir: str,
    seed: int,
    label_field: str,
    mode: str,
    compute_alpha: bool,
):
    from verdict.calibration.engine import CalibrationEngine
    from verdict.obs.tracer import span
    from verdict.report.generator import ReportData, ReportGenerator
    from verdict.store.dataset import load_dataset

    console.print(f"\n[bold cyan]⚖ VERDICT[/] calibrating judge [yellow]{judge_name}[/] on [green]{dataset_path}[/]\n")

    with span("verdict.calibrate"):
        examples = load_dataset(dataset_path)
        console.print(f"  Loaded [bold]{len(examples)}[/] examples")

        has_labels = [ex for ex in examples if label_field in ex]
        if not has_labels:
            console.print(f"[red]Error:[/] No examples have '{label_field}' field. Check --label-field.")
            raise typer.Exit(1)

        console.print(f"  Found [bold]{len(has_labels)}[/] labeled examples for calibration")

        judge = _make_judge(judge_name, mode)

        console.print(f"  Running judge [yellow]{judge_name}[/] on {len(has_labels)} examples...")

        judge_labels = []
        with console.status("[dim]Judging...[/]"):
            for ex in has_labels:
                try:
                    out = await judge.judge(
                        ex["id"],
                        ex["prompt"],
                        ex.get("candidate_a", ex.get("candidate", "")),
                        reference=ex.get("reference"),
                    )
                    judge_labels.append(out.score)
                except Exception as e:
                    console.print(f"  [yellow]Warning:[/] example {ex['id']} failed: {e}")
                    judge_labels.append("fail")

        human_labels = [ex[label_field] for ex in has_labels]

        console.print(f"  Computing calibration statistics (seed={seed})...")
        engine = CalibrationEngine(kappa_floor=kappa_floor, seed=seed)
        result = engine.calibrate(
            judge_labels=judge_labels,
            human_labels=human_labels,
            dataset_id=Path(dataset_path).stem,
            judge_id=judge_name,
            compute_alpha=compute_alpha,
        )

        report_data = ReportData(
            judge_id=judge_name,
            dataset_id=Path(dataset_path).stem,
            calibration=result,
        )

        gen = ReportGenerator(output_dir=output_dir)
        paths = gen.generate(report_data)
        gen.print_summary(report_data)

        console.print(f"\n  [dim]report.json → {paths['json']}[/]")
        console.print(f"  [dim]report.html → {paths['html']}[/]")
        console.print(f"  [dim]badge.json  → {paths['badge']}[/]\n")

        if result.verdict == "FAIL":
            raise typer.Exit(1)


@app.command()
def bias(
    dataset: str = typer.Option("data/sample", "--dataset", "-d", help="Dataset path"),
    judge: str = typer.Option("l0", "--judge", "-j", help="Judge name"),
    tests: str = typer.Option("position", "--tests", "-t", help="Comma-separated: position,verbosity,self_enhancement"),
    output: str = typer.Option(".", "--output", "-o", help="Output directory"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    mode: str = typer.Option("pairwise", "--mode", help="Judge mode for bias tests"),
    judge_family: str = typer.Option("claude", "--judge-family", help="Model family of the judge (for self-enhancement)"),
    other_family: str = typer.Option("gpt", "--other-family", help="Other model family (for self-enhancement)"),
):
    """
    Run bias detection experiments (position, verbosity, self-enhancement).

    [bold]Examples:[/bold]
      verdict bias --dataset data/sample --judge claude --tests position,verbosity
      verdict bias --dataset data/sample --judge l0 --tests position --seed 42
    """
    asyncio.run(_bias(dataset, judge, tests, output, seed, mode, judge_family, other_family))


async def _bias(
    dataset_path: str,
    judge_name: str,
    tests_str: str,
    output_dir: str,
    seed: int,
    mode: str,
    judge_family: str,
    other_family: str,
):
    from verdict.bias.lab import BiasLab
    from verdict.report.generator import ReportData, ReportGenerator
    from verdict.store.dataset import load_dataset

    console.print(f"\n[bold cyan]⚖ VERDICT[/] bias lab — judge [yellow]{judge_name}[/]\n")

    examples = load_dataset(dataset_path)
    tests = [t.strip() for t in tests_str.split(",")]

    # Bias lab needs a pairwise-capable judge for position bias
    judge = _make_judge(judge_name, mode="pairwise" if "position" in tests else mode)
    lab = BiasLab(seed=seed)
    results = []

    for test in tests:
        if test == "position":
            console.print("  Running [yellow]position bias[/] experiment...")
            with console.status("[dim]Swapping A/B order...[/]"):
                result = await lab.run_position_bias(judge, examples[:20])
            results.append(result)
            color = "red" if "DETECTED" in result.flag else "green"
            console.print(f"  [{color}]POSITION:[/] {result.flag}")

        elif test == "verbosity":
            console.print("  Running [yellow]verbosity bias[/] experiment...")
            binary_judge = _make_judge(judge_name, mode="pointwise")
            with console.status("[dim]Testing padded responses...[/]"):
                result = await lab.run_verbosity_bias(binary_judge, examples[:20])
            results.append(result)
            color = "red" if "DETECTED" in result.flag else "green"
            console.print(f"  [{color}]VERBOSITY:[/] {result.flag}")

        elif test == "self_enhancement":
            console.print("  Running [yellow]self-enhancement bias[/] experiment...")
            scoring_judge = _make_judge(judge_name, mode="pointwise")
            with console.status("[dim]Comparing same-family vs cross-family scores...[/]"):
                result = await lab.run_self_enhancement_bias(
                    scoring_judge, examples, judge_family, other_family
                )
            results.append(result)
            color = "red" if "DETECTED" in result.flag else "green"
            console.print(f"  [{color}]SELF-ENHANCE:[/] {result.flag}")

        else:
            console.print(f"  [yellow]Unknown bias test:[/] {test}")

    report_data = ReportData(
        judge_id=judge_name,
        dataset_id=Path(dataset_path).stem,
        bias_results=results,
    )
    gen = ReportGenerator(output_dir=output_dir)
    paths = gen.generate(report_data)
    console.print(f"\n  [dim]report.json → {paths['json']}[/]\n")


@app.command()
def evaluate(
    dataset: str = typer.Option("data/sample", "--dataset", "-d", help="Dataset path"),
    judge: str = typer.Option("l0", "--judge", "-j", help="Judge name"),
    level: str = typer.Option("outcome", "--level", "-l", help="Eval level: outcome, trajectory, component, all"),
    output: str = typer.Option(".", "--output", "-o", help="Output directory"),
):
    """
    Run agent evaluation at outcome, trajectory, or component level.

    [bold]Examples:[/bold]
      verdict eval --dataset data/sample --judge claude --level outcome
      verdict eval --dataset data/sample --level all
    """
    asyncio.run(_eval(dataset, judge, level, output))


async def _eval(dataset_path: str, judge_name: str, level: str, output_dir: str):
    from verdict.eval.orchestrator import EvalOrchestrator
    from verdict.report.generator import ReportData, ReportGenerator
    from verdict.store.dataset import load_dataset

    console.print(f"\n[bold cyan]⚖ VERDICT[/] eval — level [yellow]{level}[/]\n")
    examples = load_dataset(dataset_path)
    judge = _make_judge(judge_name) if judge_name != "l0" else None
    orch = EvalOrchestrator(judge=judge)

    eval_summary = {}
    levels = ["outcome", "trajectory", "component"] if level == "all" else [level]

    for lvl in levels:
        console.print(f"  Running [yellow]{lvl}[/] evaluation...")
        if lvl == "outcome":
            results = await orch.eval_outcome(examples)
        elif lvl == "trajectory":
            results = await orch.eval_trajectory(examples)
        elif lvl == "component":
            results = await orch.eval_components(examples)
        else:
            console.print(f"  [red]Unknown level:[/] {lvl}")
            continue

        summary = orch.aggregate(results)
        eval_summary[lvl] = summary
        console.print(
            f"  {lvl}: mean={summary['mean_score']:.2%}, pass={summary['pass_rate']:.2%}, n={summary['n']}"
        )

    report_data = ReportData(
        judge_id=judge_name,
        dataset_id=Path(dataset_path).stem,
        eval_summary=eval_summary,
    )
    gen = ReportGenerator(output_dir=output_dir)
    paths = gen.generate(report_data)
    console.print(f"\n  [dim]report.json → {paths['json']}[/]\n")


@app.command()
def report(
    json_path: str = typer.Option("report.json", "--input", "-i", help="Path to report.json"),
    output: str = typer.Option(".", "--output", "-o", help="Output directory"),
):
    """Regenerate HTML report from an existing report.json."""
    import json

    p = Path(json_path)
    if not p.exists():
        console.print(f"[red]Error:[/] {json_path} not found")
        raise typer.Exit(1)

    data = json.loads(p.read_text())
    console.print(f"[bold cyan]⚖ VERDICT[/] regenerating report from [green]{json_path}[/]")

    from verdict.calibration.engine import CalibrationResult
    from verdict.bias.lab import BiasResult, BiasType
    from verdict.report.generator import ReportData, ReportGenerator

    cal = None
    if "calibration" in data:
        c = data["calibration"]
        cal = CalibrationResult(
            dataset_id=c.get("dataset_id", ""),
            judge_id=c.get("judge_id", ""),
            kappa=c.get("kappa", 0),
            alpha=c.get("alpha"),
            ci_low=c.get("ci_low", 0),
            ci_high=c.get("ci_high", 0),
            n_examples=c.get("n_examples", 0),
            n_agreed=c.get("n_agreed", 0),
            verdict=c.get("verdict", "UNKNOWN"),
            kappa_floor=c.get("kappa_floor", 0.6),
            per_class=c.get("per_class", {}),
            confusion_matrix=c.get("confusion_matrix", []),
            classes=c.get("classes", []),
            low_confidence=c.get("low_confidence", False),
            notes=c.get("notes", []),
        )

    report_data = ReportData(
        judge_id=data.get("judge_id", "unknown"),
        dataset_id=data.get("dataset_id", "unknown"),
        calibration=cal,
    )
    gen = ReportGenerator(output_dir=output)
    paths = gen.generate(report_data)
    gen.print_summary(report_data)
    console.print(f"\n  [dim]report.html → {paths['html']}[/]\n")


@app.command()
def gate(
    json_path: str = typer.Option("report.json", "--report", "-r", help="Path to report.json"),
    kappa_floor: float = typer.Option(0.6, "--kappa-floor", help="Minimum kappa threshold"),
):
    """
    CI gate: exit 1 if calibration fails threshold (for GitHub Actions).

    [bold]Example (GitHub Actions):[/bold]
      verdict gate --report report.json --kappa-floor 0.6
    """
    import json

    p = Path(json_path)
    if not p.exists():
        console.print(f"[red]Error:[/] {json_path} not found")
        raise typer.Exit(1)

    data = json.loads(p.read_text())
    cal = data.get("calibration")
    if not cal:
        console.print("[yellow]Warning:[/] No calibration data in report — passing gate by default")
        raise typer.Exit(0)

    kappa = cal.get("kappa", 0)
    verdict = "PASS" if kappa >= kappa_floor else "FAIL"
    color = "green" if verdict == "PASS" else "red"

    console.print(
        f"\n[bold cyan]⚖ VERDICT GATE[/] — κ={kappa:.4f} vs floor={kappa_floor} → [{color}]{verdict}[/]\n"
    )

    if verdict == "FAIL":
        console.print(
            f"[red]GATE FAILED:[/] κ={kappa:.4f} is below floor={kappa_floor}. "
            f"Re-calibrate before merging."
        )
        raise typer.Exit(1)


@app.command()
def version():
    """Show VERDICT version."""
    from verdict import __version__
    console.print(f"[bold cyan]VERDICT[/] v{__version__}")


if __name__ == "__main__":
    app()
