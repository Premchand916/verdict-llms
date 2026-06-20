"""Report generator — HTML, JSON, CLI summary, badge."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape


@dataclass
class ReportData:
    judge_id: str
    dataset_id: str
    calibration: Any = None
    bias_results: list[Any] = field(default_factory=list)
    eval_summary: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] | None = None
    generated_at: str = field(default_factory=lambda: datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))


class ReportGenerator:
    """Renders reports in multiple formats."""

    def __init__(self, output_dir: str | Path = ".") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(self, report: ReportData) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        paths["json"] = self._write_json(report)
        paths["html"] = self._write_html(report)
        paths["badge"] = self._write_badge(report)
        return paths

    def _write_json(self, report: ReportData) -> Path:
        data: dict[str, Any] = {
            "judge_id": report.judge_id,
            "dataset_id": report.dataset_id,
            "generated_at": report.generated_at,
        }
        if report.calibration:
            data["calibration"] = report.calibration.to_dict()
        if report.bias_results:
            data["bias"] = [b.to_dict() for b in report.bias_results]
        if report.eval_summary:
            data["eval"] = report.eval_summary

        path = self.output_dir / "report.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def _write_html(self, report: ReportData) -> Path:
        try:
            env = Environment(
                loader=PackageLoader("verdict", "report/templates"),
                autoescape=select_autoescape(["html"]),
            )
            env.globals["enumerate"] = enumerate
            tmpl = env.get_template("report.html.j2")
            html = tmpl.render(report=report)
        except Exception:
            html = self._fallback_html(report)

        path = self.output_dir / "report.html"
        path.write_text(html, encoding="utf-8")
        return path

    def _fallback_html(self, report: ReportData) -> str:
        cal = report.calibration
        rows = ""
        if cal:
            rows = f"""
            <tr><td>Judge</td><td>{report.judge_id}</td></tr>
            <tr><td>Dataset</td><td>{report.dataset_id}</td></tr>
            <tr><td>Cohen's κ</td><td>{cal.kappa:.4f}</td></tr>
            <tr><td>95% CI</td><td>[{cal.ci_low:.4f}, {cal.ci_high:.4f}]</td></tr>
            <tr><td>Agreement</td><td>{cal.agreement_rate:.2%}</td></tr>
            <tr><td>Verdict</td><td><strong>{cal.verdict}</strong></td></tr>
            """
        return f"""<!DOCTYPE html><html><body style="font-family:monospace;padding:2rem">
        <h1>VERDICT Report</h1><p>{report.generated_at}</p>
        <table border="1" cellpadding="8">{rows}</table>
        </body></html>"""

    def _write_badge(self, report: ReportData) -> Path:
        if report.calibration:
            kappa = report.calibration.kappa
            verdict = report.calibration.verdict
            color = "brightgreen" if verdict == "PASS" else "red"
            label = f"kappa={kappa:.3f}"
        else:
            color = "lightgrey"
            label = "uncalibrated"
            verdict = "unknown"

        badge_data = {
            "schemaVersion": 1,
            "label": "verdict",
            "message": f"{verdict} {label}",
            "color": color,
        }
        path = self.output_dir / "badge.json"
        path.write_text(json.dumps(badge_data), encoding="utf-8")
        return path

    def print_summary(self, report: ReportData) -> None:
        try:
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table

            console = Console()
            cal = report.calibration

            if cal:
                color = "green" if cal.verdict == "PASS" else "red"
                console.print(
                    Panel(
                        f"[bold {color}]{cal.verdict}[/] — κ = {cal.kappa:.4f}  CI [{cal.ci_low:.4f}, {cal.ci_high:.4f}] 95%",
                        title="[bold]VERDICT Calibration Report[/]",
                        subtitle=f"Judge: {report.judge_id} | Dataset: {report.dataset_id} | n={cal.n_examples}",
                        border_style=color,
                    )
                )

                table = Table(show_header=True, header_style="bold cyan")
                table.add_column("Metric", style="cyan")
                table.add_column("Value", style="white")
                table.add_row("Cohen's κ", f"{cal.kappa:.4f}")
                table.add_row("95% CI", f"[{cal.ci_low:.4f}, {cal.ci_high:.4f}]")
                if cal.alpha is not None:
                    table.add_row("Krippendorff α", f"{cal.alpha:.4f}")
                table.add_row("Agreement rate", f"{cal.agreement_rate:.2%} ({cal.n_agreed}/{cal.n_examples})")
                table.add_row("κ floor", str(cal.kappa_floor))
                if cal.low_confidence:
                    table.add_row("[yellow]Warning[/]", f"Low confidence (n={cal.n_examples} < 50)")
                console.print(table)

                for note in cal.notes:
                    console.print(f"  → {note}", style="dim")

            if report.bias_results:
                console.print("\n[bold]Bias Lab[/]")
                for b in report.bias_results:
                    style = "red" if "DETECTED" in b.flag or "ANTI-" in b.flag else "green"
                    console.print(f"  [{style}]{b.bias_type.upper()}[/]: {b.flag}")

            if report.eval_summary:
                console.print("\n[bold]Eval Results[/]")
                for level, summary in report.eval_summary.items():
                    console.print(
                        f"  {level}: {summary['mean_score']:.2%} mean score, "
                        f"{summary['pass_rate']:.2%} pass rate, n={summary['n']}"
                    )

        except ImportError:
            # Rich not available — plain text
            cal = report.calibration
            print("\n=== VERDICT CALIBRATION REPORT ===")
            print(f"Judge:   {report.judge_id}")
            print(f"Dataset: {report.dataset_id}")
            if cal:
                print(f"κ:       {cal.kappa:.4f} [{cal.ci_low:.4f}–{cal.ci_high:.4f}]")
                print(f"Verdict: {cal.verdict}")
            for b in report.bias_results:
                print(f"Bias [{b.bias_type}]: {b.flag}")
