"""Command line: driftdiff compare old.csv new.csv"""

from __future__ import annotations

import math
import webbrowser
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from driftdiff import __version__
from driftdiff.compare import compare as run_compare

app = typer.Typer(add_completion=False, help="See what changed between two versions of a dataset.")
console = Console()

SEVERITY_STYLE = {"major": "bold red", "moderate": "yellow", "stable": "green", "n/a": "dim"}


class OutputFormat(str, Enum):
    text = "text"
    json = "json"
    html = "html"


@app.callback()
def main() -> None:
    """driftdiff: schema, null, category and distribution changes between two datasets."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command("compare")
def compare_cmd(
    old: Path = typer.Argument(..., exists=True, dir_okay=False, help="Old dataset (CSV, TSV or Parquet)."),
    new: Path = typer.Argument(..., exists=True, dir_okay=False, help="New dataset (CSV, TSV or Parquet)."),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Write the report to this file (.html or .json picks the format)."
    ),
    fmt: Optional[OutputFormat] = typer.Option(
        None, "--format", "-f", help="text, html or json. Default: from --out, else text."
    ),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report in your browser."),
    key: Optional[str] = typer.Option(None, "--key", "-k", help="Join key for row-level diffs."),
    threshold: float = typer.Option(0.1, "--threshold", "-t", help="PSI at or above which a column counts as drifted."),
    ignore: Optional[str] = typer.Option(None, "--ignore", help="Comma-separated columns to skip."),
    sample: Optional[int] = typer.Option(None, "--sample", help="Max rows per side used for drift tests."),
    fail_on_drift: bool = typer.Option(
        True, "--fail-on-drift/--no-fail-on-drift", help="Exit with code 1 when drift is found (for CI)."
    ),
) -> None:
    """Compare OLD and NEW and report what changed."""
    ignore_cols = [c.strip() for c in ignore.split(",") if c.strip()] if ignore else None
    try:
        result = run_compare(old, new, key=key, ignore=ignore_cols, threshold=threshold, sample=sample)
    except (ValueError, ImportError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2)

    fmt = fmt or _format_from_path(out)

    if fmt is OutputFormat.json:
        text = result.to_json(out)
        if out is None:
            typer.echo(text)
        else:
            console.print(f"Wrote JSON report to {out}")
    elif fmt is OutputFormat.html:
        out = out or Path("driftdiff-report.html")
        result.to_html(out)
        console.print(result.summary_text())
        console.print(f"\nWrote HTML report to [bold]{out}[/bold]")
        if open_report:
            webbrowser.open(out.resolve().as_uri())
    else:
        _print_text(result)
        if out is not None:
            out.write_text(result.summary_text() + "\n", encoding="utf-8")

    if fail_on_drift and result.has_drift:
        raise typer.Exit(code=1)


def _format_from_path(out: Optional[Path]) -> OutputFormat:
    suffix = out.suffix.lower() if out else ""
    if suffix in {".html", ".htm"}:
        return OutputFormat.html
    if suffix == ".json":
        return OutputFormat.json
    return OutputFormat.text


def _print_text(result) -> None:
    console.print(f"[bold]driftdiff[/bold]  rows {result.rows_old:,} -> {result.rows_new:,}"
                  + ("  (drift tests on a sample)" if result.sampled else ""))
    console.print()
    console.print(result.summary_text())
    console.print()

    table = Table(title="Per-column drift (worst first)")
    table.add_column("column")
    table.add_column("kind")
    table.add_column("PSI", justify="right")
    table.add_column("severity")
    table.add_column("nulls old -> new", justify="right")
    table.add_column("note")
    nulls = {m.column: m for m in result.missing}
    for c in result.columns:
        m = nulls.get(c.column)
        psi = "" if math.isnan(c.psi) else f"{c.psi:.3f}"
        style = SEVERITY_STYLE.get(c.severity, "")
        table.add_row(
            c.column,
            c.kind,
            psi,
            f"[{style}]{c.severity}[/{style}]" if style else c.severity,
            f"{m.old_pct:.1%} -> {m.new_pct:.1%}" if m else "",
            c.note,
        )
    console.print(table)

    verdict = "[bold red]Drift found[/bold red]" if result.has_drift else "[green]No drift above threshold[/green]"
    console.print(f"{verdict} (threshold PSI {result.threshold})")


if __name__ == "__main__":  # pragma: no cover
    app()
