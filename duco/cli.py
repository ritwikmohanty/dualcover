"""Command-line entry point: ``duco run``."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from duco.agent import MissingInputError, run
from duco.agent.trace import TraceEvent
from duco.llm.gemini import LLMUnavailable
from duco.models import inr

app = typer.Typer(add_completion=False, help="DuCO-Agent: dual coverage coordination of benefits.")
console = Console()

STYLE = {"start": "bold cyan", "tool": "white", "decision": "green", "retry": "yellow", "fallback": "yellow",
         "loop": "bold magenta", "warning": "red", "end": "dim"}
ICON = {"start": "▶", "tool": "🔧", "decision": "✔", "retry": "↻", "fallback": "⤵", "loop": "⟲", "warning": "⚠",
        "end": "·"}


def _print_event(ev: TraceEvent) -> None:
    if ev.kind == "end":
        return
    console.print(f"[{STYLE[ev.kind]}]{ICON[ev.kind]} {escape(f'[{ev.node}]')} {escape(ev.message)}[/]")


def _is_input_or_setup_error(exc: BaseException) -> bool:
    import pytesseract
    from pdfminer.pdfparser import PDFSyntaxError

    try:
        from pdfplumber.utils.exceptions import PdfminerException
    except ImportError:  # older pdfplumber
        PdfminerException = PDFSyntaxError  # noqa: N806
    return isinstance(exc, OSError | ValueError | pytesseract.TesseractNotFoundError | PdfminerException
                      | PDFSyntaxError)


def _one_line(exc: BaseException) -> str:
    return " ".join(f"{type(exc).__name__}: {exc}".split())[:300]


@app.callback()
def main() -> None:
    """DuCO-Agent CLI."""


@app.command("run")
def run_cmd(
    inputs: Path = typer.Option(Path("inputs"), help="Folder with the four input files."),
    out: Path = typer.Option(Path("outputs"), help="Output folder."),
    mode: str = typer.Option(None, help="auto | online | offline (default: DUCO_MODE or auto)."),
    quiet: bool = typer.Option(False, help="Hide the live agent trace."),
) -> None:
    """Run the full agent on the input folder."""
    try:
        state = run(inputs, out, mode=mode, on_event=None if quiet else _print_event)
    except MissingInputError as exc:
        console.print(f"[red]✗ {escape(str(exc))}[/]")
        raise typer.Exit(code=2) from exc
    except LLMUnavailable as exc:
        console.print(f"[red]✗ Gemini unavailable: {escape(str(exc))} (use --mode offline or set GEMINI_API_KEY)[/]")
        raise typer.Exit(code=2) from exc
    except Exception as exc:  # unreadable/corrupt input, missing OCR engine, bad configuration
        if not _is_input_or_setup_error(exc):
            raise
        console.print(f"[red]✗ Could not process the inputs: {escape(_one_line(exc))}[/]")
        raise typer.Exit(code=2) from exc

    console.rule(f"[bold]Result: {state.status}")
    if state.status == "needs_human_review":
        for r in state.review_reasons:
            console.print(f"[red]• {r}")
        raise typer.Exit(code=3)
    table = Table(title="Coordination of Benefits")
    for col in ("Claim", "Billed", "Primary", "Secondary", "Patient pays"):
        table.add_column(col, justify="right" if col != "Claim" else "left")
    for r in state.results:
        table.add_row(f"{r.patient.title()}: {r.kind.replace('_', ' ')}", inr(r.billed),
                      f"Plan {r.primary.plan_id}: {inr(r.primary.paid)}",
                      f"Plan {r.secondary.plan_id}: {inr(r.secondary.paid)}" if r.secondary else "None",
                      inr(r.patient_pays))
    console.print(table)
    console.print(f"[bold green]Family out-of-pocket: {inr(state.family_oop)}[/]  "
                  f"(without coordination: {inr(state.baseline)})")
    for name, path in state.outputs.items():
        console.print(f"  {name}: {path}")


if __name__ == "__main__":
    app()
