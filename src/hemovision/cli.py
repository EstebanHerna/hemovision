from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(help="HemoVision: early bacterial growth detection in blood cultures")
console = Console()

MAX_SEQUENCE_FRAMES = 2000


@app.command()
def analyze(
    sequence_dir: Path = typer.Argument(..., help="Directory of ordered time-lapse frames"),
    control_std: float = typer.Option(0.01, help="Control baseline signal std for onset"),
) -> None:
    """Analyze a directory of time-lapse frames and report growth onset."""
    import cv2

    from hemovision.classification.onset import detect_growth_onset
    from hemovision.features.timeseries import build_series

    if not sequence_dir.is_dir():
        console.print(f"[red]Not a directory:[/red] {sequence_dir}")
        raise typer.Exit(code=1)

    paths = sorted(sequence_dir.glob("*.png"))
    if len(paths) > MAX_SEQUENCE_FRAMES:
        console.print(
            f"[yellow]Using the first {MAX_SEQUENCE_FRAMES} of {len(paths)} frames[/yellow]"
        )
        paths = paths[:MAX_SEQUENCE_FRAMES]

    frames = []
    for i, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is not None:
            frames.append((float(i * 30), image))

    if not frames:
        console.print("[red]No PNG frames found in directory[/red]")
        raise typer.Exit(code=1)

    series = build_series(sequence_dir.name, frames)
    result = detect_growth_onset(series, control_baseline_std=control_std)

    if result.detected:
        console.print(f"[green]Growth detected[/green] at {result.onset_minutes:.0f} minutes")
    else:
        console.print("[yellow]No growth signal detected[/yellow]")


@app.command()
def version() -> None:
    console.print("HemoVision v0.1.0")


if __name__ == "__main__":
    app()
