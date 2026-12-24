"""Command-line interface for spsa-lns."""
from __future__ import annotations

import click


@click.group()
@click.version_option(package_name="spsa-lns")
def cli() -> None:
    pass


@cli.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--out",
    type=click.Path(file_okay=False),
    default="data/results",
    show_default=True,
    help="Directory for the resulting CSV.",
)
@click.option(
    "--runs",
    type=int,
    default=None,
    help="Override the number of Monte-Carlo runs from the config.",
)
def sweep(config: str, out: str, runs: int) -> None:
    from spsa_lns.runners import run_sweep
    run_sweep(config, out, runs_override=runs)


@cli.command("list-methods")
def list_methods_cmd() -> None:
    import spsa_lns.methods  # noqa: F401
    from spsa_lns.methods.registry import all_methods
    for name in all_methods():
        click.echo(name)


@cli.command("list-scenarios")
def list_scenarios_cmd() -> None:
    import spsa_lns.scenarios  # noqa: F401
    from spsa_lns.scenarios.registry import all_sources
    for name in all_sources():
        click.echo(name)


if __name__ == "__main__":
    cli()
