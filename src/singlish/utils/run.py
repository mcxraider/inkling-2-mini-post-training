"""Validate scaffold configs before the execution backends are wired up."""

import argparse
from pathlib import Path

import yaml
from jinja2 import Environment, TemplateSyntaxError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_experiment(config_path: Path) -> dict:
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping.")
    experiment = config.get("experiment")
    if not isinstance(experiment, str) or not experiment.strip():
        raise ValueError("Expected a non-empty experiment name.")

    prompts = config.get("prompts", {})
    if not isinstance(prompts, dict):
        raise ValueError("Expected prompts to be a mapping of names to paths.")
    environment = Environment()
    for prompt_path in prompts.values():
        template = PROJECT_ROOT / prompt_path
        environment.parse(template.read_text(encoding="utf-8"), name=str(template))

    if "style_guide" in config:
        (PROJECT_ROOT / config["style_guide"]).read_text(encoding="utf-8")
    return config


def run_stage(stage: str) -> None:
    parser = argparse.ArgumentParser(description=stage)
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML")
    parser.add_argument("--check", action="store_true", help="Validate YAML and prompt files")
    args = parser.parse_args()

    try:
        config = load_experiment(args.config)
    except (OSError, TypeError, ValueError, yaml.YAMLError, TemplateSyntaxError) as exc:
        parser.error(str(exc))

    if not args.check:
        parser.error("Execution backend pending. Use --check to validate this scaffold.")
    print(f"{stage} — validated {config['experiment']}")
