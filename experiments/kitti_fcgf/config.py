import argparse
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).with_name("configs") / "default.yaml"


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def load_config(filename):
    with filename.open() as stream:
        return yaml.safe_load(stream)
