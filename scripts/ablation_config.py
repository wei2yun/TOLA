"""Write one training configuration to stdout, with a separate output path."""
import argparse
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def build(name, overrides):
    cfg = yaml.safe_load((CONFIGS / "tola_train.yaml").read_text())
    for group, values in overrides.items():
        for key, value in values.items():
            if key not in cfg[group]:
                raise ValueError(f"Unknown option: {group}.{key}")
            cfg[group][key] = value
    cfg["output"]["root"] = f"outputs/ablations/{name}"
    return cfg


def main():
    variants = yaml.safe_load((CONFIGS / "ablation_matrix.yaml").read_text())["training"]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=sorted(variants))
    name = cli.parse_args().name
    print(yaml.safe_dump(build(name, variants[name]), sort_keys=False), end="")


if __name__ == "__main__":
    main()
