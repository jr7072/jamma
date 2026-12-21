import argparse
import os
import sys
from typing import Optional

from jamma.config import JAMMA_REGISTRY_PATH
from jamma.models.registration import register_model
from jamma.models.registry import ModelRegistry


def create_model(modelfile_path: str, name: Optional[str]):
    try:
        with open(modelfile_path, "r") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Error: File {modelfile_path} not found.")
        sys.exit(1)

    if not name:
        # Default name from filename
        name = (
            os.path.basename(modelfile_path)
            .replace(".modelfile", "")
            .replace("Modelfile", "default")
        )

    # Register straight into the registry file: no server required
    registry = ModelRegistry(JAMMA_REGISTRY_PATH)
    try:
        register_model(registry, name, content)
    except ValueError as e:
        print(f"Error creating model: {e}")
        sys.exit(1)

    print(f"Successfully created model: {name}")


def main():
    parser = argparse.ArgumentParser(description="Jamma CLI")
    subparsers = parser.add_subparsers(dest="command")

    create_parser = subparsers.add_parser(
        "create", help="Create a new model from a Modelfile"
    )
    create_parser.add_argument("path", help="Path to the Modelfile")
    create_parser.add_argument(
        "--name", help="Name of the model (e.g. model:version)", default=None
    )

    args = parser.parse_args()

    if args.command == "create":
        create_model(args.path, args.name)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
