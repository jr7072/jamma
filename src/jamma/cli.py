import argparse
import requests
import sys
from typing import Optional

API_URL = "http://localhost:8000"


def create_model(modelfile_path: str, name: Optional[str]):
    try:
        with open(modelfile_path, "r") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Error: File {modelfile_path} not found.")
        sys.exit(1)

    if not name:
        # Default name from filename
        import os

        name = (
            os.path.basename(modelfile_path)
            .replace(".modelfile", "")
            .replace("Modelfile", "default")
        )

    payload = {"name": name, "content": content}

    try:
        response = requests.post(f"{API_URL}/api/create", json=payload)
        if response.status_code == 200:
            print(f"Successfully created model: {name}")
        else:
            print(
                f"Error creating model: {response.json().get('detail', 'Unknown error')}"
            )
            sys.exit(1)
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to Jamma API. Is the server running?")
        sys.exit(1)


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
