"""Run with python -m datagoblin.training_gym.dissociation."""

import argparse
import json

from .gym import add_arguments, dispatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        result = dispatch(parser.parse_args())
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f"dissociation-gym: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
