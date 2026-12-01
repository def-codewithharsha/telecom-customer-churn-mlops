"""Run the standard training workflow with the development profile for DVC."""

import os

from telecom_churn.train import main


def run() -> None:
    """Select a default local profile, then invoke the normal training entry point."""
    os.environ["TELECOM_CHURN_CONFIG"] = "configs/dev.yaml"
    main()


if __name__ == "__main__":
    run()
