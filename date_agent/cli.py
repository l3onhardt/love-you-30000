import argparse

from date_agent.app import build_application
from date_agent.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    app = build_application(config)
    app.run_polling()
