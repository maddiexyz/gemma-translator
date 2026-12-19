"""Standalone broadcast server without a publisher (serves the web app; nothing is published).

    python -m server --port 8080            # see --help for every ServerConfig flag
For synthetic captions and audio use:  python -m server.demo_publisher
"""
import argparse
import logging

from .app import BroadcastServer
from .config import ServerConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ServerConfig.add_arguments(ap)
    args = ap.parse_args()
    cfg = ServerConfig.from_env_and_args(args)
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    BroadcastServer(cfg).serve_forever()


if __name__ == "__main__":
    main()
