"""Run the FedKD linear-threshold baseline on MIND."""

import logging

from mind_fedkd.local_fedkd import run_local
from mind_fedkd.parameters import parse_args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_local(parse_args())
