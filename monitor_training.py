#!/usr/bin/env python3
"""Watch a GPU training run and get Telegram notifications. Run with --help, or see README.md."""

import sys

from training_monitor.cli import main

if __name__ == "__main__":
    sys.exit(main())
