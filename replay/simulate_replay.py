#!/usr/bin/env python3
"""Offline simulation entry point; never connects to ROS."""
from simulation.cli import main
if __name__ == '__main__':
    raise SystemExit(main())
