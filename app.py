#!/usr/bin/env python3
"""Entry point for the quiet-speech bench web workbench."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quietlab.serve import main

if __name__ == "__main__":
    main()
