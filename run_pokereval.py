#!/usr/bin/env python3
"""
Quick start script for PokerEval GUI
"""

import sys
import os

try:
    # Add current directory to path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from pokereval import main

    print("Starting PokerEval...")
    main()

except ImportError as e:
    print(f"Import Error: {e}")
    print("\nMissing dependencies. Please install required packages:")
    print("pip install -r requirements.txt")
    sys.exit(1)
