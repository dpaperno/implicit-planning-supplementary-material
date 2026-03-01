#!/usr/bin/env python3

import os
import sys

# Add the parent directory to sys.path to import shared_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from shared_utils import cleanup_gpu_memory


def main():
    """Clean up GPU memory."""
    print("Cleaning up GPU memory...")
    cleanup_gpu_memory()
    print("GPU memory cleanup completed.")


if __name__ == "__main__":
    main()
