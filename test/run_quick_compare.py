"""Quick round robin: one two-leg match per pair of projects."""
import multiprocessing as mp
import sys

from run_compare import main


if __name__ == '__main__':
    mp.freeze_support()
    # Keep all full-run options, but always use one match per pair.
    sys.argv.extend(['--matches', '1'])
    main()
