"""Generate DataCook fingerprints. See README.md for a runnable example."""

import time

from datacook.cooking.cli import main


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Execution time: {(time.time() - start) / 60:.2f} minutes")
