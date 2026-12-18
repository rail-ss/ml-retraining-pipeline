import argparse
import json
from time import perf_counter

from src.training import retrain

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=retrain.__doc__)
    parser.add_argument("data_path")
    parser.add_argument("run_name")
    parser.add_argument("--version")
    parser.add_argument("--sample", choices=["reference", "current"], default="reference")
    start = perf_counter()
    run_id = retrain(**vars(parser.parse_args()))
    print(json.dumps({"run_id": run_id, "seconds": perf_counter() - start}))
