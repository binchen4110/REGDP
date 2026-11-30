import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
import subprocess

ROOT = Path(".")
DATASETS = ("ICEWS05-15", "GDELT", "ICEWS18", "ICEWS14")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or any(gpu < -1 for gpu in args.gpus):
        parser.error("Use distinct GPU indices, or -1 for CPU")
    if args.output.is_absolute():
        parser.error("--output must be a relative path from the project root")
    output_root = args.output
    for dataset in DATASETS:
        if (output_root / dataset).exists():
            raise FileExistsError(output_root / dataset)
    output_root.mkdir(parents=True, exist_ok=True)
    queue = Queue()
    for dataset in DATASETS:
        queue.put(dataset)

    def worker(gpu):
        failures = []
        while True:
            try:
                dataset = queue.get_nowait()
            except Empty:
                return failures
            command = [
                "bash",
                "scripts/python_env.sh",
                "-u",
                str(ROOT / "main.py"),
                "-d",
                dataset,
                "--gpu",
                str(gpu),
                "--output",
                str(output_root / dataset),
                "--seed",
                str(args.seed),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
            ]
            try:
                for phase, extra in (("train", []), ("test", ["--test"])):
                    log_path = output_root / f"{dataset}_{phase}.log"
                    print(f"{dataset} {phase} on device {gpu}: {log_path}", flush=True)
                    with log_path.open("w") as log:
                        subprocess.run(
                            command + extra,
                            cwd=ROOT,
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
            except subprocess.CalledProcessError:
                failures.append(dataset)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        failures = [dataset for failed in pool.map(worker, args.gpus) for dataset in failed]
    if failures:
        raise RuntimeError("Failed datasets: " + ", ".join(failures))


if __name__ == "__main__":
    main()
