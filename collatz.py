import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_N = 10_000_000
DEFAULT_THREADS = 8


def collatz_steps(n: int) -> int:
    count = 0
    while n != 1:
        if n & 1:
            n = 3 * n + 1
        else:
            n >>= 1
        count += 1
    return count


def _split_chunks(n_max: int, threads: int) -> list[tuple[int, int]]:
    per = n_max // threads
    chunks: list[tuple[int, int]] = []
    start = 1
    for i in range(threads):
        end = start + per - 1 if i < threads - 1 else n_max
        chunks.append((start, end))
        start = end + 1
    return chunks


def _process_chunk(rng: tuple[int, int]) -> tuple[int, int, int]:
    start, end = rng
    total = 0
    local_max = 0
    local_max_n = start
    for n in range(start, end + 1):
        s = collatz_steps(n)
        total += s
        if s > local_max:
            local_max = s
            local_max_n = n
    return total, local_max, local_max_n


def run(
    n_max: int = DEFAULT_N,
    threads: int = DEFAULT_THREADS,
    out_path: Path | None = None,
) -> Path:
    if out_path is None:
        out_path = Path(__file__).parent / "results" / "collatz_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = _split_chunks(n_max, threads)
    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        results = list(ex.map(_process_chunk, chunks))
    elapsed = time.perf_counter() - start_time
    total_steps = sum(r[0] for r in results)
    max_steps = 0
    max_steps_n = 1
    for r in results:
        if r[1] > max_steps:
            max_steps = r[1]
            max_steps_n = r[2]
    average_steps = total_steps / n_max
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "count_numbers",
                "threads",
                "total_steps",
                "average_steps",
                "max_steps",
                "max_steps_number",
                "execution_time_seconds",
            ]
        )
        writer.writerow(
            [
                n_max,
                threads,
                total_steps,
                f"{average_steps:.4f}",
                max_steps,
                max_steps_n,
                f"{elapsed:.6f}",
            ]
        )
    print(
        f"N={n_max:,}  threads={threads}  total_steps={total_steps:,}  "
        f"avg={average_steps:.4f}  max={max_steps} (n={max_steps_n:,})  "
        f"t={elapsed:.3f}s",
        flush=True,
    )
    return out_path


if __name__ == "__main__":
    run()
