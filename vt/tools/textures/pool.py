"""Run a per-file function on several CPU cores. Each file is processed exactly as in a plain loop, so the
output is the same; only the wall time changes. Callers must be run under `if __name__ == '__main__'`."""
import os
from concurrent.futures import ProcessPoolExecutor


def pmap(fn, *args):
    """fn(*a) for a in zip(*args), in order, on up to 16 worker processes."""
    jobs = list(zip(*args))
    workers = min(os.cpu_count() or 1, 16, len(jobs))
    if workers < 2:
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, *zip(*jobs), chunksize=4))
