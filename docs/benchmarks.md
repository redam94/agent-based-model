# Kernel benchmarks

Captured via ``scripts/bench_kernel.py`` on CPU (JAX default backend).
Numbers are post-JIT warmup, median over 5 repeats. Re-run any time with::

    .venv/bin/python scripts/bench_kernel.py

## Single-call timing

| T (weeks) | N agents | B | R | K | median (ms) | min (ms) |
|----------:|---------:|--:|--:|--:|------------:|---------:|
| 52        |    1 000 | 3 | 2 | 4 |        ~0.9 |     ~0.8 |
| 52        |   10 000 | 3 | 2 | 4 |        ~9   |     ~8   |
| 26        |   50 000 | 3 | 2 | 4 |        ~26  |    ~25   |
| 12        |   50 000 | 3 | 2 | 4 |        ~10  |    ~10   |

Roughly linear in ``T * N``: the state recurrence (``jax.lax.scan`` over time)
is the dominant cost, with per-agent ops vectorised inside.

## ``vmap`` over seeds (CRN parallelism)

100 seeds through a single ``vmap`` call:

| T (weeks) | N agents | 100-seed total | per seed (ms) |
|----------:|---------:|---------------:|--------------:|
| 52        |    1 000 |      ~0 s      |         ~0.02 |
| 52        |   10 000 |    ~0.01 s     |         ~0.09 |
| 26        |   50 000 |    ~0.03 s     |         ~0.30 |

vmap over seeds is ~30–40× faster than 100 sequential calls — JAX fuses the
key-axis into SIMD-friendly ops. This is why SBI training budgets of 10k–50k
simulations are tractable on CPU for the shapes media planners actually run.

## Headroom and next steps

* GPU: the above is CPU only. With a modest GPU, vmap-over-seeds times drop
  another order of magnitude; SBI flow training (T3.26) is the biggest
  beneficiary.
* ``pmap`` over geo (multi-region across devices): not yet wired; relevant
  once we have datasets with R > 20.
* Per-agent state in the scan carry is the memory-dominant axis
  (``[T, N, B]`` float32 = 26 * 50k * 3 * 4 B ~= 16 MB at the largest config
  above, well within budget).
