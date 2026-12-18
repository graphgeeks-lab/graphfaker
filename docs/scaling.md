# Scaling: what was measured

How long a fraud run takes, how much memory it needs, and what `--workers` is worth, measured on two machines with the harness in `benchmarks/`. The reasoning behind the numbers, and what they mean for synthetic fraud data, is in [Speed, realism and hard negatives](scaling-and-realism.md). The per-interval slopes, the fits and the shard-level traces are in [`benchmarks/README.md`](https://github.com/graphgeeks-lab/graphfaker/blob/main/benchmarks/README.md).

## Version 1.8: up to 500 million transactions

Measured on an Intel Core Ultra 7 255H laptop (16 cores, Linux under WSL2 with 20 GB), seed 42, `--workers 6 --low-memory`, writing included. Other programs were running, so two runs are given where there were two.

| accounts | transactions | time | peak memory | files |
|---|---|---|---|---|
| 100K | 0.9M | 2.7 s (one worker) | 0.3 GB | 20 MB |
| 1M | 8.9M | 13 s | 1.1 GB | 0.2 GB |
| 3M | 26.6M | 21 s | 2.6 GB | 0.6 GB |
| 10M | 88.7M | 73 s, 89 s | 4.9 GB | 1.9 GB |
| 22.5M | 199.7M | 206 s, 252 s | 10.3 GB | 4.1 GB |
| 10M, 50.5 transactions each | 496.2M | 278 s, 340 s | 4.8 GB | 6.4 GB |

The same machine at 27M transactions, generation and write, one worker: 56 s and 4.6 GB for 1.7.0, 34 s and 4.8 GB in memory for 1.8, 31 s and 2.7 GB with `--low-memory`. With one worker, 88.7M took 165 s.

**What changed.** A transaction used to become text (two ids, a transaction id, a memo) as soon as it was drawn, and sorting moved that text around. It is now a 26-byte record of numbers until the last step. Records are filed by day, and each day is sorted, numbered and written on its own, several at a time. With `--low-memory` the records wait on disk, and so does text that nothing reads until the end, such as names and addresses. Steps that looped over accounts in Python are array operations. Random numbers are still drawn in one thread in one order, so neither the threads nor the mode changes the data, and tests hold that.

**What limits it.** Memory follows accounts, at about 0.5 GB a million, because weights, owners and contacts are needed for every account at once. It does not follow transactions. Disk needs 26 bytes a transaction while a run is going (13 GB for 500M), on top of the files.

**Two ways to get a bigger bank.** `--scale` adds customers. `--transactions-per-account` makes the same customers busier. They are different banks:

| | 1M accounts | 10M | 22.5M | 10M, busier |
|---|---|---|---|---|
| transactions | 8.9M | 88.7M | 199.7M | 496.2M |
| median transactions per account | 8 | 8 | 8 | 45 |
| activity inequality (Gini) | 0.546 | 0.546 | 0.546 | 0.549 |
| merchant inequality (Gini) | 0.645 | 0.647 | 0.647 | 0.612 |
| transfers to a repeat partner | 53.2% | 52.5% | 52.5% | 71.2% |
| transfers within a region | 65.9% | 66.0% | 66.0% | 61.2% |
| recurring payments | 30.0% | 30.0% | 30.0% | 12.1% |
| weekend | 24.2% | 24.2% | 24.2% | 23.3% |
| median amount | 82.1 | 82.5 | 82.5 | 81.6 |
| accounts per fraud pattern | 6.26 | 6.37 | 6.30 | 6.37 |
| AUC of transaction count alone | 0.527 | 0.514 | 0.512 | 0.640 |
| AUC of largest payment alone | 0.641 | 0.637 | 0.644 | 0.552 |

Adding customers changes nothing but the size. Making them busier changes what you would expect it to: monthly salaries and rent become a smaller share, people return more to the same few partners, and fraud is a smaller share of the transactions. It also moves what gives an account away: an account that does little but launder stands out more by its transaction count, and less by its largest payment. Measure the hardness again before comparing detectors across the two.

In every one of these banks, each row was checked: ids are complete and unique, files are in time order, every planted transaction is present and touches an account in its pattern, and no account transacts before it opens.

### The supply chain pack

Same machine, seed 1, one worker, `medium`. Other programs were using most of the processor, so these are upper bounds.

| scale | edges | 1.7.0, in memory | 1.8, in memory | 1.8, `--low-memory`, writing included |
|---|---|---|---|---|
| 0.1 | 4.6M | 6 to 7 s, 1.3 GB | 3 to 4 s, 1.0 GB | 5 to 6 s, 0.6 GB |
| 0.5 | 22.9M | 35 s, 3.3 GB | 13 to 14 s, 3.5 GB | 19 to 20 s, 0.8 GB |
| 1.0 | 45.9M | 75 to 77 s, 6.1 GB | 30 to 44 s, 6.3 GB | 37 to 40 s, 1.2 GB |
| 10 | 474M | does not fit | does not fit | 440 s, 485 s, 4.0 GB |

The peak in memory is the finished tables, which is why only `--low-memory` lowers it. An event waits as 37 bytes, so scale 10 needs about 19 GB of disk while it runs, for 8 GB of files. What is left is mostly names and addresses, which follow the 5 million customers.

| | 4.7M edges | 47M | 474M |
|---|---|---|---|
| orders to a repeat supplier | 99.9% | 99.9% | 99.9% |
| orders per contracted supplier, inequality (Gini) | 0.442 | 0.441 | 0.448 |
| deliveries per customer (Gini) | 0.719 | 0.715 | 0.715 |
| weekend orders | 5.9% | 6.0% | 5.9% |
| median order | 7,038 | 7,171 | 7,071 |
| shipments per order | 0.845 | 0.843 | 0.843 |
| suppliers per kiting ring | 5.32 | 5.72 | 5.79 |

In all three each row was checked: event ids are complete and in time order, every reference is to an earlier event between the same two companies, every order, shipment and invoice has a contract, every planted event is present and belongs to its pattern's members, and no supplier trades before it is on the books.

### A billion

On AWS, 100 million accounts and 1,005,723,708 transactions took 18 minutes 24 seconds and 43 GB with 16 vCPUs (21 minutes with 8). Every row passed the same checks, and detectors score the same on it as on banks of 1 and 10 million accounts, with intervals about ten times narrower than at 1 million. The [benchmark](https://github.com/graphgeeks-lab/graphfaker/blob/main/benchmarks/billion/README.md) has the method, the one comparison of 28 that missed its limit, and what it does not show.

### CPU or GPU

Forty million of each operation, on the same laptop. The GPU is an RTX PRO 1000 (8 GB) with CuPy, and its time includes copying the result back.

| operation | one core | 12 threads | GPU |
|---|---|---|---|
| log-normal amounts | 0.66 s | 0.07 s | 0.09 s |
| uniform numbers | 0.14 s | 0.02 s | 0.07 s |
| timestamps | 1.39 s | 0.21 s | 0.04 s |
| pick one of 10M accounts by weight | 8.39 s | 1.26 s | 0.07 s |
| sort by time | 5.54 s | 0.49 s | 0.15 s, in eight pieces |
| write ids out as text | 1.16 s | | not possible this way |

The GPU wins clearly on the weighted pick. In a whole run, though, everything it could take is about 12 of 73 seconds at 88.7M transactions, so an infinitely fast GPU would make the run about 1.2 times faster. It would also draw different random numbers, so a seed would give a different bank on a machine without one. We left it out.

## Time, versions 0.5 and 0.6

One command, one seed, generation only, best of three runs where a run took under 45 s:

```sh
graphfaker fraud --scale 0.1 --seed 42 --out ./bank
```

| scale | accounts | transactions | 0.5.0, M3 Pro | 0.6.0, M3 Pro | 0.6.0, i7-9850H |
|---|---|---|---|---|---|
| 0.005 | 50K | 450K | 7.2 s | 0.6 s | 2.7 s |
| 0.01 | 100K | 900K | 14.5 s | 1.1 s | 4.9 s |
| 0.02 | 200K | 1.8M | 28.8 s | 2.3 s | 9.2 s |
| 0.05 | 500K | 4.5M | 75.4 s | 5.9 s | 20.1 s |
| 0.1 | 1M | 9M | 159.8 s | 12.2 s | 40.9 s |
| 0.2 | 2M | 18M | 383.3 s | 24.8 s | |
| 0.3 | 3M | 27M | 709.9 s | 39.8 s | 121.9 s |
| 1.0 | 10M | 90M | over 2 h (i7, 4 workers) | | 8 min (i7, 4 workers); 7 min single process in 0.6.1 |

The machines: an Apple M3 Pro (12 cores, 36 GB, macOS, Python 3.12) and a 2019 laptop with an Intel Core i7-9850H (6 cores, 12 threads, 48 GB, Windows 11, Python 3.12.3). The i7 is three to four times slower in absolute terms and follows the same curve.

Two things are in that table. Below a million accounts 0.6.0 is a flat 12 to 13 times faster than 0.5.0, the price of drawing a column with numpy against a Python loop per row. Above it 0.5.0 grows faster than the data (its log-log slope climbs from 1.0 to 1.5 between `scale=0.1` and `0.3`) and 0.6.0 does not (1.0 to 1.07 on the M3, 1.0 on the i7, up to `scale=0.8` on the M3), so the gap keeps widening: 17.8x at three million accounts, and over two hours against eight minutes at ten million.

## What changed in 0.6.0

Three things, in order of how much they mattered.

- **Attributes are drawn a column at a time.** `graphfaker.engine.fastfaker` reads Faker's locale tables off the Faker instance and draws from them with numpy, keeping the vocabulary and the weights; a call is a column, not a row. The simple samplers and foreign keys are vectorised the same way. This is the constant factor.
- **Pattern injection stopped scanning.** Recruiting a ring member was a set difference over every eligible account plus a weighted choice over all of them, once per member, with the number of patterns growing with the scale; decoys rebuilt their pools per pattern. That was the superlinear term. Recruitment is now an O(1) draw and the pools are built once.
- **Foreign-key indexes are int32 positions, shipped once.** The old form, lists of id strings pickled into every shard job, did not show in single-process runs but spent two hours of the first `scale=1.0` run with workers. The index now goes to a temp file each worker loads once.

Datasets changed as a result: a run is still a pure function of its seed and shard size, but the attribute values differ from 0.5.0's for the same seed, and edge counts move by about 0.15% because an account's transaction rate depends on values that changed. Structure and distributions are the same.

## Where the time goes

At `scale=0.1`, single process:

| phase | share | parallel |
|---|---|---|
| node attributes | 49 to 57% | yes, by `--workers` |
| transaction process | 38 to 40% | no |
| population index, merge | about 4% | no |
| pattern injection | about 1% | no |

Node generation used to dominate; it is now about half, and the single-threaded transaction process is the rest. That caps what workers can do.

## Workers

Only the node phase is parallel, so Amdahl's law bounds four workers at about 1.6x. The useful check is the Karp-Flatt metric: from a measured speed-up `S` on `p` workers, `e = (1/S - 1/p) / (1 - 1/p)` is the fraction of the run that behaves as serial. It should equal the measured serial share (0.43 to 0.51); anything above that is overhead.

| machine, scale | four workers | Amdahl bound | Karp-Flatt `e` |
|---|---|---|---|
| i7, 0.1, 0.6.0 | 1.05x | 1.6x | 0.94 |
| i7, 0.1, 0.6.1 | 1.45x | 1.6x | 0.59 |
| i7, 0.3, 0.6.0 | 1.13x | 1.6x | 0.85 |
| i7, 0.3, 0.6.1 | 1.52x | 1.6x | 0.54 |
| M3, 0.1, 0.6.0 | 1.19x | 1.75x | 0.78 |

In 0.6.0 the run behaved 80 to 90% serial because of start-up: each worker imported the whole package (5 to 7 s on Windows) before its first shard, and a node type with foreign keys got a pool of its own and paid that again. 0.6.1 uses one pool for the run, has workers load the index file on demand, keeps node types under 250,000 rows in process, and imports the package lazily (a worker's import fell from 2.9 s to 1.5 s warm). The effective serial fraction is now within a few points of the phase split. What remains is that a shard runs 1.5 to 2.5 times slower when four processes are busy on a laptop (the clock drops under load), which is hardware; on the M3 the 0.6.1 gain should be larger and has not been measured yet.

In practice: `--workers 4` is worth about 1.5x from `scale=0.1` upward, and nothing below it, where the pool is not used.

## Memory

Peak resident size of the process tree, sampled every 0.2 s, generation and write:

| scale | i7, 0.6.0 | i7, 0.6.1 | M3 Pro, 0.6.0 |
|---|---|---|---|
| 0.1 | 3.7 GB | 2.5 GB | 3.4 GB |
| 0.3 | 10.1 GB | 5.2 GB | 6.3 GB |
| 1.0 | 32 GB (4 workers) | 15.1 GB (single process) | not run |

In 0.6.0 the peak was about five times the size of the final tables (6.6 GB at `scale=1.0`): the ad hoc process built every channel's arrays for all accounts at once, the assembly concatenated and sorted whole channels into second copies, and the population held a Python string per id. In 0.6.1 the process works a block of accounts at a time (about four million events per block, so the arrays in flight are a few hundred megabytes at any scale), each block is filtered and released as it is produced, the channels are concatenations of those blocks without a copy, the global time order is one `argsort` over an int64 array, and ids live in the node tables' memory rather than as numpy objects. The peak is now about twice the final tables, and a full-size bank fits a 16 GB machine with little else running. The write (2M-row row groups) adds under a gigabyte.

The two machines agree at `scale=0.1` and diverge above it because resident size is not the same measurement on the two systems: macOS compresses idle pages out of the resident set and returns freed memory sooner, so its figure undercounts a peak made of transient frames. Size a machine from the Windows column.

## Reproducing it

```sh
uv venv --python 3.12 /tmp/gf050
uv pip install --python /tmp/gf050/bin/python graphfaker==0.5.0 psutil

python benchmarks/scaling.py \
    --version 0.5.0=/tmp/gf050/bin/python \
    --version 0.6.0=.venv/bin/python \
    --scale 0.005 --scale 0.01 --scale 0.02 --scale 0.05 --scale 0.1
```

`benchmarks/bench_scale.py` measures one run and prints a line of JSON; `benchmarks/compare.py` runs a set of scales across versions; `benchmarks/scaling.py` fits the growth and reports the per-interval slopes. Raw results: `benchmarks/scaling-m3pro.json`, `scaling-m3pro-high.json`, `scaling-win-i7.json`.
