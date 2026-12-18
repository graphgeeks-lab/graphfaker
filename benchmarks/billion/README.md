# A billion transactions, and whether they are any use

17 December 2026, GraphFaker at `ba1d196` (1.8.0 before release), on AWS.

| | 16 vCPU (`r7i.4xlarge`) | 8 vCPU (`r7i.2xlarge`) |
|---|---|---|
| accounts | 100,000,000 | 100,000,000 |
| transactions | 1,005,723,708 | 1,005,723,708 |
| time | 18 min 24 s | 21 min 21 s |
| peak memory | 43 GB | 43 GB |
| files | 19 GB | 19 GB |

```sh
graphfaker fraud --scale 10 --transactions-per-account 10.2 --seed 42 --workers 14 --low-memory --out ./bank
```

## Is it the same kind of bank?

`check_bank.py` read every row of the first run: ids complete and unique, files in time order, all 15,000 patterns present with every transaction touching a member, and nothing dated before its account opened. `billion.json` has the structure. Next to a bank with a tenth of the accounts, hubs, repeat partners, paydays and amounts agree to within a few percent.

## Do detectors see the same thing at every size?

`detectors_by_size.py` trained seven detectors on banks of 1M, 10M and 100M accounts with the same density. The rule, in its docstring, was written before the runs. Each figure is the mean of three runs: three banks at 1M, and three draws of training and test accounts from one bank at 10M and 100M.

**Same training budget, 300 fraud accounts (AUC).**

| detector | 1M | 10M | 100M |
|---|---|---|---|
| logistic, account only | 0.582 | 0.568 | 0.576 |
| boosted trees, account only | 0.572 | 0.568 | 0.571 |
| logistic + neighbourhood | 0.914 | 0.902 | 0.910 |
| boosted trees + neighbourhood | 0.929 | 0.908 | 0.912 |
| GraphSAGE (mean) | 0.929 | 0.926 | 0.929 |
| GIN (sum) | 0.940 | 0.932 | 0.938 |
| GINE (sum + transaction details) | 0.954 | 0.962 | 0.964 |
| 95% interval, mean width | 0.071 | 0.022 | 0.007 |

1. **Same budget, same score: 13 of 14 comparisons pass.** Boosted trees with neighbourhood features miss at 10M, by 0.0204 against a limit of 0.02. The 1M score rests on about 100 fraud accounts, with an interval 0.065 wide, and 10M and 100M agree to 0.004, so we read this as noise in the small banks. By the rule as written it is a miss.
2. **Swapping sizes: 14 of 14 pass.** A detector trained on the 10M bank scores the 100M bank as well as one trained there, and the reverse, within 0.005.
3. **Precision: passes.** Intervals are about ten times narrower at 100M than at 1M.

**What the size buys: more to learn from (AUC, 100M bank).**

| fraud accounts to train on | 300 | 3,000 | 30,000 |
|---|---|---|---|
| logistic + neighbourhood | 0.910 | 0.915 | 0.915 |
| boosted trees + neighbourhood | 0.912 | 0.936 | 0.941 |
| GraphSAGE | 0.929 | 0.945 | 0.949 |
| GIN | 0.938 | 0.953 | 0.957 |
| GINE | 0.964 | 0.979 | 0.983 |

The last column needs a bank of about this size: there are 5,151 fraud accounts in the 10M bank and 50,954 in this one.

## Ten billion

18 December 2026, GraphFaker 1.8.0 plus the busy-day slicing that is in 1.9.0, on an 8-vCPU `r7i.2xlarge`
(64 GB, 600 GB disk).

```sh
graphfaker fraud --scale 10 --transactions-per-account 102 --seed 42 --workers 8 --low-memory --out ./bank
```

| | |
|---|---|
| accounts | 100,000,000 |
| transactions | 10,010,077,938 (86 an account, about what US consumers make in a quarter) |
| time | 1 h 46 min: 51 min drawing on one core, 29 min writing |
| peak memory | 43 GB, the same as at one billion: memory follows accounts |
| files | 129 GB, and 243 GB of working records while it ran |

`check_bank.py` read all 10,010,077,938 rows back in about an hour and 9 GB, and found no problem: every id once,
every file in time order, all 15,000 patterns complete, nothing before an account opened. The structure is in
`ten_billion_check.json`. One number is worth knowing: transaction count alone finds fraud with an AUC of 0.66 in
a bank this busy, because 1.8.0 leaves uncamouflaged mules silent. 1.9.0 fixes that at `medium` and `high`.

The first two checks ran out of memory (a yes/no array per transaction, then a filtered text column that held
on to every row group). The checker here is the third.

## What this does not show

- That results here carry over to a real bank. It shows that GraphFaker is consistent with itself.
- That bigger is always better. Ten times the accounts and training data moved the best detector by 0.004.
- Anything about other hardness levels, or about a second 100M bank: there was one, at `medium`.
- Training on every account. Detectors trained on up to 30,000 fraud accounts and ten honest ones for each, with sampled neighbours (32, then 8).
- A split that keeps patterns apart. Members of one ring can be on both sides, as in the rank-agreement study.
