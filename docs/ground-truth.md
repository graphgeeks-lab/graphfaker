# Using the ground truth

GraphFaker writes down everything it planted. This page is about why that matters and how an analyst uses it.

## Why real data can't do this

Real fraud data comes with labels you can't fully trust:

- **Labels are incomplete.** A bank only knows about the fraud it caught. Fraud nobody caught is labelled honest, so a
  detector that finds something new is scored as wrong.
- **Labels are late.** A case can take months to confirm, so this quarter's data has hardly any.
- **Labels are biased towards the old detector.** Cases get confirmed because the current system flagged them, so a
  new method is judged by how much it agrees with the old one.
- **Labels can't leave the building.** Privacy rules mean a vendor, researcher or auditor can't see them.

A generated bank has none of these problems. Every planted transaction, account and ring is recorded as it's made,
so the labels are complete, immediate and shareable. A synthetic bank is not a real bank, and a score on it is not
a score in production. But it is the one place where you can know for certain what a detector missed.

## What is in it

`graphfaker fraud --out bank` writes the bank to `bank/nodes` and `bank/edges`, and the ground truth to `bank/truth`:

| File | One row per | Columns |
|---|---|---|
| `truth/patterns.parquet` | planted structure | `pattern_id`, `typology`, `is_fraud`, `n_accounts`, `n_transactions`, `start`, `end`, `accounts`, `roles` |
| `truth/accounts.parquet` | account in a structure | `account_id`, `pattern_id`, `typology`, `role` (collector, source, mule, ...), `is_fraud` |
| `truth/transactions.parquet` | planted transaction | `tx_id`, `pattern_id`, `typology`, `is_fraud` |

Two things are deliberate:

- **Look-alikes are in the ground truth too, with `is_fraud = false`.** Payroll fan-outs, marketplace fan-ins and supplier
  cycles look like laundering and aren't. Flagging them is a false alert, and the ground truth tells you which ones you hit.
- **Nothing in the bank itself says what was planted.** There is no fraud flag on an account or a payment, and ids, row
  order and dates are checked to give nothing away (`giveaway_report`). The answer is only in `truth/`.

## How an analyst uses it

### 1. Score a detector, priced

Write the accounts your detector flags, one per line, and score them:

```sh
graphfaker fraud --scale 0.01 --hardness medium --seed 7 --out bank
graphfaker evaluate bank --accounts flagged.txt --miss-cost 20 --ring-threshold 0.5
```

`--miss-cost 20` says one missed fraud is as bad as 20 false alerts. That is a policy choice, so there is no default.
The report gives precision, recall and F1 for accounts, transactions and whole rings, and with a miss cost:

- **cost**: missed fraud times the miss cost, plus the false alerts;
- **share**: that cost as a fraction of raising no alerts at all. 1.00 is worth nothing; above 1 is worse than nothing;
- **pattern recall by typology**: which kinds of scheme it finds.

A worked example on that bank. An analyst tries "accounts paid by five or more people, that pass on at least 80% of
what they receive":

```python
import polars as pl

t = pl.read_parquet("bank/edges/TRANSFERS.parquet")
money_in = t.group_by("target").agg(pl.col("source").n_unique().alias("senders"), pl.col("amount").sum().alias("in_amount"))
money_out = t.group_by("source").agg(pl.col("amount").sum().alias("out_amount"))
flagged = (
    money_in.rename({"target": "account"})
    .join(money_out.rename({"source": "account"}), on="account", how="left")
    .fill_null(0)
    .filter((pl.col("senders") >= 5) & (pl.col("out_amount") >= 0.8 * pl.col("in_amount")))
)
flagged.select("account").write_csv("flagged.txt", include_header=False)
```

```
level          precision  recall     f1     tp     fp     fn      cost  no alerts   share    value
account            0.003   0.099  0.006     11   3580    100      5580       2220    2.51    -3360
```

It finds 11 of 111 fraud accounts and raises 3,580 false alerts. Priced, it costs two and a half times as much as
doing nothing. On real data you would never see that number, because you wouldn't know about the 100 it missed.

### 2. See what it got wrong, and why

The ground truth says which ring a hit belongs to, what the account did in it, and which hits were look-alikes:

```python
truth = pl.read_parquet("bank/truth/accounts.parquet")
hits = pl.read_csv("flagged.txt", has_header=False, new_columns=["account_id"]).join(truth, on="account_id")
hits.group_by("typology", "is_fraud").len()       # which schemes it catches, and which honest look-alikes it accuses
truth.filter(pl.col("pattern_id") == "pat_0")     # one whole ring: every member and its role
```

From there an analyst can pull a missed ring's transactions (join `truth/transactions` on `tx_id`) and see what the rule
didn't look at: amounts kept under a threshold, money moved over weeks instead of hours, accounts that also live
normal lives.

### 3. Tune a rule or a model against cost

Because the labels are complete, you can sweep a threshold and pick the one with the lowest cost at your miss cost,
then check it on a second bank with another seed. A threshold that only works on one seed was fitted to that bank.

### 4. Train a model

`truth/accounts` gives a label for every account (in a fraud pattern or not). The PyTorch Geometric export joins it
for you, with train, validation and test splits ([Training a GNN on the bank](pyg.md)). Use the hardness levels and the
settings (`attribute_blend`, `count_signal`, `drift`, `rates`) to see how a model holds up as fraud gets harder to
see, rather than reporting one score.

### 5. Ask questions in a graph database

The Neo4j, LadybugDB and DuckDB loaders turn the ground truth into a `Pattern` node and `IN_PATTERN` relationships, so
an analyst can check a query's hits against the truth in the same query:

```cypher
MATCH (s:Account)-[:TRANSFERS]->(c:Account)
WITH c, count(DISTINCT s) AS senders
WHERE senders >= 6
RETURN c.id, senders, EXISTS { MATCH (c)-[:IN_PATTERN]->(:Pattern {is_fraud: true}) } AS planted
ORDER BY senders DESC
```

### 6. Run a blind test

To test someone else's detector fairly, give them the bank without the ground truth and keep it yourself:

```sh
graphfaker fraud --scale 0.1 --seed 9183 --sink neo4j --blind --out bank
```

`--blind` keeps the truth out of the database (it is still written to `truth/` on your disk). They send back the
accounts they flag; you run `graphfaker evaluate`. Keep the seed private too: with it, anyone can make the same bank
and its ground truth.

### 7. Test an investigator, person or agent

An investigation is more than a flag: which ring, which accounts, which payments, and which innocent accounts were
left alone. The ground truth has all of those, so you can mark a written investigation the way an examiner would,
including whether it accused the look-alike payroll account.

## What it can't tell you

- **Whether a detector works on a real bank.** It tells you how it behaves where the answer is known. Real fraud
  changes, hides in ways we didn't plant, and sits in data with its own quirks.
- **About traces we didn't think of.** `giveaway_report` checks for the giveaways we know about. A detector scoring
  far above everything else on a bank is a reason to look for a new one before celebrating.
- **Anything, if the ground truth leaks into training.** Keep `truth/` out of the features, and keep the seed private
  in a blind test.
