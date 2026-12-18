# graphfaker

**Synthetic graph data that behaves like the real thing.**

GraphFaker generates graph data that behaves the way real people and real money do: customers paid on payday, rent leaving on the first, the same few shops and people paid again and again, friends who know each other's friends, and not one real person in the data. You describe the graph you need, or pick a ready-made domain such as a bank with laundering patterns, and GraphFaker produces the entities, the relationships between them and the events over time, with a record of everything it planted. Use it to build and demo graph applications without touching real data, to benchmark graph databases and algorithms at any size, and to train and evaluate fraud detectors, entity resolution and knowledge-graph pipelines against a known answer.

[![PyPI version](https://img.shields.io/pypi/v/graphfaker.svg)](https://pypi.python.org/pypi/graphfaker)
[![Docs Status](https://readthedocs.org/projects/graphfaker/badge/?version=latest)](https://graphfaker.readthedocs.io/en/latest/?version=latest)
[![image](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Join our Discord server: [![](https://dcbadge.limes.pink/api/server/https://discord.gg/mQQz9bRRpH)](https://discord.gg/mQQz9bRRpH)

*The authors and GraphGeeks Lab do not hold any responsibility for the correctness of this generator.*

## Why graphs need their own generator

Tabular generators such as NVIDIA Data Designer, SDV and Mostly AI produce rows. A graph needs more than rows joined together: a degree distribution with hubs, clustering and communities, events that happen in a plausible order over time, and labels for what was injected. None of that comes from generating a table of people and a table of payments and joining them. Data Designer generates the tables; GraphFaker generates the connections.

The graphs people most want to test against, such as who pays whom, who knows whom, or who shares a device with whom, are the ones that cannot be shared. GraphFaker makes them, and because it made them it can tell you the answer: which accounts are the mules, which two nodes are the same person, which community a node belongs to.

## Install

```sh
pip install graphfaker
pip install "graphfaker[osm]"         # the OpenStreetMap fetcher (osmnx and its geo stack, about 150 MB)
pip install "graphfaker[examples]"    # adds matplotlib, ladybug and jupyter for the notebooks
pip install "graphfaker[llm]"         # `graphfaker schema draft "<a description>"`
```

The fraud pack, the coordination pack, the social domain, schemas and every sink are in the base install. Database clients, the PyG export and the schema drafter are extras: `[neo4j]`, `[ladybug]`, `[duckdb]`, `[pyg]`, `[llm]`. `graphfaker info` shows which are installed. Nothing in a generated dataset depends on `[llm]`: a model writes a schema file, you read it, and the engine generates from the file.

Or without a Python environment, as a container ([docs](https://graphfaker.readthedocs.io/en/latest/get-started/docker.html)):

```sh
docker run --rm -v "$PWD/bank:/data" ghcr.io/graphgeeks-lab/graphfaker fraud --scale 0.01 --seed 42 --out /data
```

For development:

```sh
git clone https://github.com/graphgeeks-lab/graphfaker.git
cd graphfaker
uv venv && uv pip install -e ".[dev,examples]"
```

## Three things to try

See what can be generated:

```sh
graphfaker domains
```

Generate a bank with labelled laundering patterns, written to disk with its ground truth:

```sh
graphfaker generate fraud --scale 0.01 --hardness medium --seed 42 --out ./bank
```

`--scale 0.01` is the size (about 100,000 accounts and 900,000 transactions; `1.0` is a full-size bank). `--hardness medium` is how well the fraud hides among normal activity. `--seed 42` is any whole number you choose; run the same command with the same seed on any machine and you get the same data, change it and you get a different bank of the same shape. The options are explained under [Command line](#command-line).

Load it into an embedded graph database and ask it a question in Cypher:

```sh
pip install "graphfaker[ladybug]"
graphfaker generate fraud --scale 0.01 --seed 42 --out ./bank --sink ladybug
```

```python
import ladybug
conn = ladybug.Connection(ladybug.Database("bank/graph.lbdb"))
conn.execute("MATCH (a:Account)-[t:TRANSFERS]->(b:Account) WHERE t.amount > 9000 RETURN a.id, count(t) ORDER BY count(t) DESC LIMIT 5").get_all()
```

The same from Python:

```python
from graphfaker import GraphFaker
from graphfaker.domains import fraud

G = GraphFaker(seed=42).generate_graph(source="faker", total_nodes=500, total_edges=2500)   # a social graph, as NetworkX
run = fraud.generate(scale=0.01, hardness="medium", seed=42)                                   # the bank, as tables plus truth
```

## Where to read next

| you want to | read |
|---|---|
| see everything in one place, with charts | [docs/notebooks/graphfaker_tour.ipynb](docs/notebooks/graphfaker_tour.ipynb), or run [examples/fraud_tour.py](examples/fraud_tour.py) |
| understand how a schema becomes a graph | [docs/how-it-works.md](docs/how-it-works.md) |
| understand how the bank and its fraud are generated | [docs/fraud-generation.md](docs/fraud-generation.md) |
| load a dataset into Neo4j, or an embedded LadybugDB, and check the load | [docs/neo4j.md](docs/neo4j.md), [docs/ladybug.md](docs/ladybug.md) |
| know which generation methods exist and which GraphFaker uses | [docs/methods.md](docs/methods.md) |
| add your own domain (supply chain, claims, telecom, ...) | [docs/adding-a-domain.md](docs/adding-a-domain.md) |

## What you can generate

| domain | what it is | how |
|---|---|---|
| `social` | people, places, organizations, events and products; a few hubs and many quiet nodes, friends who know each other's friends, communities whose members are alike, organizations as big as their headcount | `GraphFaker.generate_graph(source="faker")` or `graphfaker generate social` |
| `fraud` | a bank: customers, accounts, merchants, devices, counterparties; a realistic transaction process; eleven labelled laundering typologies with decoys and a measured hardness | `graphfaker fraud` or `graphfaker generate fraud` |
| `coordination` | a social platform: accounts, topics, devices; follows, posts, reshares and replies over time; eight labelled coordination playbooks, **organic bursts that look exactly like them**, and a measured tradecraft level | `graphfaker generate coordination` |
| `supply_chain` | a supplier network in tiers with plants, warehouses, customers, products, carriers and the officers of the few companies that have any; orders, shipments, invoices and deliveries over time; four labelled procurement patterns, **legitimate structures that leave the same trace**, and a measured hardness level | `graphfaker generate supply_chain` |
| `pharma` | an R&D knowledge graph: genes, pathways, diseases, compounds, trials, sites, sponsors and literature; the genes that drive each disease recorded as truth, **partly hidden, with noise and literature hype that imitate them**; hidden links and hard negatives for link prediction and drug repurposing | `graphfaker generate pharma` |
| your own | a `GraphSchema`, or a process with injected patterns | [docs/adding-a-domain.md](docs/adding-a-domain.md) |

Real-world sources, loaded rather than generated:

| source | what it gives you |
|---|---|
| `osm` | road, walking or cycling networks from OpenStreetMap, by place name, address or bounding box (`pip install "graphfaker[osm]"`) |
| `flights` | airline, airport and flight-leg networks from BTS on-time data, for a month or a date range |
| `WikiFetcher` | Wikipedia page text, sections, links and references as JSON, for building your own graph or RAG pipeline |
| `senzing` | a company register you supply, in Senzing's entity resolution format: organisations, their locations and their officers. One file, a directory of shards or a zip, with `--state` and `--city` to cut a national export down to a graph (`--fetcher senzing --path register.jsonl`) |

List the domains and their options with `graphfaker domains`.

## Schemas

A synthetic graph is declared as a `GraphSchema`: node types with attribute samplers, latent factors shared across them, edge families, and a topology model. The social graph is one; you can read it, change it and save it.

```python
from graphfaker import GraphFaker, GraphSchema
from graphfaker.domains import social

schema = social.schema(total_nodes=1000, total_edges=8000, communities=8)
schema.to_yaml("social.yaml")
schema = GraphSchema.from_yaml("social.yaml")

run = GraphFaker(seed=42).generate(schema)
run.tables.nodes["Person"]      # a Polars frame per node type
run.tables.edges["WORKS_AT"]    # a Polars frame per relationship
run.truth["community"]          # the latent groups and their parameters
run.manifest                    # schema digest, seed, shard size, versions
run.write("out/")               # nodes/, edges/, truth/, schema.yaml, manifest.json
G = run.to_networkx()           # the NetworkX view
```

A small schema of your own:

```python
from graphfaker.schema import *

schema = GraphSchema(
    name="tiny_payments",
    latent=[LatentFactor(name="region", groups=4, params={"log_wealth": GaussianSampler(mean=8, sd=0.6)})],
    nodes=[
        NodeType(name="Account", count=500, attributes={
            "owner": FakerSampler(provider="name"),
            "balance": LognormalSampler(mu="@region.log_wealth", sigma=1.0, decimals=2),
            "tier": CategorySampler(values=["basic", "plus", "premium"], weights=[7, 2, 1]),
        }),
    ],
    edges=[EdgeType(source="Account", target="Account", share=1.0,
                    relationships=[Relationship(name="PAYS", attributes={"amount": UniformSampler(low=5, high=500, decimals=2)})])],
    total_edges=4000,
    topology=SocialTopology(group="region"),
)
```

A parameter written as `"@factor.param"` varies by latent group. That is how attributes end up correlated with each other and, through the topology model, with structure. The samplers are `constant`, `category`, `subcategory`, `uniform`, `gaussian`, `lognormal`, `poisson`, `bernoulli`, `faker`, `expression`, `reference`, `mixture` and `foreign_key`. The full mechanism is in [docs/how-it-works.md](docs/how-it-works.md).

## The fraud pack

A bank's transaction graph is the most useful dataset a fraud team cannot share. GraphFaker generates one that behaves like it without containing anyone: customers, accounts, merchants and devices with correlated attributes; a transaction process with salaries, rent, repeat partners and seasonality; and money-laundering typologies injected on top with every account, role and transaction recorded. Realism is measured, not asserted (degree distribution, clustering, communities, assortativity against a random baseline), and so is how hard the fraud is to find (the AUC of every single-feature rule a detector would try first). The result loads into Neo4j, LadybugDB or DuckDB and verifies against the files it came from, with a blind copy for honest benchmarks. No real customer data goes in, so none can come out.

`fraud.generate` builds a bank and a period of activity: salary on payday, rent on the first, subscriptions, card payments that follow merchant popularity, transfers that go mostly to the same few contacts, seasonality by hour and weekday, amounts that scale with income. Then it injects laundering typologies and records them.

```python
from graphfaker.domains import fraud
from graphfaker.domains.fraud.hardness import hardness_report, realism_report
from graphfaker.domains.fraud.evaluate import evaluate

run = fraud.generate(scale=0.01, hardness="high", seed=42, workers=8)
run.tables.edges["TRANSFERS"]    # source, target, tx_id, timestamp, amount, memo, recurring
run.truth["patterns"]            # pattern_id, typology, is_fraud, accounts, roles, start, end
run.truth["accounts"]            # account_id, pattern_id, typology, role, is_fraud
run.truth["transactions"]        # tx_id, pattern_id, typology, is_fraud
print(hardness_report(run).summary())
print(evaluate(run, flagged_accounts=my_detector(run)).summary())
```

`scale` follows gen-fraud-graph: `1.0` is about 10M accounts and 90M transactions.

The typologies are `fan_in`, `fan_out`, `gather_scatter`, `scatter_gather`, `cycle`, `stack`, `bipartite` (the AMLworld set), plus `structuring` (deposits under the reporting threshold), `mule_network` (pass-through within hours, a shared device, freshly opened accounts), `bust_out` (credit built up then maxed out) and `synthetic_identity` (customers sharing phone, address and device). The edge tables carry no labels, and transaction ids and rows are in time order so neither reveals what was injected. Honest customers open accounts, share addresses and share devices too, so having one of those traits does not mean fraud, and `giveaway_report` checks it.

`hardness` (`low`, `medium`, `high`) blends signature amounts into legitimate ones, spreads timing from hours to weeks, overlaps rings, shrinks ring sizes, keeps or strips normal activity on pattern accounts, and adds decoys: payroll fan-outs, marketplace fan-ins and supplier cycles that are labelled as not fraud. `hardness_report` measures the result: for each single feature a simple rule might threshold on (amount, round amounts, proximity to the threshold, degree, pass-through, burstiness, account age), the AUC it achieves against the truth. On a 20K-account run:

| hardness | transaction `amount` AUC | best account-level feature AUC |
|---|---|---|
| low | 0.94 | 0.85 (`max_amount`) |
| medium | 0.79 | 0.75 (`max_amount`) |
| high | 0.62 | 0.73 (`in_partners`) |

Amount signals fade as intended. Degree fades less, because the scale convention gives an account about nine transactions a quarter and a ring adds partners an ordinary account does not have. The full method, every typology's signature, and what each hardness parameter changes are in [docs/fraud-generation.md](docs/fraud-generation.md).

`evaluate` scores flagged accounts and transactions at account, transaction and pattern level, the way gen-fraud-graph's evaluator does. From the command line: `graphfaker evaluate ./bank --accounts flagged.txt --ring-threshold 0.5`.

## Write, read, query

`run.write(dir)` writes Parquet (`nodes/`, `edges/`, `truth/`), `schema.yaml` and `manifest.json`. `GraphTables.read_parquet(dir)` and `Manifest.read(path)` read them back.

Sinks put the same tables into a database's own loader format:

| sink | what it writes | use |
|---|---|---|
| `load_tables`, `load_directory` | batched `UNWIND` writes into a **running** Neo4j over Bolt, including the truth as a subgraph | a Neo4j you already have up, or Aura; no restart, no file staging |
| `verify_tables`, `verify_directory` | every check in [docs/neo4j.md](docs/neo4j.md): counts, constraints, endpoint labels, per-property aggregates, sampled round trips, truth coverage | proving the load is the dataset, in CI |
| `write_ladybug`, `graphfaker load ladybug` | DDL, `COPY FROM` Parquet and the truth subgraph; loads and verifies when the `ladybug` driver is installed | an embedded graph database, one file, Cypher, no server; see [docs/ladybug.md](docs/ladybug.md) |
| `write_duckdb`, `graphfaker load duckdb` | the tables as DuckDB tables plus a `CREATE PROPERTY GRAPH` for SQL/PGQ pattern queries; DuckDB reads the Parquet itself | no graph database at all: SQL, with graph patterns, on the same files; see [docs/duckdb.md](docs/duckdb.md) |
| `to_hetero_data`, `write_pyg`, `graphfaker generate ... --sink pyg` | a PyTorch Geometric `HeteroData`: features encoded, `y` and `decoy` on accounts, `y` and `edge_time` on transactions, stratified train/val/test masks | training and evaluating GNNs against a known answer; see [docs/pyg.md](docs/pyg.md) |
| `write_neo4j_admin` | typed CSVs and the `neo4j-admin database import` command | the fastest path into Neo4j, offline, at any scale |
| `write_senzing`, `graphfaker generate ... --sink senzing` | Senzing-format records: the same company several times under several spellings, at addresses it shares with others, plus `entities.parquet` as the ground truth. Reads back through `graphfaker register` into LadybugDB, DuckDB or GraphML | running Senzing or any other resolver on data where the right answer is known; see [docs/senzing.md](docs/senzing.md) |
| `write_gen_fraud_graph` | gen-fraud-graph's `accounts/`, `transactions/`, `fraud/` layout | pipelines built on that generator |
| `export_csv`, `export_neo4j_csv`, `export_cypher` | from a NetworkX graph: CSV, neo4j-admin CSV, Cypher, openCypher, ISO GQL | Memgraph, Neptune, TigerGraph, any bulk loader |
| `export_graph` | GraphML | Gephi, Cytoscape, igraph |

```python
from graphfaker import GraphTables, Manifest
from graphfaker.sinks import Target, load_directory, verify_directory, write_ladybug, write_neo4j_admin

tables = GraphTables.read_parquet("bank")
write_neo4j_admin(tables, "bank/neo4j")
write_ladybug(tables, "bank", db_path="bank/graph.lbdb")

target = Target(database="fraud", password="...")
print(load_directory("bank", target, wipe_first=True).summary())
assert verify_directory("bank", target).ok
```

On the command line, `--sink parquet|neo4j|neo4j-admin|ladybug|duckdb|pyg|senzing|gen-fraud-graph` on `graphfaker fraud` and `graphfaker generate` (add `--blind` to keep the ground truth out of the database), and `graphfaker load neo4j|ladybug|duckdb` / `graphfaker verify neo4j|ladybug|duckdb` for a dataset already on disk. All three loaders put the truth in the graph the same way (`Pattern` nodes, `IN_PATTERN` memberships with roles, `is_fraud` on the money relationships) and verify the load with the same checks.

## Reproducibility

A run is a function of the schema (or domain options), the seed and the shard size. The number of workers, the machine and the process hash seed do not change the bytes. The same seed gives the same graph in any process.

That holds within a version. Across releases the bytes may change, because a faster or more realistic generator draws differently: 0.6.0 changed them and so did 1.0.0, and `HISTORY.rst` says so each time. `manifest.json` records the version that wrote a dataset, so pin the version next to the seed when a dataset has to come back exactly, in a paper or a benchmark:

```sh
pip install graphfaker==1.0.0
graphfaker fraud --scale 0.01 --seed 42 --out ./bank
```

```python
GraphFaker(seed=42).generate_graph(source="faker", total_nodes=100)
fraud.generate(scale=0.001, seed=42)
```

## Command line

Every domain can be generated from the command line. `graphfaker domains` shows what is available and which options each one takes; `graphfaker generate <domain>` runs one, with the domain's options passed as `--name value`.

```sh
graphfaker domains
```

```
fraud: A bank: customers, accounts, merchants, devices; transactions; labelled laundering typologies.
    --scale <float>  default 0.001
    --hardness <low | medium | high>  default 'medium'
    --period-days <int>  default 90
    ...
social: People, places, organizations, events and products with realistic social structure.
    --total-nodes <int>  default 100
    --total-edges <int>  default 1000
    --topology <realistic | uniform>  default 'realistic'
    --communities <int | None>  default None
```

Generate a social graph of 2,000 people, places, organizations, events and products with 12,000 relationships:

```sh
graphfaker generate social --total-nodes 2000 --total-edges 12000 --seed 42 --out ./social
```

Generate a bank with 100K accounts and labelled laundering patterns that are hard to find:

```sh
graphfaker generate fraud --scale 0.01 --hardness high --seed 42 --out ./bank
```

Or generate from a schema file, which is how you get a graph of your own without writing Python. Start from a built-in schema, edit it, run it:

```sh
graphfaker schema social --total-nodes 500 --out my_graph.yaml     # a domain's schema as YAML, with its options applied
graphfaker generate --schema my_graph.yaml --seed 42 --out ./my_graph
```

The file is the same `schema.yaml` every run writes next to its data, so a dataset can be regenerated, or varied, from the file it came with; `graphfaker validate` checks an edited file before a run. `graphfaker schema fraud` prints the bank's entity schema with a note that its transactions and patterns come from code; `graphfaker generate fraud` is the way to get the bank. For a pack that declares a process, `graphfaker schema` prints that above the entity schema: where each channel's volume comes from, when it happens and what the amounts look like.

With `graphfaker[llm]` installed, `schema draft` writes one from a description instead of from a pack:

```sh
graphfaker schema draft "a hospital: patients, doctors, wards, and admissions over time" --out hospital.yaml
```

A model writes the YAML, pydantic checks it, and the file is the deliverable: read it, fix the counts, commit it, and it is an ordinary schema from then on. The API key is read from a project `.env` if there is one, so there is nothing to export; anything already in the environment wins, and `graphfaker info` says which file was used without printing what is in it. A model never runs during `generate`, so a dataset stays a pure function of its schema file and its seed. `--provider`, `--model` and `--base-url` choose where to ask (a local OpenAI-compatible server works); the summary goes to stderr so the YAML on stdout can be piped. See [the semantic layer](docs/semantic-layer.md) for what it is and is not for.

Both commands write `nodes/`, `edges/`, `truth/`, `schema.yaml` and `manifest.json` under `--out`. Options shared by every domain:

| option | meaning |
|---|---|
| `--out DIR` | where to write (default `graphfaker_out`) |
| `--seed N` | reproducible output; the same seed gives the same bytes on any machine, with the same version of GraphFaker |
| `--schema FILE` | generate from a schema YAML instead of a named domain (`--shard-size N` sets the rows per shard, default 10000, and is part of what the seed reproduces) |
| `--workers N` | processes for node sampling; faster, does not change the result |
| `--sink parquet\|neo4j\|neo4j-admin\|ladybug\|duckdb\|pyg\|senzing\|gen-fraud-graph` | also load a live database, or write a loader layout (Parquet is always written) |
| `--quiet`, `-q` | no progress logging; warnings and errors only |
| `--coverage` | print what the dataset contains: every shape in the pack's catalogue, how many of each, the roles their members filled, where the pattern events sit in the ordinary process, which parts of the population were recruited, and each shape against the decoy that imitates it |
| `--json` | when done, print the manifest (and for `fraud`, the hardness, realism and coverage reports) as one JSON document on stdout. Logging goes to stderr, so a pipeline can read stdout |

Three commands look at datasets and schema files without generating anything. `graphfaker inspect ./bank` reads the manifest and the file layout and prints what a directory contains (schema, seed, versions, counts, which truth tables are there, the domain options), with `--json` for scripts. `graphfaker validate my_graph.yaml other.yaml` checks schema files with the same rules `generate --schema` applies and exits non-zero if any fails; `--verbose` reads a schema back to you, with each attribute's sampler and each edge family's budget divided by its source rows, which is the number that says whether every purchase has a payment. `graphfaker evaluate ./bank --accounts flagged.txt --json` scores a detector's output as JSON; `--miss-cost 20` adds priced columns, saying what a missed fraud is worth in false alerts, which is the only way to see that a detector ranking well at 0.85 AUC can still cost as much as raising no alerts.

### What the options mean

**Options every domain has**

- `--seed N`: any whole number. Generation is random, but the randomness is derived from the seed, so the same seed with the same options produces the same bytes on any machine. Use a seed when you want a dataset others can regenerate (a benchmark, a tutorial, a bug report). Leave it out and every run produces a different dataset.
- `--out DIR`: the folder to write. It will contain `nodes/`, `edges/`, `truth/`, `schema.yaml` and `manifest.json`. The manifest records the seed and every option, so a run can always be reproduced from its folder.
- `--workers N`: how many processes generate node attributes. Use it on large runs; it changes the speed and nothing else.
- `--sink`: what else to do besides writing Parquet. `neo4j` loads a running Neo4j over Bolt (configured with `NEO4J_URI`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`); `ladybug` builds an embedded graph database you can query in Cypher; `duckdb` builds a DuckDB file with a SQL/PGQ property graph on the tables; `pyg` writes a PyTorch Geometric `HeteroData` with labels and splits to `graph.pt`; `neo4j-admin` writes CSVs and the `neo4j-admin database import` command; `gen-fraud-graph` writes the layout of Santander's generator for pipelines built on it.

**`fraud` options** (see [docs/fraud-generation.md](docs/fraud-generation.md) for the mechanics)

- `--scale`: the size of the bank. `1.0` follows gen-fraud-graph's convention of about 10 million accounts and 90 million transactions; everything else scales with it. Pick from this table:

  | scale | accounts | transactions | patterns | typical time on a laptop |
  |---|---|---|---|---|
  | 0.001 | 10,000 | 90,000 | 22 | a second |
  | 0.01 | 100,000 | 900,000 | 22 | a few seconds |
  | 0.1 | 1,000,000 | 9,000,000 | 100 | under a minute |
  | 1.0 | 10,000,000 | 90,000,000 | 1,000 | a minute and a half and 5 GB of memory with `--workers 6 --low-memory` |

- `--transactions-per-account`: how busy the bank is, 9 by default. Raise it for more transactions without more customers; `--scale 1.0 --transactions-per-account 50` is about 500 million. The patterns stay the same, so fraud becomes a smaller share.
- `--low-memory`: write straight to disk instead of building the bank in memory first. The files are the same. Use it from about `--scale 0.5` on a 16 GB machine. It writes Parquet only and skips the reports. Above 200 million transactions each kind is written as a folder of parts (`edges/PAYS.parquet/part-00000.parquet` and on), which Polars, pyarrow, DuckDB and Spark read by the folder's name.
- `--rates published`: draw the bank with rates from published payment statistics instead of the pack's assumptions: about 87 transactions an account a quarter, far fewer wires, daytime hours, more credit cards. About ten times bigger at the same `--scale`, and fraud is harder to find. See [docs/fraud-generation.md](docs/fraud-generation.md).
- `--count-signal` (0 to 1): how much fraud shows in how often accounts transact and with how many partners, as it does in AMLworld. Off by default.
- `--drift` (0 to 1): how much fraud changes over the period: new schemes late, amounts that look more ordinary. Off by default, so a time split and a random split agree.

- `--hardness`: how well the injected fraud hides in normal activity. It changes the amounts, the timing, the ring sizes, whether pattern accounts also have ordinary activity, and whether look-alike legitimate structures (decoys) are added.

  | level | what the fraud looks like | use it for |
  |---|---|---|
  | `low` | round amounts, a whole pattern within hours, single-purpose accounts, no decoys; a simple rule finds most of it | demos and tutorials where the pattern should be visible |
  | `medium` | half the amounts look ordinary, patterns spread over days, most pattern accounts also behave normally, decoys added | the default; realistic enough to develop against |
  | `high` | amounts and timing look ordinary, small rings, all pattern accounts behave normally, as many decoys as patterns; only structure and context give it away | benchmarking detectors and graph algorithms |

  `graphfaker fraud` prints a hardness report that measures this: for each simple feature (amount, round numbers, degree, and so on), how well a threshold on it alone separates fraud from legitimate accounts.

- `--period-days` and `--period-start`: the span of transaction history, 90 days from 2024-01-01 by default. Longer periods give recurring flows more cycles and patterns more room.
- `--reporting-threshold`: the cash reporting threshold that structuring stays under, 10,000 by default.
- `--patterns`: override how many of each typology to inject, for example `--patterns '{"cycle": 10, "fan_in": 5}'`. By default the count follows `--scale` with at least two of each.
- `--regions`: the number of latent regions (8 by default). Income, balances, merchant choice and transfer partners are correlated within a region.

**`social` options**

- `--total-nodes`: how many nodes, split 50% people, 20% places, 15% organizations, 10% events, 5% products.
- `--total-edges`: how many relationships across the seven edge families (friendships, where people live and work, what organizations make, and so on).
- `--communities`: how many latent communities. Ages, education and regions cluster by community, and people mostly connect within their community. Defaults to about one per 25 nodes.
- `--topology`: `realistic` forms edges by preferential attachment, triadic closure and homophily; `uniform` connects nodes at random and exists only to show the difference.

Load the bank into a graph database you can query. Into a running Neo4j, which then verifies itself against the Parquet it came from:

```sh
pip install 'graphfaker[neo4j]'
export NEO4J_PASSWORD=...
graphfaker load neo4j ./bank --database fraud --create
```

```
loaded into database 'fraud' in 81.4s (16,511 rows/s)
  nodes    255,772  Account=100000, Counterparty=200, Customer=71429, Device=82143, Merchant=2000
  edges  1,088,552  OWNS=100000, PAYS=619689, TRANSFERS=247336, USES=87093, WIRES=34434
  truth        622  Pattern=33, IN_PATTERN=205, PAYS.is_fraud=31, TRANSFERS.is_fraud=345, Region=8

PASS: 154/154 checks on database 'fraud'
```

`--blind` loads the graph without the ground truth, so the same dataset can still be used as an unbiased benchmark. [docs/neo4j.md](docs/neo4j.md) covers the checks, a scored Cypher cookbook for the laundering typologies, and when to prefer the offline importer instead.

Or into an embedded database, or as Neo4j import files:

```sh
graphfaker generate fraud --scale 0.01 --seed 42 --out ./bank --sink ladybug        # ./bank/graph.lbdb, query it in Cypher
graphfaker generate fraud --scale 0.01 --seed 42 --out ./bank --sink duckdb         # ./bank/graph.duckdb, query it in SQL/PGQ
graphfaker generate fraud --scale 0.01 --seed 42 --out ./bank --sink neo4j-admin    # ./bank/neo4j/, run import.sh
```

`graphfaker fraud` is a shortcut for the fraud domain that also prints the hardness, realism and coverage reports:

```sh
graphfaker fraud --scale 0.01 --hardness medium --seed 42 --out ./bank
```

The three answer different questions and the third is the one people ask first. Hardness says how hard the
injected patterns are to find. Realism says how much the ordinary process looks like the world. **Coverage says
what is actually in the dataset**: whether all fourteen shapes are present or a small run produced nine copies of
the commonest one, which roles the members filled, whether any pattern happened at three in the morning or on a
four-figure sum, which parts of the population were never recruited, and whether every shape got the decoy that
makes its precision measurable. It is computed from the truth tables and the pack's catalogue, so every domain
that injects anything gets it:

```sh
graphfaker generate supply_chain --scale 0.01 --seed 42 --out ./chain --coverage
```

Nothing in it is a verdict. A gap can be the right answer: a small run cannot carry fourteen shapes at a floor of
two, and some typologies genuinely only happen on weekdays. It says what is there so you can decide.

Score a detector's flagged accounts (one id per line) against the truth of a run:

```sh
graphfaker evaluate ./bank --accounts flagged.txt --ring-threshold 0.5
```

`graphfaker gen` is the other entry point, and the two do different jobs. `generate` and `fraud` run the schema engine and write tables, ground truth and a manifest. `gen` loads a real-world network or builds a quick in-memory social graph and exports it as a single file (`--format graphml|csv|neo4j-csv|cypher|opencypher|gql`). Both are supported in 1.x; use the engine for datasets you will load into a database or train on, and `gen` for a real-world network or a one-file export:

```sh
graphfaker gen --fetcher osm --place "Berlin, Germany" --network-type drive --export berlin.graphml
graphfaker gen --fetcher flights --country "United States" --year 2024 --month 1 --export flights.graphml
graphfaker gen --fetcher faker --total-nodes 500 --total-edges 2500 --format cypher --export social.cypher
graphfaker gen --fetcher senzing --path register.jsonl --limit 100000 --export register.graphml
graphfaker gen --fetcher senzing --path ODO_SENZING.zip --state NV --city "Las Vegas" --export vegas.graphml
```

`graphfaker register PATH` says what a Senzing register contains before you load it: record types, pointer roles, the attributes on each kind of record and how often they are there, and what a load would not keep. It streams and holds nothing, and `--limit` is spread across the shards of a sharded export rather than spent on the first one. With `--out DIR` it loads the register as node and edge tables instead, and `--sink duckdb|ladybug|neo4j-admin` takes it into a database in the same step; after that every `graphfaker load` and `verify` command works on the directory.

`graphfaker --help` and `graphfaker <command> --help` list every option. `graphfaker --version` prints the version; `graphfaker info` prints it with the versions of the libraries that decide reproducibility (polars, numpy, pyarrow, faker, networkx) and which extras are installed, which is the first thing to paste into a bug report or to check inside a container.

## Entity resolution

Knowledge graphs built by extraction often contain the same real-world entity as several nodes. `resolve()` scores candidate pairs on attribute similarity and on neighbourhood overlap, the signal a tabular record-linkage tool cannot see, then merges each cluster onto one node.

```python
gf = GraphFaker(seed=42)
gf.generate_graph(source="faker", total_nodes=500, total_edges=2000)
result = gf.resolve(on=["name", "email"], threshold=0.85)
print(result.report())
clean = result.apply()          # a merged copy; the original is untouched
```

`structural_weight` sets how much shared-neighbour evidence may raise a pair's score (0 gives plain attribute matching). Shortened names such as `"Hill"` against `"Allison Hill"` are floored at `token_subset_floor` so that the decision is left to the graph. `evaluate_clusters(predicted, gold)` scores a clustering you already have labels for (pairwise and B-cubed F1).

## Measuring entity duplication

`graphfaker.corpus` writes documents whose entities are known in advance, so you can count how many nodes a graph builder creates per real entity. The text is clean English and every entity is unambiguous to a reader, so a correct pipeline scores zero.

```python
from graphfaker.corpus import generate_corpus, duplication_report

corpus = generate_corpus(seed=42, n_entities=60, n_documents=80)
corpus.write("corpus/")                      # documents plus gold.json
report = duplication_report(extracted_graph, corpus, framework="my-pipeline")
print(report.summary())
```

[docs/notebooks/duplication_experiment.ipynb](docs/notebooks/duplication_experiment.ipynb) runs this end to end with Cognee and repairs the result with `resolve()`.

For companies rather than documents, [docs/notebooks/register_resolution.ipynb](docs/notebooks/register_resolution.ipynb) does the paired version: the same resolver on a real company register, where there is no gold and therefore no score, and on a generated one whose names and addresses carry a register's measured shape, where `evaluate_clusters` can say what it got. It is also where the address trap is visible: one registered agent's address holds 99,522 companies, so matching companies on their address takes precision to 0.03.

## Performance and limits

Generation is linear in the size of the data. A laptop with an Intel Core Ultra 7 255H (16 cores, 20 GB given to Linux), writing included:

```sh
graphfaker fraud --scale 1.0 --seed 42 --workers 6 --low-memory --out ./bank
```

| accounts | transactions | time | peak memory | files |
|---|---|---|---|---|
| 1M | 9M | 13 s | 1.1 GB | 0.2 GB |
| 10M | 90M | 73 to 89 s | 4.9 GB | 1.9 GB |
| 22.5M | 200M | 3.5 to 4.2 min | 10.3 GB | 4.1 GB |
| 10M, busier (`--transactions-per-account 50.5`) | 496M | 4.6 to 5.7 min | 4.8 GB | 6.4 GB |

On AWS with 16 vCPUs, a bank of 100 million accounts and 1,005,723,708 transactions took 18 minutes and 43 GB, and with 8 vCPUs, 10,010,077,938 transactions took 1 hour 46 minutes and the same 43 GB, every row checked; [benchmarks/billion](benchmarks/billion/README.md) has both and checks that the bank is still useful.

The ranges are two runs on a laptop that was doing other work. Memory follows the number of accounts, not transactions. With one worker, 90M took 165 s. Without `--low-memory` the whole bank is held in memory: 4.8 GB for 27M transactions, and more than 12 GB for 90M.

A GPU would not help much. It is far faster at one step, picking a random account by weight, but that and every other step it could take add up to about a sixth of a run, and the rest is text and file writing. [docs/scaling.md](docs/scaling.md) has the comparison.

Two other limits are unchanged. The social topology model is sequential and suits graphs up to about a million edges, which takes about 105 s (122,000 edges in 6.8 s). Balances are not tracked as a running ledger, so an account's balance is a starting attribute rather than the sum of its transactions.

Datasets changed in 0.6.0: a run is still a pure function of its seed and shard size, but the attribute values differ from 0.5.0's for the same seed, because columns now come from the shard's numpy stream rather than from Faker's call sequence, and edge counts move by about 0.15% as a consequence. Structure and distributions are unchanged.

[docs/scaling.md](docs/scaling.md) has the measurements (the seven-scale curve on two machines, the phase split, workers against Amdahl's bound, memory) and [docs/scaling-and-realism.md](docs/scaling-and-realism.md) what they mean: why speed is what makes a rare-event benchmark usable, why realism is the harder axis, and a measured comparison with gen-fraud-graph. The harness and the raw results are in `benchmarks/`.

## Notes on network access

The `flights` fetcher downloads from BTS and OpenFlights with TLS verification enabled. If your system fails to validate the BTS certificate chain, set `GRAPHFAKER_INSECURE_TLS=1` to opt out; this logs a warning and means the downloaded data is no longer authenticated.

## Documentation

Full documentation: https://graphfaker.readthedocs.io

If you find this project useful, star the repository to support the work and help others discover it.

## License

MIT. See [LICENSE](LICENSE).

## Credits

Some of this design is borrowed, and the debts are worth naming.

- [gen-fraud-graph](https://github.com/SantanderAI/gen-fraud-graph) by the Santander AI team (Apache-2.0). The scale convention (`1.0` is about 10M accounts and 90M transactions), the idea of hardness presets, decoy patterns that are legitimate on purpose, a verification step, the three levels the evaluator scores at (accounts, transactions, patterns) and the `accounts/`, `transactions/`, `fraud/` layout that `write_gen_fraud_graph` reproduces all come from it, so that datasets from the two generators are comparable and a pipeline built on one can switch to the other. Their framing, realistic financial data with no real customer in it, is the one the fraud pack sets out to earn: the background traffic has to be realistic enough that laundering is hard to find in it. No code was copied.
- [AMLworld](https://arxiv.org/abs/2306.16424) (Altman et al., 2023). The first seven laundering typologies (fan-in, fan-out, gather-scatter, scatter-gather, cycle, stack, bipartite) follow its catalogue, which is the shared vocabulary of the AML benchmarking literature.
- [NVIDIA Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner). Not a dependency, but the reference point for what a synthetic data product looks like: it generates the tables, GraphFaker generates the connections, and the latent factors here are a graph-shaped answer to the problem its column dependencies solve for rows.
- NetworkX, Polars, Apache Arrow, Faker, Pydantic, OSMnx, and the Neo4j, LadybugDB and DuckDB / DuckPGQ projects, which do the heavy lifting under every command.

The project was started from Cookiecutter's `audreyr/cookiecutter-pypackage` template.
