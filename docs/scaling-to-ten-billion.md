# Ten billion transactions, and what bigger is good for

Notes from making GraphFaker 1.8 and 1.9. The measurements are in [benchmarks/billion](https://github.com/graphgeeks-lab/graphfaker/tree/main/benchmarks/billion) and on the [scaling page](scaling.md); this is the story of getting there, and what we found size is good for.

We set out in December 2026 to find how big a synthetic bank GraphFaker could make before something broke. A full-size bank of ten million accounts and ninety million transactions already took about eight minutes. We wanted to know whether a billion was possible, and whether a billion was worth having. The first question turned out to be the easier one.

## Why we wanted it bigger at all

Fraud is rare. In a bank of a million accounts at our medium difficulty, about five hundred of them launder money, and once some are set aside for training, a test gets about a hundred. The error bar on a hundred cases is wide enough to hide most of the differences you care about. Two detectors can score the same, not because they are equal but because a hundred cases can't tell them apart. The only fix is more fraud to test on, and the only way to get more fraud while keeping it rare is a bigger bank.

So size isn't a vanity number here. It decides whether a comparison means anything.

## We were using one core in sixteen

Our first instinct was a GPU. Before buying one, we measured where the time went. GraphFaker was using about one core of the sixteen on the laptop. Most of a run was one thread turning transactions into text as soon as it made them, then sorting that text by time so the planted fraud wouldn't sit at the end of the file.

The change that mattered was boring. A transaction now stays as 26 bytes of numbers until the very last step, instead of about 200 bytes of text being moved around. Transactions are filed by the slice of the day they happen in, and each slice is small enough to sort on its own. Many slices are written at once, and the ones waiting go to disk. The GPU, when we tried it, was 18 times faster than twelve CPU threads at one job, picking a random account by weight. Everything it could take on added up to about a sixth of a run. We left it out.

We held ourselves to one rule throughout: the same seed has to give the same bank, row for row. Every speed-up was checked by generating banks before and after and comparing every table. Threads, slices, memory or disk, the output doesn't change. That rule is what lets anyone reproduce a result from a seed, and it ruled out several shortcuts that would have been faster.

## Memory follows customers, not transactions

The second thing we learned was where memory goes. Generating a bank needs every account's activity level, owner and regular partners in memory at once, about half a gigabyte for every million accounts. The transactions themselves can wait on disk. So a bank of a hundred million accounts needed 43 GB whether it made one billion transactions or ten billion. That one fact decides what a machine can do: the limit is how many customers there are, not how busy they are.

## Big data finds the bugs small data hides

We built a checker that reads every row back against the [ground truth](ground-truth.md): every id present once, every file in time order, every planted transaction there and touching the ring it belongs to, no account trading before it was opened. On banks of a few million rows it found nothing. At ninety million it found 38 transactions dated before their account existed. A mule recruited into a second ring had been given an opening date after its first ring had already used it. No test on a small bank had ever shown it, and a detector could have used it to cheat. It's fixed, with a test that fails on the old code.

Checking the other two kinds of graph as they grew turned up worse. In the supply chain, every planted invoice carried a reference like `evt_p12`, which named it outright. In the pharma knowledge graph, the papers behind the hidden gene–disease links sat in one block of their table, so the order of the rows gave away about a quarter of the hidden links. Both were fixed in 1.8.0, with tests.

## A billion, on a machine we rented

The billion ran on a cloud machine. The first one, a cheap spot machine, was taken back by AWS halfway through, after the bank was made but before we had finished testing it. Since then long jobs run on machines that can't be taken back, and copy their results off as they go. With 16 virtual CPUs the bank of 100 million accounts and a billion transactions took 18 minutes.

## Is bigger any use?

This was the question that mattered. We trained seven detectors, from logistic regression to graph neural networks, on banks of one, ten and a hundred million accounts. Each got the same number of fraud cases to learn from, and we wrote down before running what would count as failure.

![Same detector, bigger bank: same score, narrower error bar](images/ten-billion-scores.png)

The scores stayed put: an edge-aware graph network scored 0.954, 0.962 and 0.964. A detector trained on the ten-million bank did as well on the hundred-million one as a detector trained there. And the error bars shrank about tenfold. At a million accounts, boosted trees and GraphSAGE tied at 0.929. At a hundred million, GraphSAGE was clearly ahead, 0.929 to 0.912. That is what the size buys: not a different answer, a sharper one. Of the 28 checks we set, 27 passed. The one miss was over its limit by 0.0004.

## Busier is harder, and our banks were too quiet

The size experiment had a side effect. When the same customers make ten times as many payments, every graph detector gets worse, and how much of an account's history a model looks at starts to matter. A graph network that looks at 32 of an account's transactions falls behind boosted trees. Give it 160 and it's back ahead.

That made us check how busy our banks were. We had been generating nine transactions per account per quarter. The Federal Reserve's payments diary puts real consumers at 47 payments a month, which is closer to 87 per account per quarter. Our default bank was about ten times too quiet, and a quiet bank makes detectors look better than they are. GraphFaker 1.9 adds published rates as an option ([`--rates published`](fraud-generation.md)): busier accounts, far fewer wire transfers, spending in daytime hours, more credit cards. With them, fraud is harder to find.

## Ten billion

So we made a busy one. A hundred million accounts at about a hundred transactions each, 10,010,077,938 transactions, took an hour and 46 minutes on a cloud machine with 8 virtual CPUs, in the same 43 GB. Checking it took longer than we expected. Our checker ran out of memory twice: first because it kept a yes-or-no list with an entry for every transaction, then because the rows it kept for the fraud still pointed at the text of everything around them. The third version read all ten billion rows back in about an hour, in 9 GB, and found nothing wrong.

## What's possible right now

| Graph | Largest so far | Time | Memory |
|---|---|---|---|
| Bank | 100M accounts, 10 billion transactions | 1 h 46 min, 8 vCPUs | 43 GB |
| Bank | 100M accounts, 1 billion transactions | 18 min, 16 vCPUs | 43 GB |
| Supply chain | 474 million links, the largest the pack allows | about 8 min on a laptop | 4 GB |
| Pharma knowledge graph | 21 million links | under 2 minutes on a laptop | 3 GB |

The pharma graph stops early on purpose. A human genome has about 20,000 genes, and GraphFaker already has that many at full size. Making it bigger by inventing genes would make it less true, so instead it grows the evidence about the same genes: papers, compounds, trials.

The next step is drawing transactions in parallel. It's the one part of a run still on a single core, half the time at ten billion. After that, a hundred billion looks like one large machine with fast local disk, not a cluster.

## What it doesn't tell you

GraphFaker agrees with itself at every size. That isn't the same as agreeing with a real bank, and a score on a synthetic bank is not a score in production. Most people don't need a billion rows either: ten million accounts is enough for everyday work. Bigger is for telling two close models apart, for feeding a model that needs a lot of examples, and for finding out what breaks.

Everything is open: [the code](https://github.com/graphgeeks-lab/graphfaker) and [the benchmark](https://github.com/graphgeeks-lab/graphfaker/tree/main/benchmarks/billion), misses included.

How big does your test data need to be before you trust the winner?
