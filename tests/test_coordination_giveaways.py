"""A campaign's links must not show that they were planted.

Planted device links and follows used to be the last rows of their files, and each kind carried
one date: the day before the period for devices, three days before it for follows.
Sockpuppets also kept their own device besides the shared one, and nobody else had two.
"""

from types import SimpleNamespace

import polars as pl
import pytest

from graphfaker.domains.coordination import generate, playbooks
from graphfaker.domains.coordination.generate import _apply_shared_devices

SCALE = 0.002
LINKS = {"USES": "first_seen", "FOLLOWS": "since"}


@pytest.fixture(scope="module", params=["low", "medium", "high"])
def planted(request):
    """A run and, for each kind of link, its rows with a ``planted`` column."""
    caught = {}
    inject = playbooks.inject

    def spy(rng, pop, *args):
        caught["injection"], caught["pop"] = inject(rng, pop, *args), pop
        return caught["injection"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(playbooks, "inject", spy)
        run = generate(scale=SCALE, seed=3, tradecraft=request.param)

    accounts, devices = caught["pop"].account_ids, run.tables.nodes["Device"]["id"]
    pairs = {
        "USES": (caught["injection"].shared_devices, devices),
        "FOLLOWS": (caught["injection"].extra_follows, accounts),
    }
    links = {}
    for name, (rows, targets) in pairs.items():
        marked = pl.DataFrame(
            {
                "source": accounts.gather([a for a, _ in rows]),
                "target": targets.gather([b for _, b in rows]),
                "planted": True,
            }
        ).unique()
        links[name] = run.tables.edges[name].join(
            marked, on=["source", "target"], how="left", maintain_order="left"
        ).with_columns(pl.col("planted").fill_null(False))
        assert links[name]["planted"].sum() >= 5
    return run, links


@pytest.mark.parametrize("name", LINKS)
def test_no_date_is_mostly_planted_links(planted, name):
    frame = planted[1][name]
    by_day = frame.group_by(LINKS[name]).agg(pl.len().alias("links"), pl.col("planted").sum())
    # A day with a handful of links is too small to judge.
    crowded = by_day.filter(pl.col("links") >= 20)
    assert crowded.height
    assert (crowded["planted"] / crowded["links"]).max() < 0.2
    # And the planted links are not bunched on a few days.
    assert by_day["planted"].max() <= max(3, 0.05 * by_day["planted"].sum())


def test_every_account_has_one_device(planted):
    """A second device would mark a sockpuppet, so each moves to the shared one."""
    run, _ = planted
    uses = run.tables.edges["USES"]
    assert sorted(uses["source"]) == sorted(run.tables.nodes["Account"]["id"])


def test_sockpuppets_share_a_device(planted):
    """The signature has to survive: a cluster still posts from one device."""
    run, _ = planted
    clusters = run.truth["accounts"].filter(pl.col("playbook") == "sockpuppet_cluster")
    devices = clusters.join(run.tables.edges["USES"], left_on="account_id", right_on="source")
    per_cluster = devices.group_by("campaign_id").agg(pl.col("target").n_unique())
    assert per_cluster.height and (per_cluster["target"] == 1).all()


def test_an_account_in_two_clusters_keeps_one_device():
    uses = pl.DataFrame({"source": ["a", "b", "c"], "target": ["x", "y", "z"], "first_seen": [1, 2, 3]})
    pop = SimpleNamespace(account_ids=pl.Series(["a", "b", "c"]))
    devices = pl.DataFrame({"id": ["x", "y", "z"]})
    injection = SimpleNamespace(shared_devices=[(0, 2), (1, 2), (1, 0)])
    moved = _apply_shared_devices(uses, pop, devices, injection)
    assert moved.rows() == [("a", "z", 1), ("b", "z", 2), ("c", "z", 3)]


def test_planted_follows_are_as_old_as_organic_ones(planted):
    follows = planted[1]["FOLLOWS"]
    ages = follows.group_by("planted").agg(pl.col("since").cast(pl.Int32).median())
    by_kind = dict(ages.iter_rows())
    assert abs(by_kind[True] - by_kind[False]) < 40


@pytest.mark.parametrize("name", LINKS)
def test_a_links_place_in_its_file_follows_from_its_contents(planted, name):
    """Rows sorted by account, date and target leave no trace of which came last."""
    run, links = planted
    place = {a: i for i, a in enumerate(run.tables.nodes["Account"]["id"])}
    frame = links[name]
    keys = [(place[s], d, t) for s, d, t in frame.select("source", LINKS[name], "target").iter_rows()]
    assert keys == sorted(keys)
    n = int(frame["planted"].sum())
    assert frame["planted"].tail(n).mean() < 0.5
