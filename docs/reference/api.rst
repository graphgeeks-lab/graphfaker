Python API
==========

The public surface, by layer. Everything below is importable from the module named in each heading; the most used names are also exported from ``graphfaker`` itself (``GraphFaker``, ``GraphSchema``, ``GraphTables``, ``GraphRun``, ``Manifest``, ``generate``).

Entry points
------------

There are two, and they are for different things. :func:`graphfaker.engine.generate` (below) runs a schema and returns a :class:`~graphfaker.engine.run.GraphRun`: tables, ground truth and a manifest, which is what every sink, the verifier and the metrics take. :class:`~graphfaker.core.GraphFaker` is the NetworkX-facing path: the real-world
loaders (OpenStreetMap, flights, Wikipedia), a quick in-memory social graph, and the single-file exports. Both are stable for 1.x.

.. automodule:: graphfaker.core
   :members: GraphFaker

Schema
------

.. automodule:: graphfaker.schema.graph
   :members: GraphSchema, NodeType, EdgeType, Relationship, LatentFactor, DegreeDerived, RealismTargets

.. automodule:: graphfaker.schema.samplers
   :members: ConstantSampler, CategorySampler, SubcategorySampler, UniformSampler, GaussianSampler, LognormalSampler, PoissonSampler, BernoulliSampler, FakerSampler, ExpressionSampler, ReferenceSampler, MixtureSampler, ForeignKeySampler

.. automodule:: graphfaker.schema.topology
   :members: SocialTopology, UniformTopology, NumericAffinity

Engine
------

.. automodule:: graphfaker.engine.run
   :members: generate, GraphRun, Manifest, fingerprint

.. automodule:: graphfaker.engine.seeding
   :members: Streams

.. automodule:: graphfaker.schema.samplers
   :members: describe_sampler, clock_dependent

.. automodule:: graphfaker.schema.process
   :members: TimingModel, HourProfile, HourWindow, QuarterEndBoost, MonthlySchedule, Lognormal, Mixture, Rounding, ActorMix, ChannelSpec, ProcessSpec

.. automodule:: graphfaker.engine.process
   :members: day_weights, timestamps, hours_of_day, monthly_dates, schedule_days, amounts, round_amounts, blocks, channel_counts, actor_counts, actor_mix_matrix, split_by_mix, describe, describe_process

.. automodule:: graphfaker.engine.addresses
   :members: AddressProfile, REGISTER, RETAIL, UNIQUE, allocate, assign, shared_addresses, reuse_stats

.. automodule:: graphfaker.engine.names
   :members: NameProfile, company_names, suffixes, variants, stem, collision_stats

.. automodule:: graphfaker.engine.people
   :members: PeopleProfile, REGISTER, EVERY_COMPANY, attach, allocate, person_variants

.. automodule:: graphfaker.engine.coverage_report
   :members: CoverageReport, coverage_report

.. automodule:: graphfaker.engine.coverage
   :members: Attribute, CoverageProfile, REGISTER, COMPLETE, apply, address_index, coverage_stats, websites, linkedin_urls, placekeys, geo, lei_numbers, npi_numbers, registration_numbers

Semantic layer
--------------

.. automodule:: graphfaker.llm
   :members:

.. automodule:: graphfaker.llm.providers
   :members: Provider, AnthropicProvider, OpenAICompatibleProvider, RecordedProvider, ProviderError, get_provider

.. automodule:: graphfaker.llm.draft
   :members: draft, DraftResult, DraftError, build_prompt, sampler_contract, extract_yaml

Tables
------

.. automodule:: graphfaker.backends.tables
   :members: GraphTables

Domains
-------

.. automodule:: graphfaker.domains.registry
   :members: Domain, register, available, get

.. automodule:: graphfaker.domains.social
   :members: schema, generate, SocialOptions

.. automodule:: graphfaker.domains.fraud.config
   :members: FraudConfig, HardnessProfile

.. automodule:: graphfaker.domains.fraud.generate
   :members: generate, generate_to

.. automodule:: graphfaker.domains.fraud.hardness
   :members: hardness_report, realism_report, HardnessReport

.. automodule:: graphfaker.domains.fraud.giveaways
   :members: giveaway_report, GiveawayReport

.. automodule:: graphfaker.domains.fraud.evaluate
   :members: evaluate, Evaluation, Scores

Databases and files
-------------------

.. automodule:: graphfaker.sinks.ladybug
   :members: load_directory, load_tables, write_ladybug, verify_directory, verify_tables, ladybug_script

.. automodule:: graphfaker.sinks.duckdb
   :members: load_directory, load_tables, write_duckdb, verify_directory, verify_tables, duckdb_script, property_graph

.. automodule:: graphfaker.sinks.pyg
   :members: to_hetero_data, write_pyg, from_directory, arrays, encode_features, GraphArrays

.. automodule:: graphfaker.sinks.neo4j_live
   :members: Target, load_directory, load_tables, LoadReport

.. automodule:: graphfaker.sinks.neo4j_verify
   :members: verify_directory, verify_tables

.. automodule:: graphfaker.sinks.verify
   :members: verify, Backend, CypherBackend, Verification, Check, aggregate_plan

.. automodule:: graphfaker.sinks.neo4j
   :members: write_neo4j_admin

.. automodule:: graphfaker.sinks.gen_fraud_graph
   :members: write_gen_fraud_graph

.. automodule:: graphfaker.export
   :members: export_csv, export_neo4j_csv, export_cypher

Metrics, resolution, corpus
---------------------------

.. automodule:: graphfaker.metrics
   :members: graph_stats, compare_topology, numeric_assortativity

.. automodule:: graphfaker.resolve
   :members: resolve_entities, merge_clusters, evaluate_clusters, ResolutionResult

.. automodule:: graphfaker.corpus
   :members: generate_corpus, duplication_report, Corpus, DuplicationReport

Real-world sources
------------------

.. automodule:: graphfaker.fetchers.osm
   :members: OSMGraphFetcher

.. automodule:: graphfaker.fetchers.flights
   :members: FlightGraphFetcher

.. automodule:: graphfaker.fetchers.wiki
   :members: WikiFetcher

.. automodule:: graphfaker.fetchers.senzing
   :members: SenzingFetcher, load, read_tables, write_dataset, read_records, read_shard, sources, shard_names, report, format_report
