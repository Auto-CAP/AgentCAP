"""Router evaluation on agent teams (docs/router_benchmark.md).

``export``: one table ``(benchmark, task, team) -> success, cost`` from team run directories.
``headroom``: what a router could gain over the best fixed team, per benchmark.
``evaluate``: how much of it a router gets, at what cost, and which teams it picks.
"""
