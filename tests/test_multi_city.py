from eval.multi_city import CITIES, KINDS, experiment, workload


def test_mixed_workload_covers_all_cities_and_services_with_repeated_queries():
    requests = workload(120, 15)
    assert len(CITIES) >= 10
    assert {query.city for query in requests} == set(CITIES)
    assert {query.kind for query in requests} == set(KINDS)
    assert len({query.identity for query in requests}) < len(requests)
    assert len({query.identity for query in requests if query.kind == "weather"}) == len(CITIES)
    assert workload(120, 15) == requests


def test_experiment_keeps_city_responses_separate_and_reconciles_counts():
    rows = experiment(workload(72, 15), "warm_peak")
    assert sum(row["requests"] for row in rows["by_city"].values()) == rows["requests"]
    assert sum(row["requests"] for row in rows["by_service"].values()) == rows["requests"]
    assert sum(rows["statuses"].values()) == rows["requests"]
    assert rows["statuses"].get("city_mismatch", 0) == 0
    assert rows["cache_hits"] > 0
    assert rows["peak_upstream"] <= 4
