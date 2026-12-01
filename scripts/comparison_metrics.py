"""Shared Pareto-front and descriptive-statistics helpers for FJSP reports."""

from statistics import stdev

from moead_framework.tool.fjsp_experiments import independent_pareto_front


def pooled_pareto_front(cases):
    """Return the Pareto front of objective vectors across a collection of runs."""
    points = [point for case in cases for point in case["objective_vectors"]]
    return list(independent_pareto_front(points))


def reference_pareto_front(*case_groups):
    """Return one reference front pooled across multiple groups of runs."""
    points = [
        point
        for cases in case_groups
        for case in cases
        for point in case["objective_vectors"]
    ]
    return list(independent_pareto_front(points))


def sample_std(values):
    """Return sample standard deviation, or zero when fewer than two values exist."""
    return stdev(values) if len(values) > 1 else 0.0
