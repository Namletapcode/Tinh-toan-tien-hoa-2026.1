"""Unit and integration tests for FJSP DQCE, DQN agent, neighborhood local search and CLI."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from moead_framework.algorithm.fjsp_dqce import FjspDqceMoead, create_fjsp_dqce
from moead_framework.core.genetic_operator.fjsp import FJSPOperatorConfig
from moead_framework.core.local_search.fjsp_neighborhoods import FJSPNeighborhoodOperators
from moead_framework.core.reinforcement_learning.dqn_agent import DQNAgent, DQNConfig
from moead_framework.core.termination_criteria.abstract_termination_criteria import TerminationCriteria
from moead_framework.problem.fjsp import (
    Chromosome, FJSPInstance, FJSPProblem, MachineOption, decode, load_instance,
    parse_instance, random_chromosome,
)
from moead_framework.tool.result import set_seed


ROOT = Path(__file__).resolve().parents[3]
DATA_MAIN = ROOT / "instance" / "main"
PROBLEM_MODULE = "moead_framework.problem.fjsp.problem"

FATTAHI_TEXT = """\
2 2
2 2 1 25 2 37 2 1 32 2 24 0 50 2
2 2 1 45 2 65 2 1 21 2 65 0 60 1
"""


def _pareto(points):
    unique = set(points)
    return {p for p in unique if not any(
        all(a <= b for a, b in zip(q, p)) and any(a < b for a, b in zip(q, p))
        for q in unique
    )}


class StopAtEval(TerminationCriteria):
    def test(self):
        return self.algorithm.current_eval < self.algorithm.number_of_weight + 2


@pytest.fixture
def instance():
    return parse_instance(FATTAHI_TEXT, name="fattahi1")


@pytest.mark.parametrize("kwargs", [
    {"learning_rate": 0},
    {"learning_rate": -0.01},
    {"learning_rate": float("nan")},
    {"gamma": -0.1},
    {"gamma": 1.1},
    {"epsilon": -0.1},
    {"epsilon": 1.1},
    {"batch_size": 0},
    {"batch_size": True},
    {"experience_pool_size": 0},
    {"epochs": 0},
    {"target_update_freq": 0},
])
def test_dqn_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        DQNConfig(**kwargs)


def test_dqn_agent_learns_and_updates_target_when_pool_is_ready():
    torch.manual_seed(5)
    set_seed(5)
    config = DQNConfig(
        learning_rate=0.01,
        gamma=0.9,
        epsilon=0.9,
        batch_size=3,
        experience_pool_size=4,
        epochs=2,
        target_update_freq=2,
    )
    agent = DQNAgent(state_dim=8, action_dim=7, config=config)
    initial_tar = [param.detach().clone() for param in agent.q_tar.parameters()]

    for step in range(4):
        state = np.full(8, float(step), dtype=np.float32)
        next_state = np.full(8, float(step + 1), dtype=np.float32)
        action = agent.select_action(state)
        assert 0 <= action < 7
        agent.store_and_learn(state, action, reward=5.0, next_state=next_state)

    assert len(agent.memory) == 4
    assert agent.learn_step_counter == 2
    assert any(
        not torch.equal(before, after)
        for before, after in zip(initial_tar, agent.q_tar.parameters())
    )


def test_dqn_compute_reward_cases():
    assert DQNAgent.compute_reward([10, 20], [9, 20]) == 5
    assert DQNAgent.compute_reward([10, 20], [12, 18]) == 10
    assert DQNAgent.compute_reward([10, 20], [10, 20]) == 0
    assert DQNAgent.compute_reward([10, 20], [12, 22]) == 0


def test_neighborhood_operators_preserve_feasibility_and_do_not_mutate_parent():
    rng = random.Random(13)
    jobs = tuple(
        tuple(
            tuple(MachineOption(m, rng.randrange(1, 10)) for m in rng.sample(range(4), rng.randrange(1, 5)))
            for _ in range(rng.randrange(1, 5))
        )
        for _ in range(4)
    )
    inst = FJSPInstance(
        machine_count=4,
        jobs=jobs,
        release_dates=(0, 0, 0, 0),
        due_dates=(50, 50, 50, 50),
        weights=(1, 1, 1, 1),
    )
    problem = FJSPProblem(inst)
    ops = FJSPNeighborhoodOperators(problem)
    assert ops.total_ops == inst.operation_count
    assert ops.num_operators == 7

    set_seed(13)
    sol = problem.generate_random_solution()
    original_vec = sol.decision_vector.copy()

    for action_id in range(ops.num_operators):
        for _ in range(5):
            cand = ops.apply(action_id, sol)
            np.testing.assert_array_equal(sol.decision_vector, original_vec)
            problem.validate_solution(sol)
            Chromosome.from_vector(inst, cand).validate(inst)

    # MS operators (actions 5 and 6) must change flexible choices to another valid local index, never no-op.
    for _ in range(10):
        assert not np.array_equal(ops.apply(5, sol), original_vec)
        assert not np.array_equal(ops.apply(6, sol), original_vec)


def test_find_critical_indices_traces_disjunctive_critical_path(instance):
    problem = FJSPProblem(instance)
    ops = FJSPNeighborhoodOperators(problem)
    # Schedule from hand vector [0, 1, 0, 1, 1, 1, 0, 0]: job 0 ends at 61 on M1, job 1 ends at 66 on M0.
    sol = problem.evaluate([0, 1, 0, 1, 1, 1, 0, 0])
    assert sol.F[0] == 66
    os_part, _ = ops._split_vector(sol.decision_vector)
    assert ops._find_critical_indices(sol, os_part) == [1, 3]

    # Cross-job machine dependency:
    # Job 0: Op0 on M0(30), Op1 on M1(10) -> [0,30] on M0, [30,40] on M1 (Op1 has slack 25)
    # Job 1: Op0 on M0(20), Op1 on M1(15) -> [30,50] on M0 (waits for Job 0 Op0!), [50,65] on M1 (makespan=65)
    cross_inst = parse_instance("2 2\n2 1 1 30 1 2 10 0 100 1\n2 1 1 20 1 2 15 0 100 1\n")
    cross_prob = FJSPProblem(cross_inst)
    cross_ops = FJSPNeighborhoodOperators(cross_prob)
    cross_sol = cross_prob.evaluate([0, 1, 0, 1, 0, 0, 0, 0])
    assert cross_sol.F[0] == 65
    cross_os, _ = cross_ops._split_vector(cross_sol.decision_vector)
    # True critical path is Job0_Op0 (idx 0) -> Job1_Op0 (idx 1) -> Job1_Op1 (idx 3); Job0_Op1 (idx 2) is NOT critical.
    assert cross_ops._find_critical_indices(cross_sol, cross_os) == [0, 1, 3]
    assert cross_ops._sample_critical_blocks(cross_sol, cross_os) == [[0, 1]]


def test_n6_blocks_and_critical_ms_operators_follow_paper_rules():
    # Build 3 jobs creating a critical block on M0 and flexible options only on critical/non-critical ops:
    # Job 0: Op0 flexible (M0:10 or M1:4), Op1 fixed M1:2 -> non-critical if M1, critical on M0
    # Job 1: Op0 flexible (M0:12 or M1:5)
    # Job 2: Op0 fixed M1:1 (has huge slack, non-critical, flexible M1:1 or M0:9)
    text = (
        "3 2\n"
        "1 2 1 10 2 4 0 50 1\n"
        "1 2 1 12 2 5 0 50 1\n"
        "1 2 2 1 1 9 0 50 1\n"
    )
    inst = parse_instance(text)
    prob = FJSPProblem(inst)
    ops = FJSPNeighborhoodOperators(prob)
    # Assign Job 0 -> M0 (10), Job 1 -> M0 (12), Job 2 -> M1 (1).
    # Critical path on M0: Job 0 [0,10] -> Job 1 [10,22] (makespan 22). Job 2 on M1 [0,1] is non-critical!
    sol = prob.evaluate([0, 1, 2, 0, 0, 0])
    assert sol.F[0] == 22

    set_seed(5)
    # N1 (N6, action 0), N3 (Critical Swap, action 2), N5 (Critical Insert, action 4) must reorder Job 0 & Job 1 on M0.
    for act in (0, 2, 4):
        cand_os = ops.apply(act, sol)[:3].tolist()
        assert cand_os.index(1) < cand_os.index(0)

    # N8 (action 5) and N9 (action 6) must ONLY mutate critical MS genes (Job 0 or Job 1, NOT non-critical Job 2 at MS idx 2).
    for _ in range(20):
        cand_n8 = ops.apply(5, sol)
        cand_n9 = ops.apply(6, sol)
        assert cand_n8[5] == 0 and (cand_n8[3] == 1 or cand_n8[4] == 1)
        assert cand_n9[5] == 0 and (cand_n9[3] == 1 or cand_n9[4] == 1)


@pytest.mark.parametrize("budget", [6, 7, 13, 40])
def test_dqce_respects_budget_evaluates_once_and_archives_pareto(instance, budget):
    set_seed(7)
    torch.manual_seed(7)
    problem = FJSPProblem(instance)
    seen = []
    evaluate = problem.evaluate

    def record(x):
        sol = evaluate(x)
        problem.validate_solution(sol)
        seen.append((tuple(sol.decision_vector), tuple(sol.F)))
        return sol

    dqn_cfg = DQNConfig(experience_pool_size=4, batch_size=2, target_update_freq=2)
    with patch.object(problem, "evaluate", side_effect=record) as calls, \
            patch(PROBLEM_MODULE + ".decode", wraps=decode) as decoding:
        algorithm = create_fjsp_dqce(
            problem,
            max_evaluation=budget,
            partitions=2,
            number_of_weight_neighborhood=3,
            dqn_config=dqn_cfg,
        )
        archive = algorithm.run()
        assert calls.call_count == decoding.call_count == problem.evaluation_count == budget

    assert type(algorithm) is FjspDqceMoead
    assert algorithm.current_eval == budget
    assert {tuple(s.F) for s in archive} == _pareto(point for _, point in seen)
    assert len(archive) == len({tuple(s.F) for s in archive})
    for solution in archive + algorithm.population + algorithm.parasite_population:
        problem.validate_solution(solution)

    # Re-entering run() must not spend additional evaluations.
    algorithm.run()
    assert problem.evaluation_count == budget


def test_dqce_triggers_dqn_learning_and_is_reproducible(instance):
    outcomes = []
    histories = []
    dqn_cfg = DQNConfig(experience_pool_size=5, batch_size=3, epochs=1, target_update_freq=2)
    for _ in range(2):
        set_seed(11)
        torch.manual_seed(11)
        problem = FJSPProblem(instance)
        algorithm = create_fjsp_dqce(
            problem,
            max_evaluation=60,
            partitions=2,
            number_of_weight_neighborhood=3,
            operator_config=FJSPOperatorConfig(0.8, 0.05),
            dqn_config=dqn_cfg,
        )
        archive = algorithm.run()
        assert algorithm._agent is not None and algorithm._agent.learn_step_counter > 0
        assert len(algorithm.operator_history) > 0
        outcomes.append(sorted((tuple(s.F), tuple(s.decision_vector)) for s in archive))
        histories.append(algorithm.operator_history)
    assert outcomes[0] == outcomes[1]
    assert histories[0] == histories[1]


def test_dqce_checkpoint_and_custom_termination(instance):
    set_seed(3)
    torch.manual_seed(3)
    problem = FJSPProblem(instance)
    observed = []
    algorithm = create_fjsp_dqce(problem, max_evaluation=20, partitions=2, number_of_weight_neighborhood=3)
    algorithm.termination_criteria = StopAtEval(algorithm)
    algorithm.run(checkpoint=lambda alg: observed.append(alg.current_eval))
    assert algorithm.current_eval == problem.evaluation_count == 5
    assert observed == [3, 4]


@pytest.mark.parametrize("kwargs", [
    {"max_evaluation": 2},
    {"number_of_weight_neighborhood": 7},
    {"dqn_config": "invalid"},
])
def test_dqce_bad_config_fails_before_any_evaluation(instance, kwargs):
    problem = FJSPProblem(instance)
    options = dict(max_evaluation=20, partitions=2, number_of_weight_neighborhood=3)
    options.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        create_fjsp_dqce(problem, **options)
    assert problem.evaluation_count == 0


def test_dqce_cli_exports_replayable_solutions_and_validates_args(tmp_path):
    output = tmp_path / "dqce_run.json"
    command = [
        sys.executable, str(ROOT / "scripts/run_fjsp.py"), "--dqce",
        "--instance", str(DATA_MAIN / "Brandimate1993/Loose/Mk01/Mk01.fjs"),
        "--partitions", "2", "--neighbors", "3", "--evaluations", "30",
        "--buffer-size", "4", "--batch-size", "2", "--target-update", "2",
        "--output", str(output),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    summary = json.loads(completed.stdout)
    saved = output.read_bytes()
    data = json.loads(saved)
    assert summary["algorithm"] == "FjspDqceMoead"
    assert summary["actual_evaluations"] == data["run"]["actual_evaluations"] == 30
    assert summary["all_schedules_valid"] is True
    assert len(data["solutions"]) == summary["archive_size"] > 0

    mk01 = load_instance(DATA_MAIN / "Brandimate1993/Loose/Mk01/Mk01.fjs")
    for entry in data["solutions"]:
        chromosome = Chromosome.from_vector(mk01, entry["decision_vector"])
        schedule = decode(mk01, chromosome)
        assert list(schedule.objectives) == entry["objectives"]
        assert [asdict(op) for op in schedule.operations] == entry["schedule"]

    repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert repeated.returncode == 2
    assert output.read_bytes() == saved

    bad_cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_fjsp.py"), "--dqce", "--buffer-size", "0"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    assert bad_cli.returncode == 2


def test_evaluate_dqce_computes_hv_and_matches_greywolf_defaults(tmp_path):
    cfg_path = tmp_path / "dqce_eval.json"
    cfg_path.write_text(json.dumps({
        "schema_version": 1,
        "study": "test_dqce_eval",
        "algorithm": {
            "partitions": 4,
            "neighbors": 3,
            "evaluations": 20,
            "crossover": 0.8,
            "mutation": 0.05,
            "dqce": True,
            "dqn": {"experience_pool_size": 4, "batch_size": 2, "target_update_freq": 2},
        },
        "seeds": [0, 1],
        "repeat_seed": 0,
        "checkpoints": [5, 20],
        "hv_reference": [1.1, 1.1],
        "instances": [
            {"id": "mk01_moderate", "family": "Brandimate1993",
             "path": "instance/main/Brandimate1993/Moderate/Mk01/Mk01.fjs"},
            {"id": "mk02_moderate", "family": "Brandimate1993",
             "path": "instance/main/Brandimate1993/Moderate/Mk02/Mk02.fjs"},
        ],
    }), encoding="utf-8")

    out_dir = tmp_path / "eval_out"
    command = [
        sys.executable, str(ROOT / "scripts/evaluate_fjsp.py"),
        "--config", str(cfg_path),
        "--output-dir", str(out_dir),
    ]
    subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "validation.json").is_file()
    assert (out_dir / "completion.json").is_file()
    assert (out_dir / "runs/mk01_moderate_seed0.json").is_file()
    assert (out_dir / "runs/mk02_moderate_seed1.json").is_file()
    assert (out_dir / "replays/mk01_moderate_seed0.json").is_file()
    assert (out_dir / "convergence/mk01_moderate.png").is_file()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["algorithm"]["crossover"] == 0.8
    assert summary["algorithm"]["mutation"] == 0.05
    assert summary["primary_runs"] == summary["valid_runs"] == 4
    assert len(summary["summaries"]) == 2
    for item in summary["summaries"]:
        assert 0.0 <= item["final_hv_mean"] <= 1.0
        assert item["final_hv_std"] >= 0.0

    # Without --resume, re-running on the same output-dir is refused.
    no_resume = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert no_resume.returncode != 0

    # With --resume, existing runs are reused and identical summary is produced.
    subprocess.run(command + ["--resume"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    resumed_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert resumed_summary["summaries"] == summary["summaries"]


def test_dqce_cli_rejects_dqn_flags_without_dqce():
    bad_dqn = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_fjsp.py"), "--buffer-size", "4"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    assert bad_dqn.returncode == 2



# --- DQCE combined with micro-population and Q-learning initialization ---

from moead_framework.algorithm.fjsp_dqce import FjspDqceMicroGWO, FjspDqceQInit
from moead_framework.algorithm.fjsp_variants import population_solutions
from moead_framework.solution import OneDimensionSolution

COMBO_CLASSES = {
    ("baseline", "baseline"): FjspDqceMoead,
    ("baseline", "qlearning"): FjspDqceQInit,
    ("baseline", "hybrid_q_random"): FjspDqceQInit,
    ("micro_gwo", "baseline"): FjspDqceMicroGWO,
    ("micro_gwo", "qlearning"): FjspDqceMicroGWO,
    ("micro_gwo", "hybrid_q_random"): FjspDqceMicroGWO,
    ("micro_random", "baseline"): FjspDqceMicroGWO,
    ("micro_random", "qlearning"): FjspDqceMicroGWO,
    ("micro_random", "hybrid_q_random"): FjspDqceMicroGWO,
}


@pytest.mark.parametrize("variant,initializer", list(COMBO_CLASSES))
def test_dqce_combinations_respect_budget_and_archive(instance, variant, initializer):
    set_seed(9)
    torch.manual_seed(9)
    problem = FJSPProblem(instance)
    seen = []
    evaluate = problem.evaluate

    def record(x):
        sol = evaluate(x)
        seen.append(tuple(sol.F))
        return sol

    budget = 40
    with patch.object(problem, "evaluate", side_effect=record) as calls:
        algorithm = create_fjsp_dqce(
            problem, max_evaluation=budget, partitions=2, number_of_weight_neighborhood=3,
            dqn_config=DQNConfig(experience_pool_size=4, batch_size=2, target_update_freq=2),
            variant=variant, initializer=initializer,
        )
        archive = algorithm.run()
        assert calls.call_count == problem.evaluation_count == budget
    assert type(algorithm) is COMBO_CLASSES[(variant, initializer)]
    assert algorithm.current_eval == budget
    assert {tuple(s.F) for s in archive} == _pareto(seen)
    for solution in archive + population_solutions(algorithm) + algorithm.population + algorithm.parasite_population:
        problem.validate_solution(solution)
    if initializer != "baseline":
        assert algorithm.initializer.last_stats["population_size"] == (3 if variant == "baseline" else 12)
    if variant != "baseline":
        assert [len(group) for group in algorithm.micro_populations] == [4, 4, 4]
        # Parasites start from every micro resident, not only the representatives.
        assert len(population_solutions(algorithm)) == 12


def test_dqce_micro_feedback_replaces_only_worst_per_group_without_duplicates(instance):
    set_seed(2)
    problem = FJSPProblem(instance)
    algorithm = create_fjsp_dqce(
        problem, max_evaluation=40, partitions=2, number_of_weight_neighborhood=3,
        variant="micro_gwo", initializer="qlearning",
    )
    algorithm.z = [0, 0]
    for group, residents in enumerate(algorithm.micro_populations):
        for slot in range(4):
            residents[slot] = OneDimensionSolution(np.array([group * 4 + slot]), f=[10 + slot] * 2)
    algorithm.refresh_representatives()
    before = [[id(s) for s in group] for group in algorithm.micro_populations]
    child = OneDimensionSolution(np.array([-1]), f=[1, 1])

    algorithm._feedback_to_host(child)
    for index, group in enumerate(algorithm.micro_populations):
        assert len(group) == 4
        assert [id(s) for s in group[:3]] == before[index][:3]
        assert group[3].F == [1, 1] and group[3] is not child
        assert algorithm.population[index].F == [1, 1]
    # A duplicate gene is rejected: groups and representatives stay unchanged.
    snapshot = [[id(s) for s in group] for group in algorithm.micro_populations]
    algorithm._feedback_to_host(OneDimensionSolution(np.array([-1]), f=[0, 0]))
    assert [[id(s) for s in group] for group in algorithm.micro_populations] == snapshot


@pytest.mark.parametrize("kwargs", [
    {"variant": "unknown"},
    {"initializer": "unknown"},
    {"variant": "micro_gwo", "micro_population_size": 3},
    {"variant": "micro_gwo", "max_evaluation": 11},
])
def test_dqce_combination_bad_config_fails_before_any_evaluation(instance, kwargs):
    problem = FJSPProblem(instance)
    options = dict(max_evaluation=20, partitions=2, number_of_weight_neighborhood=3)
    options.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        create_fjsp_dqce(problem, **options)
    assert problem.evaluation_count == 0


def test_dqce_default_arguments_keep_plain_dqce(instance):
    outcomes = []
    for extra in ({}, {"variant": "baseline", "initializer": "baseline"}):
        set_seed(4)
        torch.manual_seed(4)
        algorithm = create_fjsp_dqce(
            FJSPProblem(instance), max_evaluation=40, partitions=2, number_of_weight_neighborhood=3,
            dqn_config=DQNConfig(experience_pool_size=4, batch_size=2, target_update_freq=2), **extra,
        )
        assert type(algorithm) is FjspDqceMoead
        outcomes.append((sorted((tuple(s.F), tuple(s.decision_vector)) for s in algorithm.run()),
                         algorithm.operator_history))
    assert outcomes[0] == outcomes[1]


def test_dqce_cli_accepts_micro_variant_with_qinit(tmp_path):
    output = tmp_path / "combo.json"
    command = [
        sys.executable, str(ROOT / "scripts/run_fjsp.py"), "--dqce",
        "--variant", "micro_gwo", "--initializer", "hybrid_q_random",
        "--partitions", "2", "--neighbors", "3", "--evaluations", "40",
        "--buffer-size", "4", "--batch-size", "2", "--target-update", "2",
        "--output", str(output),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    summary = json.loads(completed.stdout)
    assert summary["algorithm"] == "FjspDqceMicroGWO"
    assert summary["population_size"] == 12 and summary["actual_evaluations"] == 40
    assert summary["initializer"] == "hybrid_q_random" and summary["parasite_size"] > 0
    stats = summary["initializer_stats"]
    assert stats["n_random"] + stats["n_qlearning"] == 12
    data = json.loads(output.read_text(encoding="utf-8"))
    assert [len(group) for group in data["micro_populations"]] == [4, 4, 4]


def test_evaluate_dqce_combination_is_readable_by_compare_studies(tmp_path):
    from importlib.util import module_from_spec, spec_from_file_location

    instance_entry = [{"id": "mk01_moderate", "family": "Brandimate1993",
                       "path": "instance/main/Brandimate1993/Moderate/Mk01/Mk01.fjs"}]
    plain_cfg, combo_cfg = tmp_path / "plain.json", tmp_path / "combo.json"
    plain_cfg.write_text(json.dumps({
        "schema_version": 1, "study": "plain",
        "algorithm": {"partitions": 2, "neighbors": 3, "evaluations": 30, "crossover": 0.8, "mutation": 0.05,
                      "dqce": True, "dqn": {"experience_pool_size": 4, "batch_size": 2, "target_update_freq": 2}},
        "seeds": [0, 1], "repeat_seed": None, "checkpoints": [3, 30], "hv_reference": [1.1, 1.1],
        "instances": instance_entry,
    }), encoding="utf-8")
    combo_cfg.write_text(json.dumps({
        "schema_version": 1, "study": "combo",
        "algorithm": {"partitions": 2, "neighbors": 3, "evaluations": 30, "crossover": 0.8, "mutation": 0.05,
                      "variant": "micro_random", "micro_population_size": 4,
                      "initializer": "qlearning", "q_init": {"alpha": 0.2},
                      "dqce": True, "dqn": {"experience_pool_size": 4, "batch_size": 2, "target_update_freq": 2}},
        "seeds": [0, 1], "repeat_seed": None, "checkpoints": [12, 30], "hv_reference": [1.1, 1.1],
        "instances": instance_entry,
    }), encoding="utf-8")

    plain, combo = tmp_path / "plain", tmp_path / "combo"
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_fjsp.py"),
                    "--config", str(plain_cfg), "--output-dir", str(plain)],
                   cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_fjsp.py"),
                    "--config", str(combo_cfg), "--output-dir", str(combo)],
                   cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    run = json.loads((combo / "runs/mk01_moderate_seed0.json").read_text(encoding="utf-8"))
    assert run["algorithm"] == "FjspDqceMicroGWO" and run["actual_evaluations"] == 30
    assert run["population_size"] == 12 and run["variant"] == "micro_random"

    spec = spec_from_file_location("compare_studies_mod", ROOT / "scripts/compare_studies.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    cases, bounds, _ = module.load_study(combo)
    assert [case["seed"] for case in cases["mk01_moderate"]] == [0, 1] and "mk01_moderate" in bounds
    rows = module.compare_studies(plain, combo, tmp_path / "compare")
    assert rows[0]["runs_a"] == rows[0]["runs_b"] == 2
    assert (tmp_path / "compare/comparison.csv").is_file()
