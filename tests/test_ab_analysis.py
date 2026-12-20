"""Issue 7: design, data checks, statistics, decision rule and Registry application."""

import csv
import json
import math
import threading
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from registry_support import FakeClient as RegistryClient
from scipy.stats import norm
from test_registry_lifecycle import BASE, NAME, RUNS, approved, client, measured  # noqa: F401
from test_registry_lifecycle import gate as gate_version
from werkzeug.serving import make_server

from src.analysis import __main__ as cli
from src.analysis import apply as ab_apply
from src.analysis import design as ab_design
from src.analysis import stats
from src.analysis.compute import analyse, canonical
from src.analysis.data import DataQualityError, Experiment, load_experiment
from src.analysis.decision import decide
from src.registry import lifecycle
from src.registry.lifecycle import InvalidTransition, initialize_baseline
from src.router import routing, simulate_traffic
from src.router.app import Settings, create_app
from src.router.journal import COLUMNS
from tests.test_router import FakeClient as RouterClient
from tests.test_router import Loader
from tests.test_router_simulation import DAY, batch

SALT = "exp-salt"
FIXED_BEFORE_TRAFFIC = "2026-01-01T00:00:00+00:00"
DIGEST = "d" * 64


# sample size and power -------------------------------------------------------------------
def test_sample_size_matches_closed_form_and_takes_the_stricter_rule():
    size = ab_design.sample_size(0.9036, 0.8889, mde=0.05)
    var = 0.9036 ** 2 + 0.8889 ** 2
    for key, alpha in (("n_test_exact", 0.05), ("n_ci_exact", 0.025)):
        closed = (norm.ppf(1 - alpha) + norm.ppf(0.8)) ** 2 * var / 0.05 ** 2
        assert size[key] == pytest.approx(closed, rel=1e-9)
    assert size["n_test"] == math.ceil(size["n_test_exact"])
    assert size["required_per_group"] == size["n_ci"] > size["n_test"]
    assert ab_design.sample_size(0.9036, 0.8889, mde=0.055)["required_per_group"] < size["n_ci"]


@pytest.mark.parametrize("bad", [dict(mde=0), dict(alpha=1), dict(power=0), dict(mde=math.nan)])
def test_sample_size_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        ab_design.sample_size(0.9, 0.9, **bad)


def test_detectable_effect_and_power_invert_the_sample_size():
    size = ab_design.sample_size(0.9, 0.8, mde=0.05)
    n = size["n_ci_exact"]
    found = ab_design.detectable_effect(0.9, 0.8, round(n), round(n))
    assert found["mde_ci"] == pytest.approx(0.05, rel=1e-3)
    assert found["mde_test"] < found["mde_ci"]
    design = dict(prior=dict(sigma_a=0.9, sigma_b=0.8), sample_size=size)
    power = ab_design.planned_power(design, size["n_ci"], size["n_ci"])
    assert power["ci"] == pytest.approx(0.8, abs=2e-3) and power["test"] > 0.8


def test_sensitivity_grid_reports_sufficiency_at_the_fixed_split():
    result = ab_design.sensitivity(0.9036, 0.8889, dict(A=4534, B=4466), grid=(0.05, 0.055))
    assert [r["sufficient"] for r in result["grid"]] == [False, True]
    assert 0.05 < result["detectable"]["mde_ci"] < 0.055


def test_expected_split_uses_only_the_salt():
    ids = [f"u{i:05d}" for i in range(1000)]
    split = ab_design.expected_split(SALT, ids, 0.5)
    assert split == dict(A=sum(routing.variant(SALT, u, .5) == "A" for u in ids),
                         B=sum(routing.variant(SALT, u, .5) == "B" for u in ids))


def test_prior_bootstrap_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    scores = pd.DataFrame(dict(default=y, probability_A=rng.random(500),
                               prediction_A=rng.integers(0, 2, 500),
                               probability_B=rng.random(500),
                               prediction_B=rng.integers(0, 2, 500)))
    first, second = (ab_design.prior(scores, iterations=300, random_state=5) for _ in range(2))
    assert first == second
    assert first["sigma_a"] == pytest.approx(first["sd_f1_a"] * math.sqrt(500))


# metrics and statistics ------------------------------------------------------------------
def test_metrics_by_hand():
    y = np.array([1, 1, 0, 0, 1, 0])
    pred = np.array([1, 0, 1, 0, 1, 0])
    prob = np.array([.9, .4, .6, .1, .8, .2])
    m = stats.metrics(y, prob, pred)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert m["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["error_rate"] == pytest.approx(2 / 6) and m["n"] == 6
    assert m["roc_auc"] == pytest.approx(8 / 9)


def test_relative_difference_is_marked_undefined():
    a = dict(f1=0.0, roc_auc=.5, precision=math.nan, recall=0.0, error_rate=.2)
    b = dict(f1=.3, roc_auc=.6, precision=.4, recall=.1, error_rate=.1)
    diff = stats.differences(a, b)
    assert diff["f1"]["relative"] is None and "undefined" in diff["f1"]["relative_note"]
    assert math.isnan(diff["precision"]["absolute"])
    assert diff["roc_auc"]["relative"] == pytest.approx(.2)


def groups(n=800, b_quality=0.0, seed=0):
    """Labels with ~25 % defaults; A predicts with noise, B better by b_quality."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, extra in (("A", 0.0), ("B", b_quality)):
        y = (rng.random(n) < .25).astype(int)
        p = np.clip(0.25 + (0.25 + extra) * (y - .25) + rng.normal(0, .2, n), 0, 1)
        out[name] = dict(y=y, probability=p, prediction=(p >= .3).astype(int))
    return out


def test_bootstrap_is_reproducible_and_seed_dependent():
    g = groups()
    first = stats.bootstrap_difference(g["A"], g["B"], iterations=2000, random_state=42)
    second = stats.bootstrap_difference(g["A"], g["B"], iterations=2000, random_state=42)
    other = stats.bootstrap_difference(g["A"], g["B"], iterations=2000, random_state=43)
    assert np.array_equal(first["distribution"]["delta"], second["distribution"]["delta"])
    assert first["ci_low"] == second["ci_low"] and first["p_value"] == second["p_value"]
    assert not np.array_equal(first["distribution"]["delta"], other["distribution"]["delta"])


def test_bootstrap_resamples_groups_independently():
    g = groups()
    result = stats.bootstrap_difference(g["A"], g["B"], iterations=2000, random_state=42)
    alone_a, _ = stats.bootstrap_f1(g["A"]["y"], g["A"]["prediction"], 2000, 42)
    alone_b, _ = stats.bootstrap_f1(g["B"]["y"], g["B"]["prediction"], 2000, 43)
    assert np.array_equal(result["distribution"]["f1_a"], alone_a)
    assert np.array_equal(result["distribution"]["f1_b"], alone_b)
    assert result["delta"] == pytest.approx(result["f1_b"] - result["f1_a"])


def test_one_sided_p_value_follows_the_direction_of_the_effect():
    better = stats.bootstrap_difference(*groups(b_quality=.5).values(), iterations=2000,
                                        random_state=1)
    worse = stats.bootstrap_difference(*reversed(list(groups(b_quality=.5).values())),
                                       iterations=2000, random_state=1)
    assert better["delta"] > 0 and better["ci_low"] > 0 and better["p_value"] < .01
    assert worse["delta"] < 0 and worse["p_value"] > .99
    assert 1 / 2001 <= better["p_value"] <= 1


def test_degenerate_resamples_invalidate_the_result():
    empty = dict(y=np.zeros(50, int), probability=np.zeros(50), prediction=np.zeros(50, int))
    with pytest.raises(stats.StatisticsError, match="degenerate"):
        stats.bootstrap_difference(empty, empty, iterations=100, random_state=0)


def test_srm_detects_a_broken_split():
    assert stats.srm(dict(A=4534, B=4466), .5)["p_value"] > .01
    assert stats.srm(dict(A=4800, B=4200), .5)["p_value"] < .01
    with pytest.raises(stats.StatisticsError):
        stats.srm(dict(A=10, B=0), 0)


def test_error_rate_chi_square_equals_z_squared():
    a = dict(errors=900, n=4500, error_rate=.2)
    b = dict(errors=800, n=4400, error_rate=800 / 4400)
    result = stats.error_rate_test(a, b)
    assert result["statistic"] == pytest.approx(result["z_statistic"] ** 2)
    assert result["p_value"] == pytest.approx(result["z_p_value"])
    assert result["direction"] == "B has a lower error rate" and result["dof"] == 1


# decision rule ---------------------------------------------------------------------------
GOOD = dict(delta_f1=.06, p_value=.001, ci_low=.02, auc_a=.75, auc_b=.76, srm_p=.4, n_a=4534,
            n_b=4466, required=4169)


def test_all_conditions_promote():
    result = decide(**GOOD)
    assert result.promote and result.conclusion == "переводить"
    assert all(c.passed for c in result.conditions) and len(result.conditions) == 6


@pytest.mark.parametrize("change,failed", [
    (dict(delta_f1=0.0), "delta_f1_positive"), (dict(p_value=.05), "p_value_below_alpha"),
    (dict(ci_low=0.0), "ci_lower_above_zero"), (dict(auc_b=.7399), "auc_not_worse"),
    (dict(srm_p=.01), "srm_passed"), (dict(n_b=4168), "sample_size_reached"),
    (dict(p_value=math.nan), "p_value_below_alpha"),
])
def test_each_failed_condition_rejects(change, failed):
    result = decide(**{**GOOD, **change})
    assert not result.promote and result.conclusion == "не переводить"
    assert [c.name for c in result.conditions if not c.passed] == [failed]
    assert failed in result.reason


def test_auc_tolerance_boundary_passes():
    assert decide(**{**GOOD, "auc_b": .74, "auc_a": .75}).promote


# journals of the real router -------------------------------------------------------------
@pytest.fixture
def stand(tmp_path):
    """Router of Issue 6 with test models, one configuration, journals in tmp."""
    root, logs = tmp_path / "root", tmp_path / "logs"
    report = batch(root, sizes=(60, 40, 300))
    client = RouterClient({1: "Production", 2: "Staging"})
    app = create_app(Settings("http://unused", salt=SALT, traffic_b=0.5, log_dir=logs),
                     client=client, loader=Loader(client))
    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.port}"
    yield SimpleNamespace(url=url, root=root, logs=logs, report=report, tmp=tmp_path)
    server.shutdown()


def design_for(report, rows=300, required=None, iterations=2000):
    """A complete design built by src.analysis.design.build from fixed prior values."""
    model = lambda v: dict(name=NAME, version=v, run_id=f"{v:032x}", threshold=0.3,  # noqa: E731
                           training=dict(sample="reference", split_seed=42))
    prior_meta = dict(sample="reference_holdout", report="r", data_version="v" * 32,
                      reference_sha256="s" * 64, split_seed=42, session_id=42, rows=3001,
                      defaults=664, sha256="h" * 64)
    prior_values = dict(iterations=5000, random_state=42, rows=3001, f1_a=.51, f1_b=.508,
                        roc_auc_a=.756, roc_auc_b=.746, sd_f1_a=.0165, sd_f1_b=.0162,
                        sigma_a=.9036, sigma_b=.8889, degenerate_a=0, degenerate_b=0)
    ab = pd.DataFrame(dict(user_id=[f"u{i:05d}" for i in range(100, 100 + rows)]))
    design = ab_design.build(
        experiment_id="ab-test-1", registry_state=dict(name=NAME),
        models=dict(A=model(1), B=model(2)), prior_meta=prior_meta, prior_values=prior_values,
        ab_frame=ab, data=dict(root="root", date=DAY, version=report["dataset"]["version"],
                               ab_sha256=report["dataset"]["sha256"]["ab"], ab_rows=rows,
                               split_seed=42),
        salt=SALT, iterations=iterations, revision="test")
    if required is not None:
        design["sample_size"]["required_per_group"] = required
    design["fixed_at"] = FIXED_BEFORE_TRAFFIC  # tests send their traffic after building it
    return json.loads(json.dumps(design))


def simulate(stand):
    return simulate_traffic.simulate(stand.url, stand.root, DAY, stand.logs)


def load(stand, design, **kw):
    return load_experiment(requests=stand.logs / "ab_requests.csv",
                           ground_truth=stand.logs / "ab_ground_truth.csv",
                           configs=stand.logs / "ab_configs.jsonl", design=design,
                           data_root=stand.root, **kw)


def rewrite(path, change):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
        header = list(rows[0])
    rows = change(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def failed(exc):
    return {c["name"] for c in exc.value.checks if not c["passed"]}


def test_complete_run_joins_without_losses(stand):
    summary = simulate(stand)
    exp = load(stand, design_for(stand.report))
    assert len(exp.frame) == 300 and exp.frame["user_id"].is_unique
    assert all(c["passed"] for c in exp.checks) and exp.excluded_requests == 0
    assert exp.sources["simulation_id"] == summary["simulation_id"]
    assert set(exp.frame["variant"]) == {"A", "B"}
    counts = exp.frame["variant"].value_counts().to_dict()
    assert counts == summary["variants"]


def test_foreign_requests_are_excluded_not_matched(stand):
    simulate(stand)
    # README example and sticky check: requests in the journal without a label of the run.
    for user in ("readme-user", "u00150"):
        simulate_traffic.call(stand.url, "/predict", simulate_traffic.payload(
            dict(pd.read_csv(stand.root / "data" / "processed" / stand.report["dataset"][
                "version"] / "ab.csv").iloc[0], user_id=user)))
    exp = load(stand, design_for(stand.report))
    assert exp.excluded_requests == 2 and len(exp.frame) == 300


@pytest.mark.parametrize("damage,check", [
    (lambda rows: rows + [rows[0]], "labels_unique_request_id"),
    (lambda rows: rows[:-1] + [dict(rows[-1], request_id="f" * 32)], "join_without_losses"),
    (lambda rows: [dict(rows[0], default=str(1 - int(rows[0]["default"])))] + rows[1:],
     "labels_match_split"),
])
def test_damaged_labels_stop_the_analysis(stand, damage, check):
    simulate(stand)
    rewrite(stand.logs / "ab_ground_truth.csv", damage)
    with pytest.raises(DataQualityError) as exc:
        load(stand, design_for(stand.report))
    assert check in failed(exc)


@pytest.mark.parametrize("damage,check", [
    (lambda rows: [dict(rows[0], prediction=str(1 - int(rows[0]["prediction"])))] + rows[1:],
     "classes_match_thresholds"),
    (lambda rows: [dict(rows[0], score="1.5")] + rows[1:], "probabilities_valid"),
    (lambda rows: [dict(rows[0], model_version="7")] + rows[1:], "variant_model_versions"),
    (lambda rows: [dict(rows[0], variant="B" if rows[0]["variant"] == "A" else "A")] + rows[1:],
     "routing_matches_salt"),
    (lambda rows: [dict(rows[0], request_id=rows[1]["request_id"])] + rows[1:],
     "journal_unique_request_id"),
    (lambda rows: [dict(rows[0], AGE="99")] + rows[1:], "features_present_and_match_split"),
])
def test_damaged_journal_stops_the_analysis(stand, damage, check):
    simulate(stand)
    rewrite(stand.logs / "ab_requests.csv", damage)
    with pytest.raises(DataQualityError) as exc:
        load(stand, design_for(stand.report))
    assert check in failed(exc)


def test_configuration_and_models_must_equal_the_design(stand):
    simulate(stand)
    design = design_for(stand.report)
    design["model_b"]["version"] = 3
    with pytest.raises(DataQualityError) as exc:
        load(stand, design)
    assert "configuration_matches_design" in failed(exc)
    design = design_for(stand.report)
    design["routing"]["salt"] = "other-salt"
    with pytest.raises(DataQualityError) as exc:
        load(stand, design)
    assert "configuration_matches_design" in failed(exc)


def test_two_configurations_are_never_mixed(stand):
    simulate(stand)
    rewrite(stand.logs / "ab_requests.csv",
            lambda rows: [dict(r, config_version="2") if i % 2 else r for i, r in enumerate(rows)])
    with pytest.raises(DataQualityError) as exc:
        load(stand, design_for(stand.report))
    assert "single_configuration" in failed(exc)


def test_unfinished_run_and_repeated_users_are_refused(stand):
    simulate_traffic.simulate(stand.url, stand.root, DAY, stand.logs, limit=100)
    with pytest.raises(DataQualityError) as exc:
        load(stand, design_for(stand.report))
    assert {"run_complete", "whole_ab_sample"} <= failed(exc)
    simulate(stand)  # a second run: the label file now holds two simulations
    with pytest.raises(DataQualityError) as exc:
        load(stand, design_for(stand.report))
    assert "single_simulation" in failed(exc)


def test_training_users_are_not_an_ab_sample(stand):
    simulate(stand)
    design = design_for(stand.report)
    design["model_b"]["training"] = dict(sample="ab", split_seed=42)
    with pytest.raises(DataQualityError) as exc:
        load(stand, design)
    assert "model_b_trained_outside_ab" in failed(exc)


# full analysis ---------------------------------------------------------------------------
def controlled(b_better: bool, n=600, seed=3):
    """Experiment with known labels: B perfect or equal to A."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        variant = "AB"[i % 2]
        y = int(rng.random() < .3)
        p = float(np.clip(.3 + .2 * (y - .3) + rng.normal(0, .25), 0, 1))
        if variant == "B" and b_better:
            p = .9 if y else .1
        rows.append(dict(request_id=f"{i:032x}", user_id=f"u{i:05d}", config_version="1",
                         variant=variant, model_version="12"[variant == "B"],
                         model_run_id="r", threshold=.3, score=p, prediction=int(p >= .3),
                         default=y, AGE=30.0 + i % 20, LIMIT_BAL=1e5, SEX=1 + i % 2))
    design = small_design()
    config = dict(config_version=1, effective_traffic_b=.5, mode="ab",
                  **{k: design["routing"][k] for k in ("salt", "traffic_b")},
                  **{side: dict(design[side]) for side in ("model_a", "model_b")})
    return Experiment(frame=pd.DataFrame(rows), config=config, summary={}, checks=[],
                      sources=dict(simulation_id="s"))


def small_design(required=250):
    """Design of the controlled experiment and of the Registry tests (A v1, B v2)."""
    return dict(experiment_id="ab-test-1", model_name=NAME,
                model_a=dict(name=NAME, version=1, run_id=BASE, threshold=.3),
                model_b=dict(name=NAME, version=2, run_id=RUNS[1], threshold=.3),
                routing=dict(salt=SALT, traffic_b=.5, mode="ab"), alpha=.05, power=.8,
                mde=.055, auc_tolerance=.01, srm_alpha=.01, prior=dict(sigma_a=.9, sigma_b=.9),
                sample_size=dict(required_per_group=required, mde=.055, alpha_test=.05,
                                 alpha_ci_one_sided=.025),
                bootstrap=dict(iterations=2000, random_state=42), data=dict(version="v" * 32))


def test_analysis_promotes_a_clearly_better_b():
    results, _ = analyse(controlled(True), small_design(), "d" * 64)
    assert results["decision"]["decision"] == "promote"
    assert results["bootstrap"]["ci_low"] > 0 and results["bootstrap"]["p_value"] < .05


def test_analysis_rejects_without_improvement_and_reports_insufficient_n():
    results, _ = analyse(controlled(False), small_design(required=301), "d" * 64)
    names = {c["name"]: c["passed"] for c in results["decision"]["conditions"]}
    assert results["decision"]["decision"] == "reject"
    assert names["sample_size_reached"] is False and "sample_size_reached" in \
        results["decision"]["reason"]


def test_results_are_identical_for_identical_inputs():
    first, d1 = analyse(controlled(False), small_design(), "d" * 64)
    second, d2 = analyse(controlled(False), small_design(), "d" * 64)
    assert canonical(first) == canonical(second)
    assert first["results_sha256"] == second["results_sha256"]
    assert np.array_equal(d1["delta"], d2["delta"])


def write_design(stand, **kw):
    design = design_for(stand.report, **kw)
    design["data"]["root"] = stand.root.as_posix()
    path = stand.tmp / "design.json"
    path.write_text(json.dumps(design), encoding="utf-8")
    return path


def test_cli_compute_mode_is_reproducible_and_writes_no_registry(stand, monkeypatch):
    simulate(stand)
    path = write_design(stand)
    outputs = []
    for name in ("one", "two"):
        out = stand.tmp / name
        assert cli.main(["--design", str(path), "--log-dir", str(stand.logs),
                         "--out", str(out)]) == 0
        outputs.append(out)
    for file in ("results.json", "bootstrap_distribution.csv", "ab_report.md"):
        assert (outputs[0] / file).read_bytes() == (outputs[1] / file).read_bytes()
    assert not (outputs[0] / "registry.json").exists()
    report = (outputs[0] / "ab_report.md").read_text(encoding="utf-8")
    assert all(f"## {i}." in report for i in range(1, 19))
    assert (outputs[0] / "figures" / "bootstrap_distributions.png").stat().st_size > 1000


def test_cli_refuses_invalid_data_without_partial_results(stand):
    simulate(stand)
    rewrite(stand.logs / "ab_ground_truth.csv", lambda rows: rows[:-1])
    out = stand.tmp / "bad"
    assert cli.main(["--design", str(write_design(stand)), "--log-dir", str(stand.logs),
                     "--out", str(out)]) == 2
    assert json.loads((out / "checks.json").read_text())["status"] == "invalid"
    assert not (out / "results.json").exists()


def test_design_file_validation(tmp_path, stand):
    path = write_design(stand)
    design, digest = ab_design.load_design(path)
    assert len(digest) == 64 and design["experiment_id"] == "ab-test-1"
    broken = json.loads(path.read_text())
    broken["bootstrap"]["iterations"] = 1000
    path.write_text(json.dumps(broken))
    with pytest.raises(ab_design.DesignError, match="2000"):
        ab_design.load_design(path)


# Registry application --------------------------------------------------------------------
class TrackingClient(RegistryClient):
    """Registry fake plus the tracking calls of src.analysis.apply."""

    def __init__(self, runs=()):
        super().__init__(runs)
        self.experiments, self.tracking = {}, {}

    def get_experiment_by_name(self, name):
        found = self.experiments.get(name)
        return SimpleNamespace(experiment_id=found) if found else None

    def create_experiment(self, name):
        self.experiments[name] = str(len(self.experiments) + 1)
        return self.experiments[name]

    def search_runs(self, experiment_ids, filter_string):
        key, value = filter_string.split(" = ")
        key, value = key.removeprefix("tags."), value.strip("'")
        return [r for r in self.tracking.values()
                if r.info.experiment_id in experiment_ids and r.data.tags.get(key) == value]

    def create_run(self, experiment_id, run_name=None, tags=None):
        run_id = f"{len(self.tracking) + 100:032x}"
        self.tracking[run_id] = SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, experiment_id=experiment_id, status="RUNNING"),
            data=SimpleNamespace(tags=dict(tags or {}), params={}, metrics={}),
            artifacts=[])
        return self.tracking[run_id]

    def log_param(self, run_id, key, value):
        self.tracking[run_id].data.params[key] = str(value)

    def log_metric(self, run_id, key, value):
        self.tracking[run_id].data.metrics[key] = value

    def set_tag(self, run_id, key, value):
        self.tracking[run_id].data.tags[key] = value

    def log_artifacts(self, run_id, path):
        self.tracking[run_id].artifacts.append(path)

    def set_terminated(self, run_id, status):
        self.tracking[run_id].info.status = status


@pytest.fixture
def registry(measured):  # noqa: F811
    from test_registry_lifecycle import run_params, METRICS
    from registry_support import run

    c = TrackingClient([run(r, run_params(), METRICS) for r in RUNS])
    initialize_baseline(BASE, client=c)
    gate_version(c, RUNS[1], dict(f1=.5, roc_auc=.75), measured)
    return c


def registry_design():
    return small_design()


def computed(b_better, design=None):
    """Result of the controlled experiment, computed with `design` (default: small_design)."""
    design = design or small_design()
    experiment = controlled(b_better)
    experiment.config.update({side: dict(design[side]) for side in ("model_a", "model_b")})
    results, _ = analyse(experiment, design, DIGEST)
    return results


def apply_(results, design=None, path=None, client=None, **kw):
    return ab_apply.apply(results, design or registry_design(), path, design_sha256=DIGEST,
                          client=client, name=NAME, **kw)


def transitions(c):
    return c.calls.count("transition_model_version_stage")


@pytest.mark.parametrize("b_better", [False, True])
def test_apply_refuses_another_registration_before_mlflow(registry, tmp_path, b_better):
    other = "ab-rereview-other"
    registry.models[other] = deepcopy(registry.models[NAME])
    for version in registry.models[other].versions.values():
        version.name = other
    before = deepcopy(registry.models)
    calls = list(registry.calls)

    with pytest.raises(ab_apply.InvalidResult, match="model_name"):
        ab_apply.apply(computed(b_better), registry_design(), tmp_path, design_sha256=DIGEST,
                       client=registry, name=other)

    assert registry.calls == calls and registry.models == before
    assert not registry.experiments and not registry.tracking


def test_apply_refuses_empty_name_before_client_creation(monkeypatch, tmp_path):
    monkeypatch.setattr("mlflow.MlflowClient", lambda: pytest.fail("unexpected MLflow client"))
    with pytest.raises(ab_apply.InvalidResult, match="model_name"):
        ab_apply.apply(computed(False), registry_design(), tmp_path, design_sha256=DIGEST, name="")


@pytest.mark.parametrize("b_better", [False, True])
def test_apply_uses_design_name_by_default_and_on_explicit_retry(registry, tmp_path, b_better):
    design = registry_design()
    results = computed(b_better, design)
    first = ab_apply.apply(results, design, tmp_path, design_sha256=DIGEST, client=registry)
    again = ab_apply.apply(results, design, tmp_path, design_sha256=DIGEST, client=registry,
                           name=design["model_name"])
    assert first["run_created"] and not again["run_created"]
    assert first["run_id"] == again["run_id"] and len(registry.tracking) == 1
    assert first["state"] == again["state"]
    assert first["state"]["aliases"] == {"champion": 2 if b_better else 1}
    run = registry.tracking[first["run_id"]]
    assert run.data.params["model_name"] == design["model_name"]
    assert run.data.tags["ab_application"] == "applied"


def test_negative_decision_archives_b_and_keeps_a(registry, tmp_path):
    results = computed(False)
    gate_before = {k: v for k, v in registry.get_model_version(NAME, "2").tags.items()
                   if k.startswith(("gate_", "candidate_", "delta_"))}
    evidence = apply_(results, path=tmp_path, client=registry)
    state = evidence["state"]
    assert evidence["phase"] == "before" and evidence["run_created"]
    assert state["stages"]["Production"] == [1] and state["stages"]["Archived"] == [2]
    assert state["stages"]["Staging"] == [] and state["aliases"] == {"champion": 1}
    for version in ("1", "2"):
        tags = registry.get_model_version(NAME, version).tags
        assert tags["ab_decision"] == "reject" and tags["ab_run_id"] == evidence["run_id"]
        assert tags["ab_results_sha256"] == results["results_sha256"]
    tags = registry.get_model_version(NAME, "2").tags
    assert {k: tags[k] for k in gate_before} == gate_before  # quality gate history untouched
    assert lifecycle.history(registry.get_model_version(NAME, "2"))[-1]["op"] == "ab_rejected"
    run = registry.tracking[evidence["run_id"]]
    assert run.info.status == "FINISHED" and run.data.tags["ab_decision"] == "reject"
    assert run.data.metrics["delta_f1_p_value"] == results["bootstrap"]["p_value"]


def test_repeated_apply_changes_no_stage_and_creates_no_run(registry, tmp_path):
    results = computed(False)
    first = apply_(results, path=tmp_path, client=registry)
    moved, runs = transitions(registry), len(registry.tracking)
    applied_at = registry.get_model_version(NAME, "2").tags["ab_applied_at"]
    again = apply_(results, path=tmp_path, client=registry)
    assert again["phase"] == "applied" and again["run_id"] == first["run_id"]
    assert not again["run_created"] and again["registry_result"]["changed"] is False
    assert transitions(registry) == moved and len(registry.tracking) == runs
    assert registry.get_model_version(NAME, "2").tags["ab_applied_at"] == applied_at


def test_positive_decision_promotes_through_issue4_mechanism(registry, tmp_path):
    results = computed(True)
    assert results["decision"]["decision"] == "promote"
    evidence = apply_(results, path=tmp_path, client=registry)
    state = evidence["state"]
    assert state["stages"]["Production"] == [2] and state["stages"]["Archived"] == [1]
    assert state["aliases"] == {"champion": 2}
    tags = registry.get_registered_model(NAME).tags
    assert json.loads(tags["promote.ab-test-1-promote"])["result"]["version"] == 2
    moved = transitions(registry)
    again = apply_(results, path=tmp_path, client=registry)
    assert again["phase"] == "applied" and transitions(registry) == moved


def test_stale_decision_is_never_applied(registry, tmp_path, measured):  # noqa: F811
    gate_version(registry, RUNS[2], dict(f1=.5, roc_auc=.75), measured)  # new Staging v3
    moved = transitions(registry)
    with pytest.raises(ab_apply.StaleDecision):
        apply_(computed(False), path=tmp_path, client=registry)
    assert transitions(registry) == moved and not registry.tracking


def test_other_decision_after_application_is_stale(registry, tmp_path):
    apply_(computed(False), path=tmp_path, client=registry)
    with pytest.raises(ab_apply.StaleDecision):
        apply_(computed(True), path=tmp_path, client=registry)


def test_design_versions_must_match_registry_runs(registry, tmp_path):
    design = registry_design()
    design["model_b"]["run_id"] = RUNS[3]  # a coherent result and design, another Registry run
    with pytest.raises(ab_apply.StaleDecision, match="other runs"):
        apply_(computed(False, design), design, path=tmp_path, client=registry)


def test_archive_challenger_rules(registry):
    with pytest.raises(InvalidTransition):
        lifecycle.archive_challenger(1, reason="x", name=NAME, client=registry)
    first = lifecycle.archive_challenger(2, reason="ab reject", name=NAME, client=registry)
    assert first["changed"] is True
    assert lifecycle.archive_challenger(2, reason="ab reject", name=NAME,
                                        client=registry)["changed"] is False
    with pytest.raises(InvalidTransition):
        lifecycle.archive_challenger(2, reason="another decision", name=NAME, client=registry)
    with pytest.raises(ValueError):
        lifecycle.archive_challenger(2, reason=" ", name=NAME, client=registry)


def test_journal_columns_are_the_router_contract():
    assert {"request_id", "config_version", "variant", "model_version", "score",
            "prediction", "threshold", "user_id", "bucket"} <= set(COLUMNS)


def test_design_cli_writes_the_same_design_to_file_and_stdout(stand, monkeypatch, capsys):
    import mlflow

    models = {k: dict(name=NAME, version=v, run_id=f"{v:032x}", threshold=.3,
                      training=dict(sample="reference", split_seed=42), uri="u", params={})
              for k, v in (("A", 1), ("B", 2))}
    monkeypatch.setattr(mlflow, "MlflowClient", lambda: None)
    monkeypatch.setattr(ab_design, "_registry_models", lambda c, n: (dict(name=NAME), models))
    scores = pd.DataFrame(dict(default=[0, 1] * 50, probability_A=[.2, .8] * 50,
                               prediction_A=[0, 1] * 50, probability_B=[.3, .6] * 50,
                               prediction_B=[0, 1] * 50))
    monkeypatch.setattr(ab_design, "prior_scores",
                        lambda report, m: (scores, dict(sample="reference_holdout", rows=100)))
    monkeypatch.setattr(ab_design, "prior", lambda s: dict(sigma_a=.9, sigma_b=.9, rows=100))
    args = ["--root", str(stand.root), "--date", DAY, "--experiment-id", "ab-test-1"]
    printed = ab_design.main(args)
    assert json.loads(capsys.readouterr().out)["routing"]["salt"] == "ab-test-1"
    out = stand.tmp / "design.json"
    written = ab_design.main(args + ["--out", str(out), "--mde", "0.055"])
    loaded, _ = ab_design.load_design(out)
    assert loaded["mde"] == .055 and loaded["design_history"]["initial_mde"] == .05
    assert loaded["data"]["ab_rows"] == 300 and printed["data"] == written["data"]


# review findings I7-01 .. I7-05 ----------------------------------------------------------
def test_bootstrap_roc_auc_uses_the_f1_resamples_and_equals_sklearn():
    """I7-01: ROC-AUC of every resample from the probabilities of the same users as F1."""
    from sklearn.metrics import roc_auc_score

    g = groups(n=300)["A"]
    g["probability"] = np.round(g["probability"], 2)  # ties count as one half
    with_auc = stats.bootstrap_group(g["y"], g["prediction"], 40, 7, g["probability"])
    f1_only = stats.bootstrap_group(g["y"], g["prediction"], 40, 7)
    assert np.array_equal(with_auc["f1"], f1_only["f1"])  # F1 draws are unchanged
    rng = np.random.default_rng(7)
    index = rng.integers(0, 300, size=(40, 300))  # the generator stream of the bootstrap
    expected = [roc_auc_score(g["y"][row], g["probability"][row]) for row in index]
    assert np.allclose(with_auc["roc_auc"], expected, rtol=0, atol=1e-12)


def test_bootstrap_roc_auc_difference_ci_and_two_sided_p():
    g = groups(b_quality=.15)
    boot = stats.bootstrap_difference(g["A"], g["B"], iterations=2000, random_state=42)
    auc = boot["roc_auc"]
    assert auc["delta"] == pytest.approx(stats.metrics(**g["B"])["roc_auc"]
                                         - stats.metrics(**g["A"])["roc_auc"])
    assert auc["ci_low"] < auc["delta"] < auc["ci_high"] and auc["valid"] == 2000
    assert 0 < auc["p_value_two_sided"] <= 1 and "two-sided" in auc["p_value_method"]
    swapped = stats.bootstrap_difference(g["B"], g["A"], iterations=2000, random_state=42)
    assert swapped["roc_auc"]["delta"] == pytest.approx(-auc["delta"])
    again = stats.bootstrap_difference(g["A"], g["B"], iterations=2000, random_state=42)
    assert again["roc_auc"] == auc
    assert len(boot["distribution"]["delta_roc_auc"]) == 2000


def test_bootstrap_roc_auc_resamples_with_one_class_are_degenerate():
    y = np.array([1] + [0] * 199)
    p = np.linspace(0, 1, 200)
    draws = stats.bootstrap_group(y, (p > .5).astype(int), 200, 1, p)["roc_auc"]
    missing = int(np.isnan(draws).sum())
    assert missing > 0 and np.isfinite(draws[~np.isnan(draws)]).all()
    other = dict(y=np.array([0, 1] * 100), probability=np.tile([.2, .8], 100),
                 prediction=np.array([0, 1] * 100))
    with pytest.raises(stats.StatisticsError, match="ROC-AUC"):
        stats.bootstrap_difference(dict(y=y, probability=p, prediction=(p > .5).astype(int)),
                                   other, iterations=200, random_state=0)


def test_roc_auc_bootstrap_is_reported_logged_and_tagged(registry, tmp_path):
    results = computed(False)
    evidence = apply_(results, path=tmp_path, client=registry)
    metrics = registry.tracking[evidence["run_id"]].data.metrics
    auc = results["bootstrap"]["roc_auc"]
    assert metrics["delta_roc_auc_ci_low"] == auc["ci_low"]
    assert metrics["delta_roc_auc_p_value_two_sided"] == auc["p_value_two_sided"]
    tags = registry.get_model_version(NAME, "2").tags
    assert tags["ab_delta_roc_auc_ci_high"] == repr(auc["ci_high"])


def assert_untouched(registry, moved):
    """No run, no stage change and no ab_* tag on any version."""
    assert transitions(registry) == moved and not registry.tracking
    for version in ("1", "2", "3"):
        try:
            tags = registry.get_model_version(NAME, version).tags
        except Exception:  # version absent in this Registry
            continue
        assert not [k for k in tags if k.startswith("ab_")]


def test_result_of_v2_is_never_applied_to_a_new_candidate_v3(registry, tmp_path, measured):  # noqa: F811
    """I7-03 (same_champion.py): result A v1 vs B v2, design of A v1 vs B v3."""
    results = computed(False)
    apply_(results, path=tmp_path, client=registry)  # v2 archived by its own experiment
    gate_version(registry, RUNS[2], dict(f1=.5, roc_auc=.75), measured)  # v3 in Staging
    registry.tracking.clear()
    moved = transitions(registry)
    design = registry_design()
    design["model_b"].update(version=3, run_id=RUNS[2])
    with pytest.raises(ab_apply.InvalidResult, match="model_b"):
        apply_(results, design, path=tmp_path, client=registry)
    assert transitions(registry) == moved and not registry.tracking
    assert lifecycle.registry_state(NAME, client=registry)["stages"]["Staging"] == [3]
    assert not [k for k in registry.get_model_version(NAME, "3").tags if k.startswith("ab_")]


@pytest.mark.parametrize("change, message", [
    (lambda r, d: d.update(experiment_id="ab-other"), "experiment"),
    (lambda r, d: r["config"].update(salt="another-salt"), "routing"),
    (lambda r, d: d["model_a"].update(threshold=.5), "model_a"),
    (lambda r, d: d["sample_size"].update(required_per_group=251), "sample size"),
    (lambda r, d: r["decision"].update(decision="promote"), "results_sha256"),
])
def test_result_and_design_must_belong_together(registry, tmp_path, change, message):
    results, design = computed(False), registry_design()
    change(results, design)
    moved = transitions(registry)
    with pytest.raises(ab_apply.InvalidResult, match=message):
        apply_(results, design, path=tmp_path, client=registry)
    assert_untouched(registry, moved)


def test_decision_must_follow_from_the_numbers(registry, tmp_path):
    """A result whose stored decision differs from the rule is refused even with a valid
    hash over the edited content."""
    results = computed(False)
    results["decision"]["decision"], results["decision"]["conclusion"] = "promote", "переводить"
    body = {k: v for k, v in results.items() if k != "results_sha256"}
    results["results_sha256"] = __import__("hashlib").sha256(canonical(body)).hexdigest()
    moved = transitions(registry)
    with pytest.raises(ab_apply.InvalidResult, match="rule gives"):
        apply_(results, path=tmp_path, client=registry)
    assert_untouched(registry, moved)
    with pytest.raises(ab_apply.InvalidResult, match="another design"):
        ab_apply.apply(computed(False), registry_design(), tmp_path, design_sha256="e" * 64,
                       client=registry, name=NAME)
    assert_untouched(registry, moved)


def production_moves_after_the_run(registry, new_version):
    """registry_window.py: Production changes after the analysis run is logged."""
    finish = registry.set_terminated

    def changed(run_id, status):
        finish(run_id, status)
        registry.transition_model_version_stage(NAME, str(new_version), "Production",
                                                archive_existing_versions=True)
        registry.set_registered_model_alias(NAME, "champion", str(new_version))

    registry.set_terminated = changed


@pytest.mark.parametrize("b_better", [False, True])
def test_registry_change_after_the_run_stops_the_stage_change(registry, tmp_path, b_better):
    """I7-04: B stays in Staging, the new Production stays, no ab_* tag; the run says why."""
    new = lifecycle.register_model(RUNS[2], client=registry)
    production_moves_after_the_run(registry, new)
    moved = transitions(registry) + 1  # the simulated external change itself
    with pytest.raises(ab_apply.StaleDecision, match="Not applied"):
        apply_(computed(b_better), path=tmp_path, client=registry)
    state = lifecycle.registry_state(NAME, client=registry)
    assert state["stages"]["Production"] == [new] and state["stages"]["Staging"] == [2]
    assert transitions(registry) == moved
    for version in ("1", "2"):
        assert "ab_decision" not in registry.get_model_version(NAME, version).tags
    (run,) = registry.tracking.values()
    assert run.info.status == "FINISHED" and run.data.tags["ab_application"] == "not_applied"


def test_archive_refuses_a_decision_about_another_production(registry):
    """I7-04: the expected Production is checked where the Issue 4 plan is built."""
    moved = transitions(registry)
    with pytest.raises(InvalidTransition, match="stays in Staging"):
        lifecycle.archive_challenger(2, reason="ab reject", name=NAME, client=registry,
                                     expected_production=dict(version=1, run_id=RUNS[3]))
    assert transitions(registry) == moved
    assert lifecycle.registry_state(NAME, client=registry)["stages"]["Staging"] == [2]
    done = lifecycle.archive_challenger(2, reason="ab reject", name=NAME, client=registry,
                                        expected_production=dict(version=1, run_id=BASE))
    assert done["changed"] is True


def cli_apply(stand, registry, args):
    """Run the CLI with --apply against the Registry fake; return (code, runs, moves)."""
    from unittest.mock import patch

    for version, run_id in ((1, f"{1:032x}"), (2, f"{2:032x}")):
        registry._version(NAME, version).run_id = run_id  # the design's models
    moved = transitions(registry)
    with patch("mlflow.MlflowClient", return_value=registry):
        code = cli.main(["--log-dir", str(stand.logs), "--out", str(stand.tmp / "out"),
                         "--apply", *args])
    return code, len(registry.tracking), transitions(registry) - moved


def test_valid_inputs_still_pass_and_apply(stand, registry):
    simulate(stand)
    assert cli_apply(stand, registry, ["--design", str(write_design(stand))]) == (0, 1, 1)


def _summary(stand):
    return next(stand.logs.glob("ab_simulation_*.json"))


@pytest.mark.parametrize("case", ["wrong_summary_count", "duplicate_configuration",
                                  "late_design", "empty_decision_rule"])
def test_contradictory_inputs_are_refused_before_mlflow(stand, registry, case):
    """I7-05 (edge_cases.py): each damaged document stops the CLI with code 2, no run, no
    stage change."""
    simulate(stand)
    design_path = write_design(stand)
    args = ["--design", str(design_path)]
    if case == "wrong_summary_count":
        summary = json.loads(_summary(stand).read_text())
        summary["succeeded_by_config"] = {"1": 1}
        path = stand.tmp / "summary.json"
        path.write_text(json.dumps(summary))
        args += ["--summary", str(path)]
    elif case == "duplicate_configuration":
        line = json.loads((stand.logs / "ab_configs.jsonl").read_text().splitlines()[0])
        path = stand.tmp / "configs.jsonl"
        path.write_text(json.dumps(dict(line, traffic_b=.3)) + "\n" + json.dumps(line) + "\n")
        args += ["--configs", str(path)]
    else:
        design = json.loads(design_path.read_text())
        if case == "late_design":
            design["fixed_at"] = "2999-01-01T00:00:00+00:00"
        else:
            design["decision_rule"] = []
        design_path.write_text(json.dumps(design))
    assert cli_apply(stand, registry, args) == (2, 0, 0)
    if case in ("wrong_summary_count", "duplicate_configuration", "late_design"):
        checks = json.loads((stand.tmp / "out" / "checks.json").read_text())["checks"]
        name = dict(wrong_summary_count="run_configuration",
                    duplicate_configuration="configuration_versions_unique",
                    late_design="design_fixed_before_traffic")[case]
        assert [c["name"] for c in checks if not c["passed"]] == [name]


@pytest.mark.parametrize("change, match", [
    (lambda d: d.update(alpha=.1), "alpha"),
    (lambda d: d["sample_size"].update(required_per_group=10), "does not follow"),
    (lambda d: d.update(fixed_at="yesterday"), "ISO 8601"),
    (lambda d: d["hypotheses"].update(sidedness="two-sided"), "hypotheses"),
])
def test_design_parameters_must_be_consistent(stand, change, match):
    path = write_design(stand)
    design = json.loads(path.read_text())
    change(design)
    path.write_text(json.dumps(design))
    with pytest.raises(ab_design.DesignError, match=match):
        ab_design.load_design(path)
