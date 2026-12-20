"""Checks of the A/B assignment and of the comparability of groups A and B.

Subcommands:
  sticky  1 000 repeated POST /predict of one synthetic user to the running router.
  split   Shares of B for 10 000 unique synthetic IDs per configuration, SRM chi-square.
  groups  Real traffic of one configuration: completeness of the log against the ground
          truth file and the source sample, SRM, and balance of AGE, LIMIT_BAL, SEX and the
          default rate between groups.
  report  Markdown summary of the JSON results (aggregates only, no rows).

The design is fixed before the data are seen: SRM uses a chi-square goodness-of-fit test
with threshold p > 0.01 (Issue 6); balance uses alpha = 0.05 for each test without a
multiplicity correction, which flags imbalance more readily than a corrected level.
Numerical features: two-sample Kolmogorov-Smirnov test of the whole distribution, plus the
standardized mean difference. Binary fields: Pearson chi-square test of the 2x2 table
without continuity correction, plus the difference of shares.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data.prepare import FEATURES
from src.drift.storage import load_batch
from src.router import routing
from src.router.app import DEFAULT_SALT
from src.router.journal import COLUMNS
from src.router.models import CHECK
from src.router.simulate_traffic import TRUTH, call

SRM_ALPHA, BALANCE_ALPHA, MAX_DEVIATION_PP = 0.01, 0.05, 2.0
NUMERIC, BINARY = ("AGE", "LIMIT_BAL"), {"SEX": 2, "default": 1}  # field: value counted


class CheckError(RuntimeError):
    pass


def srm(counts: dict, share_b: float) -> dict:
    total = counts["A"] + counts["B"]
    expected = [total * (1 - share_b), total * share_b]
    if min(expected) == 0:
        # One group is empty by design: no test, any request in it is a mismatch.
        p, passed = None, [counts["A"], counts["B"]][expected.index(0)] == 0
    else:
        p = float(stats.chisquare([counts["A"], counts["B"]], expected).pvalue)
        passed = p > SRM_ALPHA
    return dict(test="chi-square goodness of fit", expected_share_b=share_b,
                actual_share_b=counts["B"] / total, p_value=p, passed=passed)


# sticky ---------------------------------------------------------------------------------
def sticky(url: str, user_id: str, repeats: int) -> dict:
    status, config = call(url, "/config")
    if status != 200 or config.get("config_version") is None:
        raise CheckError(f"GET /config returned {status}: {config}")
    body = {"user_id": user_id, "features": CHECK, "audit": {"SEX": 1}}
    seen, versions, failures = {}, set(), 0
    for _ in range(repeats):
        status, answer = call(url, "/predict", body)
        if status != 200:
            failures += 1
            continue
        key = (answer["variant"], answer["model_version"])
        seen[key] = seen.get(key, 0) + 1
        versions.add(answer["config_version"])
    expected = routing.variant(config["salt"], user_id, config["effective_traffic_b"])
    outcome = [dict(variant=v, model_version=m, requests=n) for (v, m), n in seen.items()]
    return dict(check="sticky", user_id=user_id, repeats=repeats, failures=failures,
                config_versions=sorted(versions), expected_variant=expected, outcomes=outcome,
                salt=config["salt"], traffic_b=config["effective_traffic_b"],
                passed=failures == 0 and len(seen) == 1 and len(versions) == 1
                and outcome[0]["variant"] == expected)


# split ----------------------------------------------------------------------------------
def split(salt: str, shares: list[float], n: int) -> dict:
    ids = [f"split-{i:05d}" for i in range(n)]
    buckets = [routing.bucket(salt, uid) for uid in ids]
    results = []
    for share in shares:
        share = routing.traffic_share(share)
        b = sum(routing.choose(x, share) == "B" for x in buckets)
        counts = {"A": n - b, "B": b}
        test = srm(counts, share)
        deviation = (b / n - share) * 100
        results.append(dict(traffic_b=share, counts=counts, deviation_pp=deviation, srm=test,
                            passed=abs(deviation) <= MAX_DEVIATION_PP and test["passed"]))
    return dict(check="split", salt=salt, users=n, configurations=results,
                passed=all(r["passed"] for r in results))


# groups ---------------------------------------------------------------------------------
def _read(path: Path, header: tuple) -> pd.DataFrame:
    with path.open(encoding="utf-8", newline="") as stream:
        if tuple(next(csv.reader(stream), ())) != header:
            raise CheckError(f"{path}: unexpected header")
    return pd.read_csv(path, dtype={"request_id": str, "user_id": str, "simulation_id": str})


def _numeric(a: pd.Series, b: pd.Series) -> dict:
    def describe(x):
        return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                    median=float(x.median()), q1=float(x.quantile(.25)), q3=float(x.quantile(.75)))
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    p = float(stats.ks_2samp(a, b).pvalue)
    return dict(A=describe(a), B=describe(b), test="two-sample Kolmogorov-Smirnov",
                p_value=p, smd=float((b.mean() - a.mean()) / pooled), passed=p >= BALANCE_ALPHA)


def _binary(a: pd.Series, b: pd.Series, value: int) -> dict:
    table = [[int((a == value).sum()), int((a != value).sum())],
             [int((b == value).sum()), int((b != value).sum())]]
    p = float(stats.chi2_contingency(table, correction=False).pvalue)
    share_a, share_b = table[0][0] / len(a), table[1][0] / len(b)
    return dict(value=value, A=dict(n=len(a), count=table[0][0], share=share_a),
                B=dict(n=len(b), count=table[1][0], share=share_b),
                difference_pp=(share_b - share_a) * 100,
                test="Pearson chi-square 2x2 without continuity correction",
                p_value=p, passed=p >= BALANCE_ALPHA)


def groups(log_dir: Path, root: Path, day: str, config_version: int,
           simulation_id: str | None = None) -> dict:
    requests = _read(log_dir / "ab_requests.csv", COLUMNS)
    truth = _read(log_dir / "ab_ground_truth.csv", TRUTH)
    configs = [json.loads(x) for x in (log_dir / "ab_configs.jsonl").read_text("utf-8").splitlines()]
    config = next((c for c in configs if c["config_version"] == config_version), None)
    if config is None:
        raise CheckError(f"config_version {config_version} is not in ab_configs.jsonl")
    if not requests["request_id"].is_unique or not truth["request_id"].is_unique:
        raise CheckError("Repeated request_id in the log or in the ground truth file")
    truth = truth[truth["config_version"] == config_version]
    if simulation_id is not None:
        truth = truth[truth["simulation_id"] == simulation_id]
    if truth.empty:
        raise CheckError("No ground truth rows for this configuration")
    if not truth["user_id"].is_unique:
        raise CheckError("A user was sent more than once; select one run with --simulation-id")
    logged = requests[requests["config_version"] == config_version]
    joined = truth.merge(logged, on="request_id", how="left", suffixes=("_truth", ""),
                         indicator=True)
    missing = int((joined["_merge"] != "both").sum())
    mismatched = int(((joined["user_id_truth"] != joined["user_id"])
                      | (joined["config_version_truth"] != joined["config_version"]))[
        joined["_merge"] == "both"].sum())
    parts, report = load_batch(root, day)
    source = parts["ab"].set_index("user_id")
    frame = joined[joined["_merge"] == "both"].set_index("user_id")
    unknown = int((~frame.index.isin(source.index)).sum())
    differing = {}
    if not unknown:
        src = source.loc[frame.index]
        for name in (*FEATURES, "SEX"):
            differing[name] = int((~np.isclose(frame[name].astype(float), src[name].astype(float),
                                                rtol=0, atol=1e-9)).sum())
        differing["default"] = int((frame["default"] != src["default"]).sum())
    completeness = dict(ground_truth_rows=len(truth), logged_rows_of_config=len(logged),
                        missing_in_log=missing, user_or_config_mismatch=mismatched,
                        unknown_users=unknown, differing_from_source=differing,
                        other_requests_of_config=len(logged) - (len(truth) - missing))
    complete = (missing == 0 and mismatched == 0 and unknown == 0
                and not any(differing.values()))
    if not complete:
        return dict(check="groups", config_version=config_version, complete=False,
                    completeness=completeness, passed=False)
    a, b = frame[frame["variant"] == "A"], frame[frame["variant"] == "B"]
    counts = {"A": len(a), "B": len(b)}
    expected_b = config["effective_traffic_b"]
    assigned = frame.reset_index().apply(
        lambda r: routing.choose(routing.bucket(config["salt"], r["user_id"]), expected_b), axis=1)
    mismatches = int((assigned.to_numpy() != frame["variant"].to_numpy()).sum())
    test = srm(counts, expected_b)
    result = dict(check="groups", config_version=config_version, config=config,
                  simulation_ids=sorted(truth["simulation_id"].unique()), data_version=
                  report["dataset"]["version"], ab_sha256=report["dataset"]["sha256"]["ab"],
                  complete=True, completeness=completeness, counts=counts,
                  assignment_mismatches=mismatches, assignment_passed=mismatches == 0,
                  srm=test, alpha=BALANCE_ALPHA)
    if min(counts.values()) == 0:
        # Shares 0 and 1 leave one group empty: there is nothing to compare it with.
        empty = "B" if counts["B"] == 0 else "A"
        result.update(balance={}, balance_applicable=False, balance_passed=None,
                      note=f"Group {empty} is empty with the share of B {expected_b}: the balance "
                           "of groups cannot be compared, only the assignment and SRM are checked")
        result["passed"] = test["passed"] and mismatches == 0
        return result
    balance = {name: _numeric(a[name], b[name]) for name in NUMERIC}
    balance.update({name: _binary(a[name], b[name], value) for name, value in BINARY.items()})
    balance_passed = all(r["passed"] for r in balance.values())
    # A wrong assignment fails the check even when group sizes and balance look fine.
    result.update(balance=balance, balance_applicable=True, balance_passed=balance_passed,
                  passed=test["passed"] and mismatches == 0 and balance_passed)
    return result


# report ---------------------------------------------------------------------------------
def _p(value) -> str:
    return "—" if value is None else f"{value:.4f}"


def render(results: list[dict]) -> str:
    lines = ["# Проверка распределения и сопоставимости групп A/B", "",
             f"Уровни: SRM — p > {SRM_ALPHA}; баланс — α = {BALANCE_ALPHA} для каждого теста "
             "без поправки на множественность. Значения ниже — агрегаты, строк клиентов нет.", ""]
    for r in results:
        if r["check"] == "sticky":
            outcome = ", ".join(f"{o['variant']} (версия {o['model_version']}): {o['requests']}"
                                for o in r["outcomes"])
            lines += ["## Закрепление пользователя", "",
                      f"`{r['user_id']}`, {r['repeats']} запросов, конфигурация "
                      f"{r['config_versions']}, доля B {r['traffic_b']}: {outcome}; ошибок "
                      f"{r['failures']}; ожидаемый вариант {r['expected_variant']}. "
                      f"Итог: {'PASS' if r['passed'] else 'FAIL'}.", ""]
        elif r["check"] == "split":
            lines += [f"## Пропорции на {r['users']} уникальных ID (соль `{r['salt']}`)", "",
                      "| Доля B | A | B | Факт B | Отклонение, п.п. | SRM p | Итог |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
            for c in r["configurations"]:
                lines.append(f"| {c['traffic_b']:.2f} | {c['counts']['A']} | {c['counts']['B']} | "
                             f"{c['srm']['actual_share_b']:.4f} | {c['deviation_pp']:+.2f} | "
                             f"{_p(c['srm']['p_value'])} | {'PASS' if c['passed'] else 'FAIL'} |")
            lines.append("")
        elif r["check"] == "groups":
            c = r["config"]
            lines += [f"## Реальный A/B-поток, конфигурация {r['config_version']}", "",
                      f"Доля B {c['effective_traffic_b']}, режим `{c['mode']}`, модели A "
                      f"v{c['model_a']['version']} и B "
                      f"{'v' + str(c['model_b']['version']) if c['model_b'] else '—'}, данные "
                      f"`{r.get('data_version')}`.", ""]
            if not r["complete"]:
                lines += [f"Журнал неполон: {json.dumps(r['completeness'])}. Итог: FAIL.", ""]
                continue
            s = r["srm"]
            lines += [f"Группы: A {r['counts']['A']}, B {r['counts']['B']}, факт B "
                      f"{s['actual_share_b']:.4f}, SRM p = {_p(s['p_value'])} "
                      f"({'PASS' if s['passed'] else 'FAIL'}). Несовпадений варианта с "
                      f"расчётом по соли: {r['assignment_mismatches']}.", ""]
            if not r.get("balance_applicable", True):
                lines += [f"Сравнение групп невозможно: {r['note']}. Итог: "
                          f"{'PASS' if r['passed'] else 'FAIL'}.", ""]
                continue
            lines += ["| Признак | A | B | Разница | Тест | p | Итог |",
                      "| --- | --- | --- | --- | --- | ---: | --- |"]
            for name in NUMERIC:
                x = r["balance"][name]
                lines.append(
                    f"| {name} | {x['A']['mean']:.2f} ± {x['A']['sd']:.2f}; медиана "
                    f"{x['A']['median']:g} | {x['B']['mean']:.2f} ± {x['B']['sd']:.2f}; медиана "
                    f"{x['B']['median']:g} | SMD {x['smd']:+.4f} | KS | {_p(x['p_value'])} | "
                    f"{'PASS' if x['passed'] else 'FAIL'} |")
            for name, label in (("SEX", "SEX = 2"), ("default", "default = 1")):
                x = r["balance"][name]
                lines.append(
                    f"| {label} | {x['A']['share']:.4f} ({x['A']['count']}) | "
                    f"{x['B']['share']:.4f} ({x['B']['count']}) | {x['difference_pp']:+.2f} п.п. | "
                    f"χ² | {_p(x['p_value'])} | {'PASS' if x['passed'] else 'FAIL'} |")
            lines += ["", f"Итог: {'PASS' if r['passed'] else 'FAIL'}.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sticky")
    p.add_argument("--url", default="http://localhost:5001")
    p.add_argument("--user-id", default="sticky-check-0001")
    p.add_argument("--repeats", type=int, default=1000)
    p = sub.add_parser("split")
    p.add_argument("--salt", default=DEFAULT_SALT)
    p.add_argument("--shares", type=float, nargs="+", default=[0.3, 0.5])
    p.add_argument("--users", type=int, default=10_000)
    p = sub.add_parser("groups")
    p.add_argument("--log-dir", type=Path, default=Path("logs"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--config-version", type=int, required=True)
    p.add_argument("--simulation-id")
    p = sub.add_parser("report")
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    for name in ("sticky", "split", "groups"):
        sub.choices[name].add_argument("--out", type=Path, help="also write the JSON result here")
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            results = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
            args.out.write_text(render(results), encoding="utf-8", newline="\n")
            print(args.out)
            return 0
        if args.command == "sticky":
            result = sticky(args.url, routing.check_name(args.user_id, "user_id"), args.repeats)
        elif args.command == "split":
            result = split(routing.check_name(args.salt, "salt"), args.shares, args.users)
        else:
            result = groups(args.log_dir, args.root, args.date, args.config_version,
                            args.simulation_id)
    except (CheckError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
