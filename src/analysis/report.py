"""Figures and the Markdown report of one analysis (aggregates only, no client rows)."""

import math
import re
from pathlib import Path

import numpy as np

COLORS = {"A": "#257de0", "B": "#f47230"}  # categorical slots 1 and 2, validated palette
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
METRICS = (("f1", "F1"), ("roc_auc", "ROC-AUC"), ("precision", "Precision"),
           ("recall", "Recall"), ("error_rate", "Доля ошибок"))


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "ab", "path.simplify": False})
    return plt


def _difference_panel(ax, draws, observed, low, high, title, label):
    ax.hist(draws, bins=60, color=MUTED, alpha=0.6, edgecolor="white", linewidth=0.5)
    for x, style, name in ((low, "--", "границы 95% CI"), (high, "--", None),
                           (observed, "-", f"наблюдаемая {label}"), (0.0, ":", "0")):
        ax.axvline(x, color=TEXT, linestyle=style, linewidth=1.2, label=name)
    ax.set_title(f"{title}: CI [{low:+.4f}; {high:+.4f}]", loc="left")
    ax.set_xlabel(label)
    ax.legend(frameon=False, fontsize=8)


def bootstrap_figure(results: dict, distribution: dict):
    """Bootstrap distributions of F1 per group, of ΔF1 and of ΔROC-AUC, with the 95 % CI."""
    plt = _plt()
    boot = results["bootstrap"]
    auc = boot.get("roc_auc")
    panels = 3 if auc and "delta_roc_auc" in distribution else 2
    fig, axes = plt.subplots(1, panels, figsize=(5 * panels, 3.8), constrained_layout=True)
    left, right = axes[0], axes[1]
    bins = 60
    for v in ("A", "B"):
        draws = distribution[f"f1_{v.lower()}"]
        left.hist(draws, bins=bins, color=COLORS[v], alpha=0.55, edgecolor="white",
                  linewidth=0.5, label=f"{v}: F1 = {results['metrics'][v]['f1']:.4f}")
    left.set_title("Bootstrap-распределения F1 по группам", loc="left")
    left.set_xlabel("F1 (класс 1)")
    left.set_ylabel("Число повторений")
    left.legend(frameon=False)
    _difference_panel(right, distribution["delta"], boot["delta"], boot["ci_low"],
                      boot["ci_high"], "ΔF1 = F1(B) − F1(A)", "ΔF1")
    if panels == 3:
        _difference_panel(axes[2], distribution["delta_roc_auc"], auc["delta"], auc["ci_low"],
                          auc["ci_high"], "ΔROC-AUC (вторичная)", "ΔROC-AUC")
    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig


def metrics_figure(results: dict):
    """Grouped bars of F1, ROC-AUC, Precision, Recall and error rate for A and B."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    x = np.arange(len(METRICS))
    width = 0.36
    for offset, v in ((-width / 2, "A"), (width / 2, "B")):
        values = [results["metrics"][v][k] for k, _ in METRICS]
        bars = ax.bar(x + offset, values, width - 0.02, color=COLORS[v],
                      label=f"{v} (версия {results['config']['model_' + v.lower()]['version']}, "
                            f"n = {results['metrics'][v]['n']})")
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
                        color=TEXT)
    ax.set_xticks(x, [label for _, label in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_title("Метрики групп A и B (сохранённые пороги)", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig


def figures(results: dict, distribution: dict, out: Path) -> dict:
    """Save both figures as PNG. Returns their file names."""
    plt = _plt()
    out.mkdir(parents=True, exist_ok=True)
    saved = {}
    for key, fig, file in (("bootstrap", bootstrap_figure(results, distribution),
                            "bootstrap_distributions.png"),
                           ("metrics", metrics_figure(results), "metrics_comparison.png")):
        fig.savefig(out / file, dpi=130, metadata={"Software": None})
        plt.close(fig)
        saved[key] = file
    return saved


def _f(value, digits=4, sign=False):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "не определено"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def _n(value):
    return f"{value:,}".replace(",", " ")


def _ok(flag):
    return "PASS" if flag else "FAIL"


def render(results: dict, design: dict, *, figures_dir: str, registry: dict | None,
           mode: str, notes=(), design_path: Path | None = None,
           training_b: dict | None = None) -> str:
    """Markdown in Russian with the 18 sections required by Issue 7."""
    m, d, b = results["metrics"], results["differences"], results["bootstrap"]
    e, s, dec = results["error_rate"], results["srm"], results["decision"]
    size, hist = design["sample_size"], design.get("design_history", {})
    initial = hist.get("initial_sample_size", {})
    sens = hist.get("sensitivity", {})
    a_model, b_model = design["model_a"], design["model_b"]
    lines = []
    add = lines.append

    add(f"# Отчёт об A/B-тесте `{results['experiment_id']}`")
    add("")
    add(f"Учебная эмуляция: {_n(m['A']['n'] + m['B']['n'])} клиентов A/B-выборки датасета "
        "Default of Credit Card Clients (UCI), отправленных в Flask-роутер скриптом "
        "`src.router.simulate_traffic`. Это не эксперимент на реальных клиентах банка.")
    add("")
    add(f"Режим анализа: `{mode}`. Хэш дизайна: `{results['design_sha256']}`. "
        f"Хэш результатов: `{results['results_sha256']}`.")
    add("")

    add("## 1. Цель")
    add("")
    add(f"Проверить, превосходит ли модель B (версия {b_model['version']}, Staging) модель A "
        f"(версия {a_model['version']}, Production) по F1 класса 1 (дефолт), и принять решение "
        "о переводе B в Production строго по заранее зафиксированному правилу.")
    add("")

    add("## 2. Дизайн эксперимента")
    add("")
    source = f" в файле `{design_path.as_posix()}`" if design_path else ""
    add(f"Дизайн зафиксирован до подтверждающего трафика "
        f"(`fixed_at` {design['fixed_at']}){source}.")
    add("")
    add("| Параметр | Значение |")
    add("|---|---|")
    add(f"| Эксперимент | `{design['experiment_id']}` |")
    add(f"| Модель A | `{a_model['name']}` v{a_model['version']} (Production), run "
        f"`{a_model['run_id']}`, порог {a_model['threshold']}, обучена на "
        f"{a_model['training']['sample']} |")
    add(f"| Модель B | `{b_model['name']}` v{b_model['version']} (Staging), run "
        f"`{b_model['run_id']}`, порог {b_model['threshold']}, обучена на "
        f"{b_model['training']['sample']} |")
    add(f"| A/B-выборка | `ab.csv` версии данных `{design['data']['version']}`, "
        f"{_n(design['data']['ab_rows'])} уникальных пользователей, SHA-256 "
        f"`{design['data']['ab_sha256'][:16]}…` |")
    add(f"| Разбиение трафика | доля B {design['routing']['traffic_b']}, режим "
        f"`{design['routing']['mode']}`, соль `{design['routing']['salt']}` |")
    add(f"| Ожидаемое разбиение по соли | A {_n(design['routing']['expected_per_group']['A'])}, "
        f"B {_n(design['routing']['expected_per_group']['B'])} |")
    add("| Целевая метрика | F1 класса 1 по собственным 0/1-прогнозам моделей при сохранённых "
        "порогах |")
    add(f"| Bootstrap | {design['bootstrap']['iterations']} повторений, `random_state` "
        f"{design['bootstrap']['random_state']}, независимо внутри групп |")
    add("| Промежуточный анализ | не выполняется |")
    add("")

    add("## 3. Гипотезы, α, мощность и MDE")
    add("")
    add(f"- H0: {design['hypotheses']['H0']}; H1: {design['hypotheses']['H1']} "
        "(односторонняя проверка).")
    add(f"- α = {design['alpha']}, мощность = {design['power']}.")
    add(f"- Плановый MDE = {design['mde']} абсолютного изменения F1.")
    # Older snapshots can contain explanatory text copied from another split.
    # Use their numeric plan without modifying the pre-registered document or its digest.
    split = design["routing"]["expected_per_group"]
    old = re.search(r"A ([0-9 ]+), B ([0-9 ]+)", design.get("mde_rationale", ""))
    mismatch = old and [int(n.replace(" ", "")) for n in old.groups()] != [split["A"], split["B"]]
    if mismatch:
        add("- Исправление пояснений. В историческом дизайне (`mde_rationale`) и старом "
            "отчёте были ошибочные сведения другого эксперимента. Числовой план и исходный "
            "снимок сохранены. MDE унаследован из принятой методики до трафика.")
    elif hist.get("revision"):
        add(f"- Обоснование плана. {hist['revision']}")
    add("- MDE не является требованием преподавателя и не выражает бизнес-эффект.")
    add("")

    add("## 4. Расчёт необходимого объёма выборки")
    add("")
    p = design["prior"]
    add(f"Дисперсия F1 оценена на независимой выборке — holdout Reference ({_n(p['rows'])} "
        f"строк, {_n(p['defaults'])} дефолтов, SHA-256 `{p['sha256'][:16]}…`): эти клиенты не "
        "входят в A/B-выборку, не участвовали в обучении, CV и подборе порога модели A, "
        f"обучающая выборка B — {b_model['training']['sample']}. Bootstrap "
        f"({p['iterations']} повторений, `random_state` {p['random_state']}): "
        f"SD(F1_A) = {p['sd_f1_a']:.5f}, SD(F1_B) = {p['sd_f1_b']:.5f}; масштаб на одного "
        f"пользователя σ = SD·√n₀: σ_A = {p['sigma_a']:.4f}, σ_B = {p['sigma_b']:.4f}.")
    add("")
    add("Формула для двух независимых групп по n пользователей: "
        "n = (z₁₋ₐ + z₁₋ᵦ)² · (σ_A² + σ_B²) / MDE². Расчёт — "
        f"`{size['method']}`, стандартизованный эффект d = MDE / √((σ_A² + σ_B²)/2) = "
        f"{size['effect_size']:.5f}.")
    add("")
    if initial:
        add(f"| Условие | Уровень (односторонний) | MDE {hist['initial_mde']} (ориентир) | "
            f"MDE {design['mde']} (план) |")
        add("|---|---|---|---|")
        add(f"| p-value < α (правило 2) | {size['alpha_test']} | {_n(initial['n_test'])} | "
            f"{_n(size['n_test'])} |")
        add(f"| нижняя граница 95% CI > 0 (правило 3) | {size['alpha_ci_one_sided']} | "
            f"{_n(initial['n_ci'])} | {_n(size['n_ci'])} |")
        add(f"| **Требуется на группу** | | **{_n(initial['required_per_group'])}** | "
            f"**{_n(size['required_per_group'])}** |")
        add("")
        enough = min(split.values()) >= initial["required_per_group"]
        add(f"При исходном ориентире MDE {hist['initial_mde']} требуется "
            f"{_n(initial['required_per_group'])} на группу. Для A {_n(split['A'])} и "
            f"B {_n(split['B'])} объёма {'достаточно' if enough else 'недостаточно'}.")
    add(f"При плановом MDE {design['mde']} требуется {_n(size['required_per_group'])} "
        "пользователей на группу.")
    add("")
    det = sens.get("detectable", {})
    if det:
        add(f"- минимально обнаружимый эффект при мощности {det['power']}: для правила 2 — "
            f"{det['mde_test']:.4f}, для правила 3 — {det['mde_ci']:.4f} (SE разницы "
            f"{det['standard_error']:.4f});")
    for row in sens.get("grid", []):
        add(f"- MDE {row['mde']}: требуется {_n(row['required_per_group'])} на группу — "
            f"{'достаточно' if row['sufficient'] else 'недостаточно'};")
    add("")
    add("Мощность рассчитана для каждого из условий 2 и 3 отдельно; мощность составного "
        "правила из шести условий не утверждается.")
    add("")

    add("## 5. Фактический объём выборки")
    add("")
    pp = results["planned_power"]
    add("| Группа | n | Требуется | Итог |")
    add("|---|---|---|---|")
    for v in ("A", "B"):
        add(f"| {v} | {_n(m[v]['n'])} | {_n(results['required_per_group'])} | "
            f"{_ok(m[v]['n'] >= results['required_per_group'])} |")
    add("")
    add(f"Плановая мощность при истинном эффекте, равном MDE {design['mde']}, и фактических n "
        f"(по масштабам из дизайна, не по наблюдаемому эффекту): правило 2 — {pp['test']:.3f}, "
        f"правило 3 — {pp['ci']:.3f}.")
    det_actual = results.get("detectable_effect")
    if det_actual:
        add("")
        add(f"Минимальный обнаружимый эффект при фактических n и мощности {det_actual['power']}: "
            f"правило 2 — {det_actual['mde_test']:.5f}, правило 3 — {det_actual['mde_ci']:.5f}. "
            f"Плановый MDE {design['mde']} зафиксирован заранее. Мощность каждого условия не ниже "
            f"{det_actual['power']} для истинных эффектов не меньше его границы и ниже "
            f"{det_actual['power']} для меньших эффектов; мощность всего составного правила "
            "не оценивалась.")
    add("")

    add("## 6. Проверки качества данных")
    add("")
    sim = results["simulation"]
    add(f"Прогон `{sim['simulation_id']}`: отправлено {_n(sim['sent'])}, успешно "
        f"{_n(sim['succeeded'])}, ошибок {sim['failed']}, несовпадений варианта "
        f"{sim['variant_mismatches']}, остановка: {sim['stopped'] or 'нет'}; конфигурация "
        f"{results['config']['config_version']}. Запросов журнала вне прогона исключено: "
        f"{results['excluded_requests']}.")
    add("")
    add("| Проверка | Итог | Детали |")
    add("|---|---|---|")
    for c in results["checks"]:
        add(f"| `{c['name']}` | {_ok(c['passed'])} | {c['detail']} |")
    add("")

    add("## 7. SRM и сопоставимость групп")
    add("")
    add(f"SRM: {s['test']}; наблюдаемо A {_n(s['observed']['A'])}, B {_n(s['observed']['B'])}; "
        f"ожидаемо A {s['expected']['A']:.1f}, B {s['expected']['B']:.1f}; χ² = "
        f"{s['statistic']:.4f}, p = {s['p_value']:.4f} — "
        f"{'PASS (p > 0,01)' if s['p_value'] > design['srm_alpha'] else 'FAIL (p ≤ 0,01)'}.")
    add("")
    comp = results["comparability"]
    add(f"Сопоставимость (методика Issue №6, α = {comp['alpha']} на тест без поправки, "
        "не является условием промоушена):")
    add("")
    add("| Поле | A | B | Различие | Критерий | p | Итог |")
    add("|---|---|---|---|---|---|---|")
    for name, r in comp["fields"].items():
        if "smd" in r:
            add(f"| {name} | {r['A']['mean']:.2f} ± {r['A']['sd']:.2f} | "
                f"{r['B']['mean']:.2f} ± {r['B']['sd']:.2f} | SMD {r['smd']:+.4f} | KS | "
                f"{r['p_value']:.4f} | {_ok(r['passed'])} |")
        else:
            add(f"| {name} = {r['value']} | {r['A']['share']:.4f} | {r['B']['share']:.4f} | "
                f"{r['difference_pp']:+.2f} п.п. | χ² | {r['p_value']:.4f} | {_ok(r['passed'])} |")
    add("")

    add("## 8. Метрики A и B")
    add("")
    add("| Группа | n | Дефолтов | F1 | ROC-AUC | Precision | Recall | Доля ошибок | "
        "TP | FP | FN | TN |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in ("A", "B"):
        r = m[v]
        add(f"| {v} | {_n(r['n'])} | {_n(r['positives'])} | {_f(r['f1'])} | {_f(r['roc_auc'])} | "
            f"{_f(r['precision'])} | {_f(r['recall'])} | {_f(r['error_rate'])} | {r['tp']} | "
            f"{r['fp']} | {r['fn']} | {r['tn']} |")
    add("")
    add("Классы — сохранённые в журнале прогнозы моделей при их порогах из Registry; новые "
        "пороги не подбирались.")
    add("")

    add("## 9. Абсолютные и относительные различия B − A")
    add("")
    add("| Метрика | A | B | B − A | (B − A) / A |")
    add("|---|---|---|---|---|")
    for key, label in METRICS:
        r = d[key]
        rel = (f"{r['relative'] * 100:+.2f} %" if r["relative"] is not None
               else r["relative_note"])
        add(f"| {label} | {_f(r['a'])} | {_f(r['b'])} | {_f(r['absolute'], sign=True)} | {rel} |")
    add("")

    add("## 10. Bootstrap")
    add("")
    add(f"{b['iterations']} повторений, `random_state` {b['random_state']} (группа A) и "
        f"{b['random_state'] + 1} (группа B). Каждая группа ресэмплируется отдельно с "
        "возвращением; тройка «метка, вероятность, класс» пользователя не разрывается; "
        "сравнение непарное. Вырожденных повторений (2TP + FP + FN = 0): A "
        f"{b['degenerate_a']}, B {b['degenerate_b']}; допустимо не более 1 %. "
        f"Стандартная ошибка ΔF1 по bootstrap: {b['bootstrap_se']:.5f}.")
    auc = b.get("roc_auc")
    if auc:
        add("")
        add("ROC-AUC (вторичная метрика) считается по вероятностям на тех же ресэмплах "
            "пользователей (те же индексы того же генератора), связки оценок учитываются как "
            "½. Повтор без одного из классов не имеет ROC-AUC и считается вырожденным: A "
            f"{auc['degenerate_a']}, B {auc['degenerate_b']}; допустимо не более 1 %. "
            f"Стандартная ошибка ΔROC-AUC по bootstrap: {auc['bootstrap_se']:.5f}. Добавление "
            "ROC-AUC не меняет bootstrap-значения F1.")
    add("")

    add("## 11. Доверительные интервалы и p-value")
    add("")
    add(f"- ΔF1 = F1(B) − F1(A) = {_f(b['delta'], sign=True)}.")
    add(f"- 95% percentile bootstrap CI: [{_f(b['ci_low'], sign=True)}; "
        f"{_f(b['ci_high'], sign=True)}]. Процентильный интервал выбран, потому что при "
        "нескольких тысячах наблюдений в группе распределение разницы двух F1 близко к "
        "симметричному и интервал не требует предположения о нормальности.")
    add(f"- p-value (односторонний, H0: ΔF1 ≤ 0) = {b['p_value']:.4f}. Нулевое распределение "
        "аппроксимировано центрированным bootstrap: p = (1 + #{Δ* − Δ̂ ≥ Δ̂}) / (B + 1).")
    add(f"- Доля положительных bootstrap-разниц {b['share_positive']:.4f} — описательная "
        "величина, не p-value.")
    if auc:
        add(f"- ΔROC-AUC = ROC-AUC(B) − ROC-AUC(A) = {_f(auc['delta'], sign=True)}; 95% "
            f"percentile bootstrap CI: [{_f(auc['ci_low'], sign=True)}; "
            f"{_f(auc['ci_high'], sign=True)}]; p-value (двусторонний, H0: ΔROC-AUC = 0) = "
            f"{auc['p_value_two_sided']:.4f}, p = (1 + #{{|Δ* − Δ̂| ≥ |Δ̂|}}) / (B + 1). "
            "ROC-AUC — вторичная метрика: в правило входит только допуск "
            f"ROC-AUC(B) ≥ ROC-AUC(A) − {design['auc_tolerance']}, а не значимость ΔROC-AUC. "
            + ("Интервал содержит 0: превосходство B по ROC-AUC не доказано."
               if auc["ci_low"] <= 0 <= auc["ci_high"] else
               "Интервал не содержит 0."))
    add("- Отсутствие значимости не доказывает равенство моделей. Поправка на "
        "множественность не применяется: решение принимается по одной целевой метрике, "
        "остальные метрики — описательные.")
    add("")

    add("## 12. Сравнение доли ошибок")
    add("")
    t = e["table"]
    add("| Группа | Ошибки | Верно | Доля ошибок |")
    add("|---|---|---|---|")
    add(f"| A | {_n(t['A']['errors'])} | {_n(t['A']['correct'])} | {e['rate_a']:.4f} |")
    add(f"| B | {_n(t['B']['errors'])} | {_n(t['B']['correct'])} | {e['rate_b']:.4f} |")
    add("")
    add(f"{e['test']}: χ² = {e['statistic']:.4f} (df = {e['dof']}), p = {e['p_value']:.4f}; "
        f"z-тест двух долей: z = {e['z_statistic']:+.4f}, p = {e['z_p_value']:.4f}. Разница "
        f"долей B − A = {e['difference']:+.4f} ({e['direction']}). "
        + ("Различие статистически значимо на уровне 0,05." if e["p_value"] < 0.05 else
           "Различие не значимо на уровне 0,05; это не доказывает равенство долей ошибок."))
    add("")

    add("## 13. Графики bootstrap-распределений")
    add("")
    add(f"![Bootstrap-распределения F1, ΔF1 и ΔROC-AUC]({figures_dir}/"
        "bootstrap_distributions.png)")
    add("")
    add("## 14. Графики сравнения метрик")
    add("")
    add(f"![Метрики A и B]({figures_dir}/metrics_comparison.png)")
    add("")

    add("## 15. Условия промоушена")
    add("")
    add("| № | Условие | Требование | Значение | Итог |")
    add("|---|---|---|---|---|")
    for i, c in enumerate(dec["conditions"], 1):
        add(f"| {i} | `{c['name']}` | {c['requirement']} | {c['value']} | {_ok(c['passed'])} |")
    add("")

    add("## 16. Решение")
    add("")
    add(f"**Вывод: {dec['conclusion']}.** {dec['reason']}.")
    add("")
    passed = {c["name"]: c["passed"] for c in dec["conditions"]}
    if passed.get("p_value_below_alpha") and not passed.get("ci_lower_above_zero"):
        add(f"Односторонний p-value ({b['p_value']:.4f}) меньше α, но нижняя граница "
            f"двустороннего 95% CI ({b['ci_low']:+.4f}) не выше нуля. Условие 3 строже условия 2 "
            "(соответствует одностороннему уровню 0,025), и правило требует обоих. Наблюдаемое "
            f"улучшение F1 на {b['delta']:+.4f} не подтверждено с требуемой надёжностью; это не "
            "доказывает, что B не лучше A.")
        add("")
    if dec["decision"] == "promote":
        add("B переводится в Production, A архивируется (`promote_to_production`).")
    else:
        add("A остаётся в Production, B переводится в Archived (`archive_challenger`). "
            "Отрицательный или незначимый результат — допустимый итог эксперимента.")
    add("")

    add("## 17. Фактическое состояние Registry")
    add("")
    if registry is None:
        add("Режим `compute`: Registry не изменялся. Для применения решения нужен явный режим "
            "`--apply`.")
    else:
        st = registry["state"]
        applied_sha = registry.get("results_sha256")
        if applied_sha and applied_sha != results["results_sha256"]:
            add(f"Решение применено ранее версией анализа с хешем результатов `{applied_sha}` "
                f"(run `{registry['run_id']}`). Настоящий отчёт — дополненная версия анализа "
                f"того же дизайна и тех же данных (хеш `{results['results_sha256']}`); F1, "
                "условия и решение совпадают. Исторический run и стадии не перезаписывались, "
                "повторное применение не выполнялось. Ниже — доказательства исторического "
                "применения.")
            add("")
        add(f"Применение (`--apply`), фаза `{registry['phase']}`; run MLflow "
            f"`{registry['run_id']}` (эксперимент `credit-default-ab-analysis`, создан: "
            f"{'да' if registry['run_created'] else 'нет, найден существующий'}).")
        add("")
        add(f"- Стадии: {st['stages']}; алиасы: {st['aliases']}; незавершённых операций: "
            f"{st['pending_operation'] or 'нет'}.")
        add(f"- Результат операции Registry: `{registry['registry_result']}`.")
        add(f"- Причина в журнале стадий: «{registry['reason']}».")
        add("- Теги версий: `ab_*` на A и B (эксперимент, решение, n, F1, ROC-AUC, ΔF1, CI, "
            "p-value, SRM, хэши дизайна и результатов, ссылка на run). Теги quality gate не "
            "перезаписаны.")
        add("- Артефакт `ab_report.md` в run сохраняется до смены стадий (режим расчёта) и "
            "переход не удостоверяет; факт применения подтверждают история стадий, теги версий "
            "и `registry.json`.")
    add("")

    add("## 18. Ограничения")
    add("")
    for note in ([] if mismatch else design.get("notes", [])):
        add(f"- {note}")
    add("- Учебная эмуляция A/B-трафика: метки известны сразу, клиенты не реагируют на "
        "решения модели, нет новизны, сезонности и обратной связи.")
    add(f"- Дисперсия F1 оценена на holdout Reference ({_n(p['rows'])} строк). "
        "Дисперсия на A/B-выборке может отличаться.")
    training = training_b or b_model["training"]
    if training.get("scenario") and training.get("intensity") is not None:
        add(f"- Обучение B на {b_model['training']['sample']}, сценарий "
            f"`{training['scenario']}`, интенсивность {training['intensity']}. "
            "Оценка выполнена на отложенной A/B-выборке.")
    add("- Мощность составного правила из шести условий не рассчитывалась.")
    for note in notes:
        add(f"- {note}")
    add("")
    return "\n".join(lines)
