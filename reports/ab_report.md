# Отчёт об A/B-тесте `ab-20261220-v1-v2`

Учебная эмуляция: трафик — 9 000 клиентов отложенной A/B-выборки датасета Default of Credit Card Clients (UCI), отправленных в Flask-роутер скриптом `src.router.simulate_traffic`. Это не эксперимент на реальных клиентах банка.

Режим анализа: `compute`. Хэш дизайна: `d8a9e1f679854d8bb0ab7b80c3a7cf5565755f5d86ddc653109efcb823a41b59`. Хэш результатов: `f9288c99787ff5687074d9aedf82f7d78fef06522cc18cb7d7823bf743e699ef`.

## 1. Цель

Проверить, превосходит ли модель B (версия 2, Staging) модель A (версия 1, Production) по F1 класса 1 (дефолт), и принять решение о переводе B в Production строго по заранее зафиксированному правилу.

## 2. Дизайн эксперимента

Дизайн зафиксирован до подтверждающего трафика (`fixed_at` 2026-12-20T09:00:15+00:00) в файле `reports/ab_design.json`.

| Параметр | Значение |
|---|---|
| Эксперимент | `ab-20261220-v1-v2` |
| Модель A | `credit-default-model` v1 (Production), run `15096b91260144338bd6229f38e4adc7`, порог 0.28, обучена на reference |
| Модель B | `credit-default-model` v2 (Staging), run `38f2f8edc2fd4fa0a79fee2ba5417e67`, порог 0.28, обучена на current |
| A/B-выборка | `ab.csv` версии данных `53d3502015734e42a37c7d7fea9a3448`, 9 000 уникальных пользователей, SHA-256 `03b72ba14bd9b281…` |
| Разбиение трафика | доля B 0.5, режим `ab`, соль `ab-20261220-v1-v2` |
| Ожидаемое разбиение по соли | A 4 534, B 4 466 |
| Целевая метрика | F1 класса 1 по собственным 0/1-прогнозам моделей при сохранённых порогах |
| Bootstrap | 5000 повторений, `random_state` 42, независимо внутри групп |
| Промежуточный анализ | не выполняется |

## 3. Гипотезы, α, мощность и MDE

- H0: F1(B) - F1(A) <= 0; H1: F1(B) - F1(A) > 0 (односторонняя проверка).
- α = 0.05, мощность = 0.8.
- MDE = 0.055 абсолютного изменения F1. Первоначальный ориентир — 0.05.
- Обоснование MDE: Refined before any confirmatory traffic, from the sensitivity analysis at the fixed sample of 9 000 unique users (A 4 534, B 4 466 under the design salt) with alpha, power and the promotion rule unchanged. The smallest effect with power 0.8 for the stricter condition (lower bound of the 95 % CI > 0) at these sizes is about 0.053; 0.055 is the nearest step of the 0.005 grid at or above it. It is about 11 % of model A's holdout F1 (0.51) and about 3.3 standard errors of one F1 estimate on the Reference holdout. It was not chosen from A/B results and is not a business requirement.
- MDE не является требованием преподавателя и не выражает бизнес-эффект.

## 4. Расчёт необходимого объёма выборки

Дисперсия F1 оценена на независимой выборке — holdout Reference (3 001 строк, 664 дефолтов, SHA-256 `6606d9c256863665…`): эти клиенты не входят в A/B-выборку, не участвовали в обучении, CV и подборе порога модели A, модель B обучена только на Current. Bootstrap (5000 повторений, `random_state` 42): SD(F1_A) = 0.01649, SD(F1_B) = 0.01623; масштаб на одного пользователя σ = SD·√n₀: σ_A = 0.9036, σ_B = 0.8889.

Формула для двух независимых групп по n пользователей: n = (z₁₋ₐ + z₁₋ᵦ)² · (σ_A² + σ_B²) / MDE². Расчёт — `statsmodels.stats.power.NormalIndPower, alternative='larger', ratio=1`, стандартизованный эффект d = MDE / √((σ_A² + σ_B²)/2) = 0.06137.

| Условие | Уровень (односторонний) | MDE 0,05 (исходный) | MDE 0.055 (итоговый) |
|---|---|---|---|
| p-value < α (правило 2) | 0.05 | 3 973 | 3 284 |
| нижняя граница 95% CI > 0 (правило 3) | 0.025 | 5 044 | 4 169 |
| **Требуется на группу** | | **5 044** | **4 169** |

Исходный расчёт при MDE 0.05 потребовал 5 044 пользователей на группу; при фиксированной выборке из 9 000 уникальных пользователей соль даёт A 4 534 и B 4 466 — объёма не хватало. До подтверждающего трафика выполнен анализ чувствительности при фиксированном объёме:

- минимально обнаружимый эффект при мощности 0.8: для правила 2 — 0.0470, для правила 3 — 0.0529 (SE разницы 0.0189);
- MDE 0.04: требуется 7 881 на группу — недостаточно;
- MDE 0.045: требуется 6 227 на группу — недостаточно;
- MDE 0.05: требуется 5 044 на группу — недостаточно;
- MDE 0.055: требуется 4 169 на группу — достаточно;
- MDE 0.06: требуется 3 503 на группу — достаточно;

Уточнение дизайна: Refined on 2026-12-20 by decision of the project owner before any confirmatory traffic: with the initial MDE 0.05 the CI condition needs 5044 users per group, the fixed sample of 9000 unique users gives A 4534 and B 4466. Alpha, power, hypotheses and the promotion rule are unchanged. Неизменны: alpha, power, hypotheses, the promotion rule (all six conditions), the bootstrap and the sample: only the MDE was refined.

Мощность рассчитана для каждого из условий 2 и 3 отдельно; мощность составного правила из шести условий не утверждается.

## 5. Фактический объём выборки

| Группа | n | Требуется | Итог |
|---|---|---|---|
| A | 4 534 | 4 169 | PASS |
| B | 4 466 | 4 169 | PASS |

Плановая мощность при истинном эффекте, равном MDE 0.055, и фактических n (по масштабам из дизайна, не по наблюдаемому эффекту): правило 2 — 0.897, правило 3 — 0.829.

Минимальный обнаружимый эффект при фактических n и мощности 0.8: правило 2 — 0.04698, правило 3 — 0.05293. Плановый MDE 0.055 — заранее выбранный ориентир, округлённый вверх до шага 0,005; он не равен этим границам. Мощность каждого условия не ниже 0.8 для истинных эффектов не меньше его границы и ниже 0.8 для меньших эффектов; мощность всего составного правила не оценивалась.

## 6. Проверки качества данных

Прогон `25b64670a54c489799380a5a1e0412fa`: отправлено 9 000, успешно 9 000, ошибок 0, несовпадений варианта 0, остановка: нет; конфигурация 1. Запросов журнала вне прогона исключено: 0.

| Проверка | Итог | Детали |
|---|---|---|
| `single_simulation` | PASS | simulation 25b64670a54c489799380a5a1e0412fa among 1 runs in the label file |
| `summary_present` | PASS | ab_simulation_25b64670a54c489799380a5a1e0412fa.json found |
| `run_complete` | PASS | rows 9000, sent 9000, succeeded 9000, failed 0, stopped None |
| `run_data_version` | PASS | run 53d3502015734e42a37c7d7fea9a3448, design 53d3502015734e42a37c7d7fea9a3448 |
| `labels_unique_request_id` | PASS | 0 repeated request_id in the labels |
| `journal_unique_request_id` | PASS | 0 repeated request_id in the journal |
| `join_without_losses` | PASS | 9000 labels, 0 without a journal row, 9000 joined |
| `one_request_per_user` | PASS | 0 users with more than one request |
| `user_matches_label` | PASS | 0 user mismatches |
| `config_matches_label` | PASS | label and journal configuration versions agree |
| `configuration_versions_unique` | PASS | each configuration version written once |
| `single_configuration` | PASS | configuration versions ['1'] |
| `configuration_matches_design` | PASS | salt, share, mode and both models (version, run, threshold) equal the design |
| `run_configuration` | PASS | summary config 1, summary by config {'1': 9000}, joined rows by config {'1': 9000} |
| `summary_counts_match_joined` | PASS | summary succeeded 9000, variants {'A': 4534, 'B': 4466}; joined 9000, variants {'A': 4534, 'B': 4466} |
| `design_fixed_before_traffic` | PASS | design fixed 2026-12-20T09:00:15+00:00, first request 2026-12-20T09:08:51.374000+00:00 |
| `variants_known` | PASS | variants ['A', 'B'] |
| `variant_model_versions` | PASS | 0 rows served by another model than the configured one |
| `routing_matches_salt` | PASS | 0 variants differ from the salted hash |
| `probabilities_valid` | PASS | 0 scores outside [0, 1] or missing |
| `classes_valid` | PASS | predictions are 0 or 1 |
| `classes_match_thresholds` | PASS | 0 classes disagree with score >= stored threshold |
| `labels_valid` | PASS | labels are 0 or 1 |
| `data_version_matches_design` | PASS | report 53d3502015734e42a37c7d7fea9a3448 |
| `whole_ab_sample` | PASS | 9000 users analysed, 9000 in the A/B split, 0 outside it |
| `independent_of_training_splits` | PASS | 0 users also in Reference or Current |
| `labels_match_split` | PASS | logged label equals the label of the published A/B split |
| `features_present_and_match_split` | PASS | 22 model features and SEX equal the published A/B rows |
| `model_a_trained_outside_ab` | PASS | trained on reference of split seed 42, A/B split seed 42 |
| `model_b_trained_outside_ab` | PASS | trained on current of split seed 42, A/B split seed 42 |

## 7. SRM и сопоставимость групп

SRM: chi-square goodness of fit, df = 1; наблюдаемо A 4 534, B 4 466; ожидаемо A 4500.0, B 4500.0; χ² = 0.5138, p = 0.4735 — PASS (p > 0,01).

Сопоставимость (методика Issue №6, α = 0.05 на тест без поправки, не является условием промоушена):

| Поле | A | B | Различие | Критерий | p | Итог |
|---|---|---|---|---|---|---|
| AGE | 35.52 ± 9.31 | 35.50 ± 9.19 | SMD -0.0027 | KS | 0.5510 | PASS |
| LIMIT_BAL | 167416.78 ± 129371.46 | 169059.56 ± 129806.17 | SMD +0.0127 | KS | 0.9187 | PASS |
| SEX = 2 | 0.6037 | 0.6003 | -0.33 п.п. | χ² | 0.7456 | PASS |
| default = 1 | 0.2234 | 0.2190 | -0.44 п.п. | χ² | 0.6123 | PASS |

## 8. Метрики A и B

| Группа | n | Дефолтов | F1 | ROC-AUC | Precision | Recall | Доля ошибок | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 4 534 | 1 013 | 0.5310 | 0.7715 | 0.5178 | 0.5449 | 0.2150 | 552 | 514 | 461 | 3007 |
| B | 4 466 | 978 | 0.5663 | 0.7898 | 0.5361 | 0.6002 | 0.2013 | 587 | 508 | 391 | 2980 |

Классы — сохранённые в журнале прогнозы моделей при их порогах из Registry; новые пороги не подбирались.

## 9. Абсолютные и относительные различия B − A

| Метрика | A | B | B − A | (B − A) / A |
|---|---|---|---|---|
| F1 | 0.5310 | 0.5663 | +0.0353 | +6.65 % |
| ROC-AUC | 0.7715 | 0.7898 | +0.0183 | +2.38 % |
| Precision | 0.5178 | 0.5361 | +0.0182 | +3.52 % |
| Recall | 0.5449 | 0.6002 | +0.0553 | +10.15 % |
| Доля ошибок | 0.2150 | 0.2013 | -0.0137 | -6.39 % |

## 10. Bootstrap

5000 повторений, `random_state` 42 (группа A) и 43 (группа B). Каждая группа ресэмплируется отдельно с возвращением; тройка «метка, вероятность, класс» пользователя не разрывается; сравнение непарное. Вырожденных повторений (2TP + FP + FN = 0): A 0, B 0; допустимо не более 1 %. Стандартная ошибка ΔF1 по bootstrap: 0.01882.

ROC-AUC (вторичная метрика) считается по вероятностям на тех же ресэмплах пользователей (те же индексы того же генератора), связки оценок учитываются как ½. Повтор без одного из классов не имеет ROC-AUC и считается вырожденным: A 0, B 0; допустимо не более 1 %. Стандартная ошибка ΔROC-AUC по bootstrap: 0.01238. Добавление ROC-AUC не меняет bootstrap-значения F1.

## 11. Доверительные интервалы и p-value

- ΔF1 = F1(B) − F1(A) = +0.0353.
- 95% percentile bootstrap CI: [-0.0020; +0.0713]. Процентильный интервал выбран, потому что при нескольких тысячах наблюдений в группе распределение разницы двух F1 близко к симметричному и интервал не требует предположения о нормальности.
- p-value (односторонний, H0: ΔF1 ≤ 0) = 0.0282. Нулевое распределение аппроксимировано центрированным bootstrap: p = (1 + #{Δ* − Δ̂ ≥ Δ̂}) / (B + 1).
- Доля положительных bootstrap-разниц 0.9682 — описательная величина, не p-value.
- ΔROC-AUC = ROC-AUC(B) − ROC-AUC(A) = +0.0183; 95% percentile bootstrap CI: [-0.0060; +0.0432]; p-value (двусторонний, H0: ΔROC-AUC = 0) = 0.1370, p = (1 + #{|Δ* − Δ̂| ≥ |Δ̂|}) / (B + 1). ROC-AUC — вторичная метрика: в правило входит только допуск ROC-AUC(B) ≥ ROC-AUC(A) − 0.01, а не значимость ΔROC-AUC. Интервал содержит 0: превосходство B по ROC-AUC не доказано.
- Отсутствие значимости не доказывает равенство моделей. Поправка на множественность не применяется: решение принимается по одной целевой метрике, остальные метрики — описательные.

## 12. Сравнение доли ошибок

| Группа | Ошибки | Верно | Доля ошибок |
|---|---|---|---|
| A | 975 | 3 559 | 0.2150 |
| B | 899 | 3 567 | 0.2013 |

Pearson chi-square, 2x2, no continuity correction, two-sided: χ² = 2.5775 (df = 1), p = 0.1084; z-тест двух долей: z = -1.6055, p = 0.1084. Разница долей B − A = -0.0137 (B has a lower error rate). Различие не значимо на уровне 0,05; это не доказывает равенство долей ошибок.

## 13. Графики bootstrap-распределений

![Bootstrap-распределения F1, ΔF1 и ΔROC-AUC](figures/bootstrap_distributions.png)

## 14. Графики сравнения метрик

![Метрики A и B](figures/metrics_comparison.png)

## 15. Условия промоушена

| № | Условие | Требование | Значение | Итог |
|---|---|---|---|---|
| 1 | `delta_f1_positive` | F1(B) - F1(A) > 0 | +0.035304 | PASS |
| 2 | `p_value_below_alpha` | one-sided p < 0.05 | 0.028194 | PASS |
| 3 | `ci_lower_above_zero` | lower bound of the 95 % CI > 0 | -0.002013 | FAIL |
| 4 | `auc_not_worse` | ROC-AUC(B) >= ROC-AUC(A) - 0.01 | B 0.789825 vs A 0.771489 | PASS |
| 5 | `srm_passed` | SRM p > 0.01 | 0.473508 | PASS |
| 6 | `sample_size_reached` | n >= 4169 in both groups | A 4534, B 4466 | PASS |

## 16. Решение

**Вывод: не переводить.** B is not promoted: failed ci_lower_above_zero.

Односторонний p-value (0.0282) меньше α, но нижняя граница двустороннего 95% CI (-0.0020) не выше нуля. Условие 3 строже условия 2 (соответствует одностороннему уровню 0,025), и правило требует обоих. Наблюдаемое улучшение F1 на +0.0353 не подтверждено с требуемой надёжностью; это не доказывает, что B не лучше A.

A остаётся в Production, B переводится в Archived (`archive_challenger`). Отрицательный или незначимый результат — допустимый итог эксперимента.

## 17. Фактическое состояние Registry

Решение применено ранее версией анализа с хешем результатов `4ac6d2a7fc7220317cc4d39af5fd2877545c05c3bbe6aad14dcb4743c37e0a2c` (run `af4dbd196b874a6187ac96c77ce4eb9c`). Настоящий отчёт — дополненная версия анализа того же дизайна и тех же данных (хеш `f9288c99787ff5687074d9aedf82f7d78fef06522cc18cb7d7823bf743e699ef`); F1, условия и решение совпадают. Исторический run и стадии не перезаписывались, повторное применение не выполнялось. Ниже — доказательства исторического применения.

Применение (`--apply`), фаза `before`; run MLflow `af4dbd196b874a6187ac96c77ce4eb9c` (эксперимент `credit-default-ab-analysis`, создан: да).

- Стадии: {'Production': [1], 'Staging': [], 'Archived': [2], 'None': []}; алиасы: {'champion': 1}; незавершённых операций: нет.
- Результат операции Registry: `{'version': 2, 'production': 1, 'changed': True}`.
- Причина в журнале стадий: «A/B ab-20261220-v1-v2: не переводить (reject); dF1 +0.0353, 95% CI [-0.0020, +0.0713], p 0.0282; failed: ci_lower_above_zero».
- Теги версий: `ab_*` на A и B (эксперимент, решение, n, F1, ROC-AUC, ΔF1, CI, p-value, SRM, хэши дизайна и результатов, ссылка на run). Теги quality gate не перезаписаны.
- Артефакт `ab_report.md` в run сохраняется до смены стадий (режим расчёта) и переход не удостоверяет; факт применения подтверждают история стадий, теги версий и `registry.json`.

## 18. Ограничения

- The A/B users were already sent to A v1 / B v2 in the Issue 6 router demonstrations with labels logged; model quality was not computed there. Re-sending the same 9 000 users is not a new sample of clients.
- Only the confirmatory run with this salt and one configuration is analysed. No interim analysis.
- Учебная эмуляция A/B-трафика: метки известны сразу, клиенты не реагируют на решения модели, нет новизны, сезонности и обратной связи.
- Дисперсия F1 для расчёта объёма взята с другой выборки (holdout Reference, 3 001 строка); реальная дисперсия на A/B-выборке может отличаться.
- MDE уточнён с 0.05 до 0.055 из-за фиксированного объёма данных до получения результатов. Мощность ниже 0.8 имеют эффекты меньше минимального обнаружимого при фактических n (раздел 5), а не любые эффекты меньше плановых 0.055.
- Модель B обучена на Current с эмулированным сдвигом `limit_shift` 0,35, а A/B-выборка не содержит этого сдвига: эксперимент сравнивает модели на исходном распределении.
- Мощность составного правила из шести условий не рассчитывалась.
- Решение применено к Registry изолированного тестового стенда (копия хранилища MLflow основного стенда); основной Registry не изменялся.
