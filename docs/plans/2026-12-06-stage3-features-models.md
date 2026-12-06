# Этап 3: признаки и выбор модели — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Без утечек построить признаки G0–G5, сравнить модели разных классов, подобрать гиперпараметры и выбрать итоговую модель. Результат оформить в `notebooks/03_features_models.ipynb` с журналом экспериментов.

**Architecture:** Логика лежит в пакете `src/cu_ml_project_w11/`: загрузка, сплит, признаки, модели, метрики, журнал экспериментов. Ноутбук только вызывает эти функции и показывает таблицы, графики и выводы. Каждый признак, построенный по истории, считается по календарным дням строго до даты рейса; это проверяют тесты в `tests/`.

**Tech Stack:** Python 3.13, uv, pandas, numpy, scikit-learn, lightgbm, catboost, optuna, pyarrow, pyyaml, joblib, pytest.

**Spec:** `docs/specs/2026-12-06-stage3-design.md`

## Global Constraints

- Таргет: `late = Arr_Delay > 15` (int8). Единица наблюдения — строка `US_flights_2023.csv`.
- Сплит по `FlightDate`: train `2023-01-01..2023-08-31`, val `2023-09-01..2023-10-31`, test `2023-11-01..2023-12-31`. Test не читаем ни в одном шаге этого плана.
- Окна проверки устойчивости: (train 01-01..05-31 → val 06-01..06-30), (train 01-01..07-31 → val 08-01..08-31).
- Запрещено подавать в `X`: `Dep_Delay`, `Dep_Delay_Tag`, `Dep_Delay_Type`, `Arr_Delay`, `Arr_Delay_Type`, `Delay_Carrier`, `Delay_Weather`, `Delay_NAS`, `Delay_Security`, `Delay_LastAircraft`, `Flight_Duration`, `late`. `DepTime_label` допускается только при `include_deptime=True`.
- Момент прогноза — конец дня D−1. По умолчанию история использует `lag_days=1`, проверка устойчивости — `lag_days=2`. Погода по умолчанию берётся за день D (`weather_lag=0`), вариант для эксперимента — `weather_lag=1`.
- Всё, что «обучается» на данных (нормы, средние по маршрутам, пороги IQR, IsolationForest, энкодеры), считается только на train-части.
- Метрики: ROC-AUC (основная), PR-AUC, log-loss, Brier. Модели обучаются на естественном распределении классов.
- Пути импортируются из `cu_ml_project_w11.paths`. Данные и модели в git не попадают.
- Работаем в ветке `feature/stage3` от `develop`.

## Review Focus

1. Дни без рейсов по ключу: окно «7 дней» должно означать 7 календарных дней, а не 7 строк. Иначе у редкого борта в окно попадут рейсы за несколько месяцев. → `test_history_uses_calendar_days` (Task 3).
2. Ключ без истории (новый борт или маршрут в val): признак берётся из prior, без NaN-взрывов и без ошибок. → `test_history_unseen_key_gets_prior` (Task 3).
3. Если считать загруженность по выполненным рейсам, утекает факт отмен дня D. Отменённые рейсы есть в расписании, их нужно учитывать в счётчиках. → `test_congestion_counts_cancelled` (Task 4).
4. Категории в val, которых не было в train: коды категорий должны совпадать между сплитами, иначе LightGBM молча перепутает уровни. → `test_categories_consistent_across_splits` (Task 5).
5. Случайное обращение к test-части: функция сплита без явного флага должна падать. → `test_get_split_refuses_test` (Task 1).

---

### Task 1: Зависимости, загрузка данных, сплит

**Files:**
- Modify: `pyproject.toml` (deps: `lightgbm`, `catboost`, `optuna`, `pyarrow`, `pyyaml`, `joblib`; dev: `pytest`)
- Create: `src/cu_ml_project_w11/data/load.py`, `src/cu_ml_project_w11/data/split.py`, `src/cu_ml_project_w11/data/schema.py`
- Test: `tests/test_split.py`, `tests/conftest.py` (синтетические фикстуры)

**Interfaces:**
- Produces:
  - `load_flights(raw_dir: Path = RAW_DIR, cache_dir: Path = INTERIM_DIR) -> pd.DataFrame`: кэш `flights_2023.parquet`. `FlightDate` в формате datetime64, строковые колонки как `category`, добавлен `late: int8`, строки отсортированы по `FlightDate`, `RangeIndex`.
  - `load_cancelled(...) -> pd.DataFrame`: те же колонки плюс `Cancelled`, `Diverted`.
  - `load_weather(...) -> pd.DataFrame`: колонки `airport_id, time, tavg, tmin, tmax, prcp, snow, wdir, wspd, pres`.
  - `load_airports(...) -> pd.DataFrame`.
  - `schema.FORBIDDEN_COLUMNS: frozenset[str]`, `schema.assert_no_forbidden(X: pd.DataFrame, allow: Iterable[str] = ()) -> None` (при нарушении бросает `ValueError` со списком колонок).
  - `split.SPLITS: dict[str, tuple[str, str]]`, `split.ROLLING_FOLDS: list[tuple[str, str, str, str]]` — значения из Global Constraints.
  - `split.assign_split(dates: pd.Series) -> pd.Series` (возвращает `"train"|"val"|"test"`).
  - `split.get_split(df, name, date_col="FlightDate", allow_test=False) -> pd.DataFrame`.

- [ ] **Step 1: Добавить зависимости и выполнить `uv sync`.** Проверка: `uv run python -c "import lightgbm, catboost, optuna, pyarrow"` выполняется без ошибок.
- [ ] **Step 2: Написать падающие тесты** в `tests/test_split.py`:
  - `test_assign_split_boundaries`: `2023-08-31→train`, `2023-09-01→val`, `2023-10-31→val`, `2023-11-01→test`.
  - `test_splits_do_not_overlap_and_cover_2023`: каждая дата 2023 года относится ровно к одному сплиту.
  - `test_get_split_refuses_test`: `get_split(df, "test")` → `pytest.raises(PermissionError)`; с `allow_test=True` возвращает строки ноября–декабря.
  - `test_assert_no_forbidden`: `DataFrame` с `Dep_Delay` → `ValueError`; `DepTime_label` проходит только с `allow=["DepTime_label"]`.
- [ ] **Step 3: Запустить `uv run pytest tests/test_split.py -v`**: ожидается FAIL (ImportError).
- [ ] **Step 4: Реализовать `schema.py`, `split.py`, `load.py`.** В `load.py` при первом вызове читается CSV, результат пишется в parquet, дальше читается кэш.
- [ ] **Step 5: Запустить тесты**: ожидается PASS. Ручная проверка: `uv run python -c "from cu_ml_project_w11.data.load import load_flights; print(load_flights().shape)"` → `(6743404, 25)`.
- [ ] **Step 6: Commit** `feat(data): loading, time split, forbidden-column guard`.

### Task 2: Метрики и журнал экспериментов

**Files:**
- Create: `src/cu_ml_project_w11/evaluation/metrics.py`, `src/cu_ml_project_w11/evaluation/log.py`
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Produces:
  - `evaluate(y_true, proba) -> dict[str, float]`, ключи `roc_auc, pr_auc, logloss, brier`.
  - `log_experiment(name: str, step: str, model: str, features: list[str], params: dict, metrics: dict, notes: str = "", path: Path = EXPERIMENTS_DIR / "stage3_experiments.csv") -> None`: дописывает строку в журнал. Колонки: `timestamp, name, step, model, n_features, features, params (json), roc_auc, pr_auc, logloss, brier, notes`. Создаёт файл с заголовком, если его ещё нет.
  - `read_log(path=...) -> pd.DataFrame`.

- [ ] **Step 1: Падающие тесты:**
  - `test_evaluate_perfect`: `evaluate([0,1,0,1],[0.1,0.9,0.2,0.8])["roc_auc"] == 1.0`.
  - `test_log_appends_rows(tmp_path)`: после двух вызовов в `read_log` 2 строки, `params` восстанавливается через `json.loads`.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Commit** `feat(evaluation): metrics and experiment log`.

### Task 3: Исторические признаки (G3) — критичная по утечкам часть

**Files:**
- Create: `src/cu_ml_project_w11/features/history.py`
- Test: `tests/test_history.py`

**Interfaces:**
- Consumes: `load_flights`, `load_cancelled` (Task 1).
- Produces:
  - `HISTORY_KEYS: dict[str, list[str]] = {"dep": ["Dep_Airport"], "arr": ["Arr_Airport"], "airline": ["Airline"], "route": ["Dep_Airport","Arr_Airport"], "tail": ["Tail_Number"], "airline_dep": ["Airline","Dep_Airport"]}`.
  - `daily_stats(flights: pd.DataFrame, keys: list[str], cancelled: pd.DataFrame | None = None) -> pd.DataFrame`: одна строка на `(keys, FlightDate)`. Колонки: `n, n_late, sum_arr_delay, min_weather, min_nas, min_carrier, min_last_aircraft, min_total, n_cancelled`.
  - `history_features(flights, keys, prefix: str, windows=(1, 7, 28), lag_days: int = 1, prior: float = 0.2, m: float = 20.0, cancelled=None) -> pd.DataFrame`: индекс совпадает с `flights.index`. Колонки для каждого окна `w`: `{prefix}_late_rate_{w}d` (сглаженная доля `(n_late + m*prior) / (n + m)`), `{prefix}_n_{w}d`, `{prefix}_mean_delay_{w}d` (NaN, если `n=0`). Для `w=28` дополнительно `{prefix}_weather_share_28d`, `{prefix}_nas_share_28d` (доли минут) и `{prefix}_cancel_rate_28d`.
  - `prior` передаётся снаружи: доля `late` по train-части.
- Алгоритм: дневная таблица по ключу → таблица по полному календарю дат (пустые дни заполняются нулями) → `rolling(w).sum()` по календарным дням → `shift(lag_days)` → merge обратно на рейсы по `(keys, FlightDate)`.

- [ ] **Step 1: Падающие тесты** (синтетические рейсы с 2–3 ключами за 40 дней):
  - `test_history_no_leak_same_day`: если перевернуть `late` у всех рейсов дня D и позже, признаки для рейсов дня D не меняются (`lag_days=1`).
  - `test_history_lag2_ignores_previous_day`: при `lag_days=2` изменение `late` в день D−1 не меняет признаки дня D.
  - `test_history_uses_calendar_days`: у ключа рейсы только 1 и 20 числа; для рейса 20 числа `{p}_n_7d == 0`, `{p}_n_28d == 1`.
  - `test_history_unseen_key_gets_prior`: для ключа без прошлых дней `late_rate == prior`, `n == 0`, NaN нет.
  - `test_history_values`: на ручном примере (дни 1–3, известные `n` и `n_late`) `late_rate_1d` дня 3 равен `(n_late_d2 + m*prior)/(n_d2 + m)`.
  - `test_cancel_rate_uses_cancelled`: отмены дня D−1 повышают `cancel_rate_28d` дня D.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Проверка на полных данных:** `history_features(flights, ["Tail_Number"], "tail")` укладывается примерно в 2 минуты и примерно в 4 ГБ памяти. Если нет, переделать на групповые numpy-операции.
- [ ] **Step 6: Commit** `feat(features): leak-safe history aggregates`.

### Task 4: Календарь (G1), загруженность (G2), маршрут и гео (G5), погода (G4)

**Files:**
- Create: `src/cu_ml_project_w11/features/calendar.py`, `congestion.py`, `route.py`, `weather.py`
- Test: `tests/test_features_basic.py`

**Interfaces:**
- Consumes: Task 1.
- Produces (каждая функция возвращает DataFrame с индексом `flights.index`):
  - `calendar_features(dates: pd.Series) -> DataFrame`: `month, dow, doy, week, is_holiday, days_to_holiday, days_from_holiday` (праздники из `pandas.tseries.holiday.USFederalHolidayCalendar`, диапазон 2022-12-01..2024-01-31; расстояние ограничено 30).
  - `congestion_features(flights, cancelled, train_mask: pd.Series) -> DataFrame`: `dep_n_day, arr_n_day, airline_dep_n_day, tail_legs_day, dep_load_ratio, arr_load_ratio`. `*_load_ratio` — отношение к средней дневной загрузке аэропорта на train. Счётчики включают отменённые и перенаправленные рейсы.
  - `route_features(flights, airports, train_mask) -> DataFrame`: `dep_lat, dep_lon, arr_lat, arr_lon, distance_km` (haversine), `route_mean_duration`. Последний признак — среднее `Flight_Duration` по `(Dep_Airport, Arr_Airport)` на train; если маршрута в train нет — среднее по `Distance_type` на train.
  - `weather_features(flights, weather, train_mask, lag_days: int = 0) -> DataFrame`: для префиксов `dep_` и `arr_` колонки `tavg, tmin, tmax, prcp, snow, wspd, pres, wdir`, флаги `is_snow (snow>0), is_heavy_rain (prcp>10), is_strong_wind (wspd>30)`, `tavg_anom` (отклонение от средней `tavg` для пары аэропорт × месяц на train). При `lag_days=1` берётся погода дня D−1; для 1 января 2023 значения NaN.

- [ ] **Step 1: Падающие тесты:**
  - `test_calendar_thanksgiving`: для `2023-11-23` `is_holiday == 1`; для `2023-11-22` `days_to_holiday == 1`.
  - `test_congestion_counts_cancelled`: 3 выполненных рейса и 2 отменённых из одного аэропорта в один день → `dep_n_day == 5`.
  - `test_route_mean_duration_train_only`: если поменять `Flight_Duration` у рейсов вне `train_mask`, `route_mean_duration` не меняется.
  - `test_distance_known_pair`: JFK→LAX `distance_km` в диапазоне 3970–3990.
  - `test_weather_lag`: при `lag_days=1` `dep_tavg` рейса дня D равен `tavg` аэропорта в день D−1.
  - `test_weather_anom_train_only`: изменение погоды в val-датах не меняет нормы, а значит и `tavg_anom` train-рейсов.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Commit** `feat(features): calendar, congestion, route, weather`.

### Task 5: Сборка матрицы признаков (G0–G5)

**Files:**
- Create: `src/cu_ml_project_w11/features/build.py`
- Test: `tests/test_build.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 4.
- Produces:
  - `G0_CAT = ["Airline","Dep_Airport","Arr_Airport","route","Manufacturer","Model","Distance_type"]`, `G0_NUM = ["Aicraft_age","Day_Of_Week"]`. `route` = `Dep_Airport + "-" + Arr_Airport`. `Tail_Number` как категория не используется.
  - `build_feature_matrix(groups: Sequence[str] = ("G0","G1","G2","G3","G4","G5"), *, history_lag: int = 1, weather_lag: int = 0, include_deptime: bool = False, flights: pd.DataFrame | None = None, cache: bool = True) -> FeatureSet`.
  - `@dataclass FeatureSet: X: pd.DataFrame; y: pd.Series; split: pd.Series; dates: pd.Series; cat_cols: list[str]; num_cols: list[str]`.
  - Числовые колонки хранятся как `float32`. Категории получают единый набор уровней по всей таблице до разбиения. Кэш пишется в `PROCESSED_DIR/features_h{history_lag}_w{weather_lag}.parquet` (полный набор групп; нужные колонки выбираются по группам).
  - В конце `build_feature_matrix` вызывается `assert_no_forbidden(X, allow=["DepTime_label"] if include_deptime else [])`.
  - `columns_of(group: str) -> list[str]`: колонки группы (нужно для ablation).

- [ ] **Step 1: Падающие тесты** (на синтетических `flights`, переданных аргументом, `cache=False`):
  - `test_build_no_forbidden_columns`: в `X` нет колонок из `FORBIDDEN_COLUMNS` и нет `DepTime_label`.
  - `test_build_deptime_optional`: при `include_deptime=True` колонка `DepTime_label` есть.
  - `test_build_rows_aligned`: `len(X) == len(flights)`, `y` совпадает с `flights.late`.
  - `test_categories_consistent_across_splits`: `X.loc[split=="train","Airline"].cat.categories` совпадает с тем же для val.
  - `test_groups_select_columns`: в `build_feature_matrix(["G0"])` нет колонок G3/G4.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Полная сборка:** `build_feature_matrix()` на реальных данных. Записать время и размер в памяти, ориентир ≤ 4 ГБ.
- [ ] **Step 6: Commit** `feat(features): feature matrix builder`.

### Task 6: Зоопарк моделей и обучение

**Files:**
- Create: `src/cu_ml_project_w11/models/zoo.py`, `src/cu_ml_project_w11/models/train.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: `FeatureSet` (Task 5), `evaluate` (Task 2).
- Produces:
  - `MODEL_NAMES = ("logreg", "rf", "hgb", "lgbm", "catboost")`.
  - `make_model(name: str, cat_cols: list[str], num_cols: list[str], params: dict | None = None, seed: int = 42)` → объект с `fit(X, y)` и `predict_proba(X)`. Предобработка внутри пайплайна, поэтому обучается только на train:
    - `logreg`: `TargetEncoder` для категорий с более чем 30 уровнями, `OneHotEncoder` для остальных, `SimpleImputer(median) + StandardScaler` для чисел;
    - `rf` и `hgb`: `TargetEncoder` или `OrdinalEncoder` плюс imputer;
    - `lgbm`: нативные категории;
    - `catboost`: `cat_features`, категории переводятся в строки.
  - `fit_eval(name, fs: FeatureSet, features: list[str] | None = None, params=None, train_sample: int | None = None, seed=42) -> tuple[model, dict]`: обучение на `split=="train"` (стратифицированная подвыборка, если задан `train_sample`), оценка на **полном** `split=="val"`. Для `lgbm` и `catboost` early stopping идёт на отдельных 10% train по последним датам, а не на val.
  - `save_model(model, name) -> Path` (joblib в `MODELS_DIR`).

- [ ] **Step 1: Падающий тест** `test_all_models_learn_signal`: синтетический `FeatureSet` на 5000 строк, в котором таргет зависит от одного числового и одного категориального признака. Для каждого имени из `MODEL_NAMES` `fit_eval(...)[1]["roc_auc"] > 0.7`.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Commit** `feat(models): model zoo and fit/eval`.

### Task 7: Аномалии (долг этапа 2)

**Files:**
- Create: `src/cu_ml_project_w11/evaluation/anomalies.py`
- Test: `tests/test_anomalies.py`

**Interfaces:**
- Consumes: Tasks 1, 3 (`daily_stats`).
- Produces:
  - `airport_day_panel(flights, weather) -> pd.DataFrame`: пара аэропорт × день с колонками `n_flights, avg_arr, w_sum, c_sum, tavg, prcp, snow, wspd`, как в этапе 2.
  - `detect_anomalies(panel, train_mask_panel, method: Literal["iqr", "iforest"], contamination: float = 0.05, seed=42) -> pd.Series[bool]`: пороги IQR и IsolationForest обучаются только на строках train.
  - `anomaly_flag_feature(flights, anomalies: pd.Series, lag_days: int = 1) -> pd.Series`: флаг «аэропорт вылета был аномальным в день D−lag».

- [ ] **Step 1: Падающие тесты:**
  - `test_iqr_thresholds_train_only`: экстремальные значения в val не сдвигают пороги, и train-строка остаётся неаномальной.
  - `test_anomaly_flag_is_lagged`: аномалия в день D даёт флаг у рейсов дня D+1 и не даёт у рейсов дня D.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Commit** `feat(evaluation): anomaly detection for experiments`.

### Task 8: Подбор гиперпараметров и проверка устойчивости

**Files:**
- Create: `src/cu_ml_project_w11/models/tune.py`
- Test: `tests/test_tune.py`

**Interfaces:**
- Consumes: `make_model`, `fit_eval`, `FeatureSet`, `ROLLING_FOLDS`.
- Produces:
  - `tune(name: Literal["lgbm","catboost"], fs: FeatureSet, features: list[str], n_trials: int, train_sample: int | None, seed=42, storage: str | None = None) -> optuna.Study`. Цель — val ROC-AUC. Пространство поиска выбирает исполнитель; в нём должны быть `scale_pos_weight` / `auto_class_weights`, глубина или число листьев, learning rate, регуляризация.
  - `save_params(name, params, metrics) -> Path`: пишет `configs/tuned_{name}.yaml`.
  - `rolling_check(name, fs, features, params, folds=ROLLING_FOLDS, train_sample=None) -> list[float]`: AUC на каждом окне. Окна берутся по `fs.dates`, test-даты в них не попадают.

- [ ] **Step 1: Падающие тесты:**
  - `test_tune_smoke`: `tune("lgbm", synthetic_fs, n_trials=3, ...)` → в `study.trials` 3 элемента, `0.5 < study.best_value <= 1`.
  - `test_rolling_check_never_touches_test`: синтетика с датами ноября и декабря; монкипатч `fit_eval` фиксирует даты, на которых шло обучение и оценка, и среди них нет дат ≥ 2023-11-01.
- [ ] **Step 2: Запустить**: FAIL. **Step 3: Реализовать. Step 4: Запустить**: PASS.
- [ ] **Step 5: Commit** `feat(models): optuna tuning and rolling-window check`.

### Task 9: Ноутбук `03_features_models.ipynb`

**Files:**
- Create: `notebooks/03_features_models.ipynb`, `configs/best_model.yaml`
- Output: `reports/experiments/stage3_experiments.csv`, `reports/figures/stage3_*.png`, `models/best_model.joblib`

**Interfaces:**
- Consumes: всё выше. Каждый эксперимент записывается через `log_experiment` с `step` из списка `baseline | anomalies | groups | models | tuning | selection | checks | final`.

Разделы ноутбука идут в порядке §9 спеки. Ниже указано, что должно быть в каждом.

- [ ] **Step 1: Постановка.** Markdown: момент прогноза, сплит с числом строк в каждой части, запрещённые колонки и причины (с цифрами из спеки по `Flight_Duration`).
- [ ] **Step 2: Baseline (исправление этапа 2).** `logreg` на признаках baseline этапа 2: `Day_Of_Week, Airline, Distance_type, Manufacturer, Aicraft_age` плюс `route_mean_duration` вместо `Flight_Duration`. Вторая строка — тот же набор плюс погода аэропорта вылета. Обе модели на естественном балансе; в журнал попадают 2 строки.
- [ ] **Step 3: Аномалии.** Модель `lgbm` на G0+G3 в трёх вариантах: (а) все данные; (б) train без аномальных пар аэропорт × день (IsolationForest и отдельно IQR); (в) + `anomaly_flag_feature`. Все варианты оцениваются на одном val. Вывод в markdown.
- [ ] **Step 4: Признаки по группам.** 2–3 графика «признак → доля опозданий» (например, `dep_late_rate_7d` по децилям, `dep_snow`, `days_to_holiday`).
- [ ] **Step 5: Пошаговое добавление групп** на `lgbm` с дефолтными параметрами: G0 → +G1 → +G2 → +G3 → +G4 → +G5. Таблица «группа → val AUC → Δ».
- [ ] **Step 6: Сравнение классов моделей** на полном наборе признаков. `logreg`, `rf`, `hgb` обучаются на подвыборке 1 млн, `lgbm` и `catboost` — на полном train и, для честного сравнения, ещё на той же подвыборке 1 млн. Val одинаковый у всех.
- [ ] **Step 7: Подбор гиперпараметров.** `tune` для `lgbm` и `catboost`: тюнинг на подвыборке 1–2 млн, примерно 60 trials. Затем refit лучшего конфига на полном train. Показать историю Optuna и важность параметров. Для топ-2 запустить `rolling_check`.
- [ ] **Step 8: Отбор признаков.** Ablation «минус группа» от лучшей модели. `sklearn.inspection.permutation_importance` (scoring `roc_auc`) на подвыборке val в 300 тыс. строк. Удалить признаки с важностью ≤ 0, переобучить и проверить, что AUC не упал больше чем на 0.001.
- [ ] **Step 9: Проверки.** Финальная модель (а) с `include_deptime=True` (Δ AUC трактуется как возможная утечка), (б) с `weather_lag=1`, (в) с `history_lag=2`.
- [ ] **Step 10: Итог.** Сводная таблица из `read_log()` против baseline. Выбор модели по правилу спеки: лучший val AUC при сопоставимой устойчивости; при разнице меньше 0.005 берётся более простая. Записать `configs/best_model.yaml` (модель, признаки, параметры, val-метрики) и вызвать `save_model`. Подобрать порог по максимуму F1 на val и привести precision, recall и F1.
- [ ] **Step 11: Выводы.** Что помогло, что нет и почему, что переходит на этап 4.
- [ ] **Step 12: Прогон с нуля:** `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_features_models.ipynb` без ошибок. Записать время прогона в README.
- [ ] **Step 13: Commit** `feat(notebook): stage 3 experiments and model selection`.

### Task 10: Исправления EDA и README

**Files:**
- Modify: `notebooks/EDA_Airport_delay.ipynb`, `README.md`

- [ ] **Step 1: EDA.** После раздела 3.1 добавить ячейку с проверкой `Flight_Duration`: std внутри маршрута × авиакомпании и корреляция с `Arr_Delay − Dep_Delay`. Вывод: это фактическая длительность, и в модели она не идёт. Добавить markdown-пометку про `DepTime_label`. В выводах baseline указать, что погода тогда в модель не попала и baseline пересобран на этапе 3.
- [ ] **Step 2: README.**
  - Тест — ноябрь–декабрь 2023, январь 2024 используется для проверки сдвига.
  - Момент прогноза — конец дня D−1.
  - Добавить ноутбук `03_features_models.ipynb` в список с временем прогона и командой `uv run pytest`.
  - В разделе «Результаты» — val AUC baseline и итоговой модели.
  - В «Вклад участников» оставить колонку «Кто» для заполнения командой.
- [ ] **Step 3: Перезапустить EDA-ноутбук** через nbconvert: проходит без ошибок.
- [ ] **Step 4: Commit** `docs: fix EDA notes and README for stage 3`.
