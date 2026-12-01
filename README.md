# Avito Recommendation Ranking — V4.6

Полный экспериментальный проект для соревнования **«Ранжирование рекомендаций Авито | Avito ML Cup 2026»**. Целевая платформа — Kaggle Notebook с GPU T4 × 2, примерно 29 GB системной RAM и 4 CPU cores.

> **Статус и ограничения.** В проект включены этапы V4.0–V4.6: позиционно-осознанная модель, расширенные признаки истории, выборка Train 3–5%, сравнение пяти CatBoost ranking objectives, XGBoost LambdaMART, две Transformer-архитектуры и holdout-калибровка ансамбля. Код прошёл `compileall` и 34 автоматических теста на синтетических данных/CPU smoke-tests. Полный запуск на закрытом здесь наборе Parquet и Kaggle T4 × 2 не выполнялся. Поэтому этот архив — воспроизводимый экспериментальный pipeline, а не подтверждённый top-1 сабмит; конкретную метрику и отсутствие всех runtime-ошибок можно подтвердить только на реальном Kaggle runtime.

## 1. Постановка задачи

Каждая рекомендательная лента задаётся `feed_id`. В ней находится набор объявлений-кандидатов (`item_id`). Для каждого кандидата модель выдаёт вещественную оценку `score`. Кандидаты сортируются по убыванию `score` **внутри одной ленты**.

Целевая метка:

- `target = 1` — в обратной связи зафиксировано хотя бы одно целевое действие;
- `target = 0` — целевого действия не зафиксировано.

Основная метрика соревнования — средняя по лентам **NDCG@30**. Вклад положительных примеров уменьшается с позицией:

\[
DCG@30 = \sum_{i=1}^{30}\frac{target_i}{\log_2(i+1)},\qquad
NDCG@30 = \frac{DCG@30}{IDCG@30}.
\]

В официальной проверке при одинаковом `score` отрицательные примеры располагаются перед положительными. Наша функция `avito_rank.metrics.ndcg_at_30` учитывает этот tie-break и усредняет NDCG по `feed_id`, а не по отдельным строкам. Поэтому большая лента не получает больший вес только из-за количества кандидатов.

Официальное описание, данные и baseline: [страница данных соревнования на ODS](https://ods.ai/competitions/avitotechrecsys2026/dataset), [описание соревнования](https://ods.ai/competitions/avitotechrecsys2026).

## 2. Данные и важные особенности

В исходном архиве `competition/` находятся:

```text
competition/
├── readme.md
├── sample_submission.parquet
├── train/
│   ├── impressions/part-*.parquet
│   └── item_embeddings/
│       ├── data.memmap
│       └── data.meta
├── val/
│   ├── impressions/part-*.parquet
│   └── item_embeddings/...
└── test/
    ├── impressions/part-*.parquet
    └── item_embeddings/...
```

В стандартной поставке соревнования — 512 Train, 64 Val и 64 Test Parquet-part. Реальное наличие файлов проверяется Notebook при старте.

Основные поля одной ленты:

| Поле | Смысл |
|---|---|
| `feed_id` | Идентификатор ленты, одновременно group/query ID для ранжирования |
| `timestamp` | Unix-время создания ленты в секундах |
| `user_id` | Обезличенный ID пользователя |
| `item_id` | Массив ID кандидатов |
| `category_id` | Массив категорий кандидатов |
| `f1`–`f5` | Пять нормализованных числовых признаков кандидата |
| `pos` | Исходная позиция кандидата; доступна только в Train и может содержать пропуски |
| `target` | Бинарная метка; доступна в Train и Val, но не является признаком модели |
| `user_embedding` | Вектор пользователя размерности 128 |
| `item_id__embedding_idx` | Индекс embedding строки кандидата в memmap соответствующего split |
| `history__item_id` | До 256 ID объявлений из истории пользователя |
| `history__category_id` | Категории событий истории |
| `history__event_type` | Категориальный код типа события |
| `history__event_source` | Категориальный код источника события |
| `history__item_id__embedding_idx` | Индексы embedding-векторов событий истории |

### 2.1. Эмбеддинги

У каждого split своя матрица `item_embeddings/data.memmap` типа `int8` и собственный `data.meta` с `dtype`, `shape`, `order`. Форма матрицы — `(N, 128)`.

Индексы embedding **не следует переносить между Train, Val и Test**: один и тот же `item_id` в разных split может иметь разные индексы. `-1` обозначает отсутствующий embedding. Перед скалярными произведениями, нормами и cosine similarity вектор переводится в `float32`; это предотвращает переполнение `int8`.

История упорядочена от новых событий к старым. Все `history__*` массивы синхронизированы: элементы с одинаковым индексом относятся к одному событию. Длина `H` может быть от 0 до 256.

### 2.2. Почему `pos` не используется напрямую на Val/Test

По правилам соревнования Val и Test перемешаны до показа, исходные позиции там отсутствуют. Простое использование `pos` как обычного входного признака невозможно: такого поля нет на inference. В V4.0 поэтому добавлен отдельный эксперимент с marginalization (см. раздел 5).

### 2.3. Почему Test нельзя «увеличить» для обучения

У Test нет доступного `target`. Увеличение числа Test-строк не добавляет обучающего сигнала. Pipeline обрабатывает **все** тестовые ленты и все их пары из `sample_submission.parquet`, а долю обучения увеличивает только за счёт Train.

## 3. Архитектура V4.6 целиком

```text
Исходные Parquet + split-local item embeddings
                 │
                 ▼
        Потоковый Feature Engineering
                 │
        ┌────────┴─────────┐
        │                  │
        ▼                  ▼
  Train 3–5%           Val 100%
  whole parts          all parts
        │                  │
        └────────┬─────────┘
                 ▼
      Validation feed split 60/20/20
      fit / blend-calibration / holdout
                 │
      ┌──────────┼───────────────────────┐
      │          │                       │
      ▼          ▼                       ▼
   CatBoost   XGBoost                 Transformers
   5 losses   LambdaMART              2 architectures
   + pos      rank:ndcg               pairwise list loss
   + classifier
      │          │                       │
      └──────────┼───────────────────────┘
                 ▼
      Per-feed rank-percentile blending
      weights from calibration partition
                 │
                 ▼
       Untouched holdout evaluation
                 │
                 ▼
          Selected model refit
                 │
                 ▼
          Full Test prediction
                 │
                 ▼
        Parquet + pair/schema validation
```

Проект сохраняет табличную основу V4.0–V4.2 и добавляет V4.3–V4.6. Модели запускаются последовательно, чтобы не держать одновременно несколько полных train pools и GPU-моделей.

## 4. Структура проекта и назначение файлов

```text
avito_kaggle_solution_v46/
├── README_RU.md
├── VERSION.txt
├── requirements.txt
├── pyproject.toml
├── run_v46.py
├── kaggle_notebook_v46.ipynb
├── avito_rank/
│   ├── __init__.py
│   ├── features.py
│   ├── metrics.py
│   ├── scoring.py
│   ├── train.py
│   ├── predict.py
│   ├── neural_v46.py
│   └── v46_pipeline.py
└── tests/
    ├── test_catboost_smoke.py
    ├── test_core.py
    ├── test_position_and_sampling.py
    ├── test_rank_blend.py
    ├── test_rowgroup_streaming.py
    ├── test_training_orchestration.py
    ├── test_v46_experiments.py
    └── test_xgboost_smoke.py
```

| Файл | Назначение |
|---|---|
| `run_v46.py` | Главный CLI V4.6: проверка путей/GPU и запуск всего pipeline |
| `kaggle_notebook_v46.ipynb` | Kaggle Notebook: поиск Dataset, проверка GPU, зависимости, запуск и ссылки на результаты |
| `avito_rank/features.py` | Чтение Parquet, Train part sampling, embeddings memmap, V4 tabular/history/position features, потоковый Test feature extraction |
| `avito_rank/metrics.py` | NDCG@30, группировка по лентам, tie-break, проверки групп и fingerprint пар |
| `avito_rank/scoring.py` | Обычный inference и position marginalization для CatBoost |
| `avito_rank/train.py` | Загрузка feature cache и общие утилиты обучения |
| `avito_rank/predict.py` | Общие предиктивные утилиты предыдущей табличной версии |
| `avito_rank/neural_v46.py` | Компактный Transformer sidecar cache, PyTorch Dataset, обе Transformer-модели, listwise/pairwise training и inference |
| `avito_rank/v46_pipeline.py` | Сравнение CatBoost objectives, XGBoost, Transformers, holdout calibration, refit, Test inference и финальный сабмит |
| `tests/` | Unit/integration tests на синтетических данных и CPU smoke-tests |

Главная точка входа для этой версии — **`run_v46.py`**. Старый `run.py` от предыдущей версии в архив V4.6 не включён, чтобы не путать команды запуска.

## 5. V4.0 — Position Bias Correction

Цель эксперимента — проверить, помогает ли использование исходной позиции из Train, когда в Val/Test position отсутствует.

### 5.1. Признак

В Train для валидных `pos` строится относительная позиция:

\[
pos_{rel}=\operatorname{clip}\left(\frac{pos}{\max(\max(pos), M-1, 1)},0,1\right),
\]

где `M` — число кандидатов в ленте. Отсутствующая позиция получает нейтральное значение `0.5`. Нельзя заменять отсутствующую позицию индексом в массиве кандидатов: порядок Val/Test перемешан и не несёт исходной позиции.

### 5.2. Отдельная модель

Обучается отдельный GPU CatBoost YetiRank с `position_percentile` в признаках. Он не смешивается с обычными ranking objectives до оценки на Val.

Поскольку Val/Test не имеют реальной позиции, для каждого кандидата модель вызывается с несколькими синтетическими позициями — по умолчанию с 8 midpoint bins:

\[
p_k=\frac{k+0.5}{K},\qquad
score(x)=\frac{1}{K}\sum_{k=0}^{K-1} f(x,p_k),\quad K=8.
\]

Это численная marginalization по равномерной сетке возможных позиций. Это **экспериментальная коррекция**, а не доказательство причинного устранения position bias. Если в Train слишком мало информативных `pos`, модель пропускается.

Позиционная модель намеренно не переобучается на Val: в Val нет истинных `pos`. При финальном refit она остаётся обученной на Train, а остальные выбранные табличные модели могут быть переобучены на Train+Val.

## 6. V4.1 — Advanced User History

V3.1 сжимала историю до небольшого числа агрегатов. V4 добавляет candidate-to-history matching: сходство конкретного кандидата со всей историей пользователя.

Пусть `E_c` — матрица embedding-кандидатов одной ленты формы `(M, 128)`, а `E_h` — матрица валидных embedding событий истории формы `(H, 128)`. После нормализации:

\[
S = E_c E_h^T,\quad S\in\mathbb{R}^{M\times H}.
\]

Матрица вычисляется **для одной ленты за раз**, а не для всего датасета. Это позволяет учитывать максимум/среднее/top-k сходство без гигантского трёхмерного тензора `(M,H,128)`.

### 6.1. Candidate-history features

В `features.py` добавлены, в частности:

- max, mean, top-5, top-10 и recency-weighted similarity по всей истории;
- similarity для последних 10, 30, 64, 128 и 256 событий;
- отдельные similarity статистики для совпадающей категории;
- сходство с событиями наиболее частого и последнего `event_type`;
- сходство с событиями наиболее частого и последнего `event_source`;
- доля событий совпадающей категории по верхнему типу/источнику;
- количество и recency-weighted количество совпадающих категорий;
- возраст последнего совпадения категории и объявления;
- доли самых частых типов/источников в коротких окнах истории.

Полный список — константа `NUMERIC_FEATURES` в `avito_rank/features.py`. Текущая схема содержит **111 числовых признаков** (110 без `position_percentile`) и три категориальных признака (`user_id`, `item_id`, `category_id`).

### 6.2. Категориальные события

`event_type`, `event_source` и `category_id` трактуются как категориальные коды, а не как непрерывные величины с числовым порядком. Для нейросетевого embedding используется ограниченное hash-bucket пространство; оно может создавать коллизии, поэтому это компактное категориальное представление, а не точный исходный ID.

### 6.3. History ablation

Для контроля обучается дополнительная CatBoost YetiRank-модель на legacy feature set V3.1. Её качество сравнивается с моделью на V4 history features на тех же выбранных Train/Val split. Это позволяет оценить реальный вклад расширенной истории, а не приписывать улучшение только увеличению данных.

## 7. V4.2 — More Training Data и memory-aware I/O

### 7.1. Почему sampling сделан по Parquet-part

В Train 512 крупных Parquet-файлов. Код определяет временной ключ каждого файла и выбирает целые файлы, распределённые по полному временному интервалу Train (`select_train_parts`). Все ленты и кандидаты внутри выбранных part сохраняются целиком. Это не выборка ровно X% отдельных feed-строк.

При 512 файлах эффективные доли примерно такие:

| Запрошенная доля | Выбранные part | Эффективно по числу файлов |
|---:|---:|---:|
| 3% | 16 / 512 | 3.125% |
| 4% | 21 / 512 | 4.102% |
| 5% | 26 / 512 | 5.078% |

Число кандидатов не обязано быть строго пропорциональным количеству part: размер файлов и число кандидатов могут различаться.

Для Val по умолчанию используется 100% выборки. Test никогда не сокращается.

### 7.2. Оптимизированное чтение

- Исходные Parquet читаются Arrow batches.
- Для multi-row-group файлов сначала читается компактный `feed_id`, затем широкие nested columns загружаются только для row group, содержащих нужные feed.
- Для single-row-group файлов читаются bounded batches, а не весь файл целиком.
- Embeddings открываются как `numpy.memmap`, при необходимости выполняется последовательный prefetch.
- Test feature extraction и prediction идут потоково, без одного огромного DataFrame.
- Transformer history caches записываются небольшими NPZ chunks (ограниченное число лент на chunk); embedding vectors не дублируются в кэше — хранятся split-local indices, которые разрешаются через memmap на batch.
- Полностью сформированный neural cache переиспользуется; неполный или несовместимый кэш пересоздаётся.

### 7.3. Лимит памяти

В `run_v46.py` по умолчанию `MAX_TRAIN_VAL_CANDIDATES=15,000,000`. Это защитный лимит строк Train+Val перед загрузкой крупных DataFrame/Pools, а не точная оценка RAM. На Kaggle с 29 GB RAM рекомендовано начинать с 3%. 4–5% запускайте только после успешной оценки свободной RAM, времени и GPU memory на 3%.

Не снимайте memory guard вслепую: сначала проверьте фактический `train_candidates`, `val_candidates`, `psutil.virtual_memory()` и пик RAM.

## 8. V4.3 — CatBoost Ranking Objectives

На одинаковом Train и одинаковом early-stopping Val-fit сравниваются пять GPU ranking objectives:

| Модель | CatBoost loss | Роль |
|---|---|---|
| `cb_yetirank` | `YetiRank:mode=Classic` | Текущий базовый ranker |
| `cb_yetirank_pairwise` | `YetiRankPairwise:mode=Classic` | Pairwise ranking |
| `cb_query_cross_entropy` | `QueryCrossEntropy` | Групповая cross-entropy |
| `cb_query_softmax` | `QuerySoftMax` | Query/listwise softmax objective |
| `cb_pairlogit` | `PairLogit` | Pairwise logistic objective |

Все пять есть в официальной таблице GPU-supported CatBoost objectives. Для `YetiRank` и `YetiRankPairwise` на GPU требуется `mode=Classic`; non-Classic modes поддерживаются только на CPU. `PairLogit` автоматически генерирует пары внутри `group_id`, если явные пары не переданы. См. [официальную таблицу ranking objectives CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-ranking).

Настройки по умолчанию в CLI/Notebook:

- `iterations=650` — максимальное число деревьев;
- `depth=7`;
- `learning_rate=0.045`;
- `eval_metric=NDCG:top=30`;
- `early_stopping_rounds=100`;
- GPU `devices=0:1` при доступности двух GPU;
- `one_hot_max_size=1`, поскольку one-hot categorical scoring недоступен в pairwise scoring modes; CTR path остаётся включённым.

Если конкретный objective не поддерживается текущей сборкой/комбинацией параметров, он записывается как warning и пропускается. Остальные модели продолжают обучение. Если ни одна CatBoost-модель не обучилась, pipeline завершится ошибкой: без хотя бы одного базового предиктора нельзя корректно сформировать ансамбль.

Все CatBoost candidates используют одинаковый базовый feature set (за исключением отдельной position-aware модели и V3.1 ablation), одну выборку и одну схему validation split. Число деревьев выбирается early stopping на `fit` части Val.

## 9. V4.4 — XGBoost LambdaMART

Дополнительная модель — XGBoost `XGBRanker`:

```python
XGBRanker(
    objective="rank:ndcg",
    eval_metric="ndcg@30",
    tree_method="hist",
    device="cuda:0",
    lambdarank_pair_method="topk",
    lambdarank_num_pair_per_sample=30,
    max_depth=8,
    learning_rate=0.045,
)
```

`rank:ndcg` использует LambdaMART-style ranking. В XGBoost каждому кандидату передаётся непрерывный `qid`, соответствующий `feed_id`; данные должны быть сгруппированы так, чтобы все кандидаты одного query шли подряд. В проекте `_qid_from_groups` сначала проверяет непрерывность групп, затем создаёт `uint32 qid`.

Для XGBoost используются `BASE_NUMERIC_FEATURES` и числовой код `category_id`. High-cardinality `user_id` и `item_id` остаются в CatBoost, где categorical processing реализован нативно. GPU-параметры соответствуют [документации XGBoost GPU](https://xgboost.readthedocs.io/en/stable/gpu/): `tree_method=hist`, `device=cuda:0`.

В начале Notebook и повторно в pipeline выполняется маленький CUDA smoke-test. Если XGBoost CUDA wheel/runtime несовместим, XGBoost-кандидат пропускается с предупреждением, а остальные модели продолжают работу. В `validation_v46.json` поле `xgboost_enabled` показывает, удалось ли обучить эту модель.

## 10. V4.5 — Transformer models

В проекте две PyTorch модели. Они обучаются по кандидатам целой ленты, используют split-local embedding indices и pairwise list loss.

**Важно об официальном baseline:** официальная страница соревнования сообщает, что `baseline.zip` содержит `neural_baseline.py` и CatBoost baseline. Реализованный здесь `FeedCandidateTransformer` — собственная baseline-style реализация по опубликованному описанию «совместно обрабатывает эмбеддинг пользователя и кандидатов ленты». Это **не побайтовая копия официального `neural_baseline.py`** и не утверждение, что все детали исходного baseline совпадают. Для точного one-to-one сравнения нужно отдельно прогнать организаторский `neural_baseline.py` из официального `baseline.zip`.

### 10.1. User + candidate set-attention baseline-style model

`FeedCandidateTransformer` формирует представление кандидата из:

- item embedding (128);
- пяти числовых признаков `f1`–`f5`;
- category embedding;
- user embedding (128), добавленного как общий контекст ленты.

Затем двухслойный Transformer Encoder моделирует взаимодействия кандидатов внутри ленты. Scoring head выдаёт один `score` на кандидата.

Модель не использует sequence history напрямую. Это контрольный Transformer baseline-style эксперимент.

### 10.2. Candidate-to-history cross-attention

`CandidateHistoryTransformer` дополнительно строит последовательность истории:

- history item embeddings;
- category embeddings;
- event type embeddings;
- event source embeddings;
- позиционные/recency embeddings истории.

История обрабатывается Transformer Encoder. Затем каждый кандидат использует своё представление как query в cross-attention к истории пользователя. Полученный context объединяется с candidate/user features и поступает в scoring head.

Так модель может сопоставлять отдельный кандидат с конкретными событиями истории, а не только с одним усреднённым вектором.

### 10.3. Loss и обучение

Используется pairwise logistic/list loss по каждой ленте: положительные кандидаты должны иметь больший score, чем отрицательные. Сначала считается loss для каждой ленты, затем среднее по лентам — это согласуется с равным весом лент в метрике. Если возможных пар в ленте слишком много, пары семплируются с ограничением `max_pairs=4096`.

Validation fit subset используется для выбора лучшего epoch. При final refit число эпох фиксируется на выбранном значении, без передачи пустого validation loader.

PyTorch в текущей реализации использует один `cuda` device (обычно GPU 0). Два GPU T4 не объединяются в PyTorch DataParallel/DDP. CatBoost может использовать оба GPU, XGBoost использует `cuda:0`.

Если Transformer stage завершается runtime error (например, CUDA OOM или PyTorch несовместимость), pipeline выводит warning и продолжает с табличными моделями, если они обучились. Поле `transformer_enabled` и список `transformer_models` в отчёте показывают результат.

## 11. Validation protocol и V4.6 Final Ensemble

### 11.1. Разбиение Val

В feature cache у Val сохраняется timestamp-день. В реальном датасете всего несколько дат Val, поэтому строгий разрез по timestamp-day 60/20/20 мог дать пустой последний split. В V4.6 используется детерминированное **day-stratified 60/20/20** разбиение целых `feed_id`:

- `fit` — 60%, используется для early stopping / выбора числа деревьев или эпох;
- `blend` — 20%, используется для подбора ensemble weights;
- `holdout` — 20%, не используется для подбора весов и служит независимой оценкой ансамбля.

Внутри каждого дня ленты распределяются стабильным SplitMix64 hash. Все кандидаты одной ленты остаются в одном split. Повторный запуск с тем же набором данных воспроизводит то же разбиение.

Это **не классический K-fold OOF** и не strictly future-day temporal holdout: это disjoint, day-stratified holdout-калибровка. Названия `blend` и `holdout` в JSON отражают именно эту схему.

### 11.2. Как выбирается ансамбль

1. Каждая модель получает предсказания на полной Val.
2. Для оценки вклада внутри каждой ленты предсказания преобразуются в rank percentiles `[0,1]` (`rank_percentile_by_group`).
3. На `blend` части оцениваются одиночные модели, пары и ограниченный grid для троек среди лучших кандидатов (до 6 моделей).
4. Выбранные веса нормируются к сумме 1.
5. С фиксированными весами считается NDCG на untouched `holdout` — эта метрика не участвовала в подборе весов.
6. Отдельно считается `full_val_ensemble_ndcg_at_30`. Это диагностическое значение по всей Val; оно включает `fit` часть, на которой модели использовали early stopping, и поэтому не является независимой оценкой.

При финальном inference каждый модельный score снова переводится в percentile внутри `feed_id`, затем объединяется с весами:

\[
score_{ensemble}(i)=\sum_m w_m\cdot percentile_m(i\mid feed_i).
\]

Таким образом, ансамбль сочетает относительный порядок моделей внутри ленты; абсолютная шкала разных алгоритмов не обязана совпадать.

### 11.3. Final refit

Если `REFIT_SELECTED=True` (по умолчанию):

- выбранные CatBoost rankers/classifier переобучаются на sampled Train + full Val с числом деревьев, выбранным на `fit` части;
- выбранный XGBoost переобучается на Train+Val с выбранным числом деревьев;
- position-aware модель остаётся обученной только на Train, так как реальной позиции Val/Test нет;
- выбранные Transformers переобучаются на sampled Train + full Val с фиксированным числом эпох, выбранным на `fit` subset.

Если нужно уменьшить время/риск выхода за лимит сессии, установите `REFIT_SELECTED=False` в Notebook или используйте `--no-refit`. Тогда Test inference использует модели после validation-fit.

## 12. Запуск на Kaggle

### 12.1. Подготовить code Dataset

Создайте private Kaggle Dataset с содержимым этого проекта (или загрузите ZIP проекта как файл Dataset). Рекомендуемый Dataset id:

```text
vadlenniku/avito-kaggle-solution-v46
```

Исходный Dataset с данными соревнования оставьте прежним:

```text
vadlenniku/avito-ranking-competition-data
```

В Kaggle Notebook через **Add Input** подключите оба Dataset.

### 12.2. Импорт Notebook и настройки

Импортируйте `kaggle_notebook_v46.ipynb` в Kaggle Notebooks. В Settings:

- Accelerator: `GPU T4 × 2`;
- Internet: `On`, если требуется установка отсутствующих зависимостей;
- проверьте, что оба Dataset прикреплены к Notebook.

Нажмите **Run All**. Notebook:

1. находит `sample_submission.parquet` и определяет корень соревнования;
2. находит `run_v46.py` и исходный Python-пакет;
3. проверяет библиотеки и GPU;
4. проверяет CatBoost GPU, XGBoost CUDA (XGBoost smoke-test может быть пропущен с warning) и PyTorch CUDA;
5. запускает `run_v46.py` с компактным отображением этапов и полным логом в отдельном файле;
6. отображает итоговый JSON, schema/row count сабмита и ссылки на файлы.

### 12.3. Параметры первого запуска

Рекомендуется первый полный прогон сделать с 3% Train:

| Параметр | По умолчанию |
|---|---:|
| `TRAIN_FRACTION` | `0.03` |
| `VAL_FRACTION` | `1.0` |
| `CATBOOST_ITERATIONS` | `650` |
| `CATBOOST_DEPTH` | `7` |
| `POSITION_ITERATIONS` | `500` |
| `POSITION_BINS` | `8` |
| `XGB_ESTIMATORS` | `650` |
| `TRANSFORMER_EPOCHS` | `2` |
| `TRANSFORMER_BATCH_SIZE` | `16` |
| `MAX_TRAIN_VAL_CANDIDATES` | `15_000_000` |
| `REFIT_SELECTED` | `True` |

3%, 4% и 5% запускаются **как отдельные эксперименты**. Чтобы запустить 4% или 5%, измените `TRAIN_FRACTION` на `0.04` или `0.05` и запустите новую версию Notebook. Для каждой доли создаются отдельные work/submission пути (`03pct`, `04pct`, `05pct`). Не запускайте несколько тяжёлых конфигураций параллельно в одной T4x2-сессии.

### 12.4. Эквивалентная CLI-команда

```bash
python -u run_v46.py \
  --data-root /kaggle/input/datasets/vadlenniku/avito-ranking-competition-data \
  --work-dir /kaggle/working/avito_work_v46_03pct \
  --sample-submission /kaggle/input/datasets/vadlenniku/avito-ranking-competition-data/sample_submission.parquet \
  --output /kaggle/working/submission_v46_03pct.parquet \
  --train-fraction 0.03 \
  --val-fraction 1.0 \
  --devices auto \
  --threads 4
```

Фактический путь Dataset в Kaggle может отличаться, поэтому Notebook предпочтительнее: он находит data root автоматически.

### 12.5. Основные CLI-флаги

```text
--train-fraction              0.03 / 0.04 / 0.05
--val-fraction                1.0 (полная Val)
--catboost-iterations         максимальное число деревьев каждого objective
--catboost-depth              глубина CatBoost
--position-iterations         число деревьев position-aware модели
--position-bins               число synthetic position bins
--xgb-estimators              максимальное число XGBoost деревьев
--transformer-epochs          максимальное число эпох каждого Transformer
--transformer-batch-size      число лент в Transformer batch
--max-train-val-candidates    memory guard по общему числу кандидатов
--devices auto|0|0:1          устройства CatBoost
--no-classifier               пропустить CatBoostClassifier
--no-position                 пропустить position model
--no-history-ablation         пропустить V3.1 history ablation
--no-xgboost                  пропустить XGBoost LambdaMART
--no-transformer              пропустить обе Transformer-модели
--no-refit                    не переобучать выбранные модели на Train+Val
--force-features              принудительно пересоздать tabular feature cache
--force-neural-cache          принудительно пересоздать Transformer sidecar cache
```

## 13. Выходные файлы

По умолчанию для 3%:

```text
/kaggle/working/
├── submission_v46_03pct.parquet
├── avito_v46_03pct_run.log
└── avito_work_v46_03pct/
    ├── validation_v46.json
    ├── features/
    │   ├── train/part-*.parquet
    │   └── val/part-*.parquet
    ├── neural_cache/
    │   ├── train/part-*__chunk_*.npz
    │   ├── val/part-*__chunk_*.npz
    │   └── test/part-*__chunk_*.npz
    ├── models/
    │   ├── candidates/
    │   ├── final/
    │   └── config_v46.json
    ├── test_tree_predictions_v46.parquet
    ├── test_transformer_predictions_v46.parquet
    └── test_transformer_*_v46.parquet
```

Не все подпапки будут созданы: prediction sidecars зависят от того, какие модели выбраны в ансамбль.

### 13.1. Самые важные артефакты

- `submission_v46_03pct.parquet` — готовый файл для ODS/Kaggle submission.
- `validation_v46.json` — сравнение всех кандидатов, параметры, individual metrics, calibration weights, untouched holdout score и полный Val diagnostic.
- `models/config_v46.json` — перечень финальных моделей, абсолютные пути к checkpoint, веса ансамбля и режим refit.
- `avito_v46_03pct_run.log` — полный технический лог.
- `features/` — табличный feature cache для Train/Val.
- `neural_cache/` — компактные sidecar arrays/indices для Transformer. Векторы embeddings не дублируются.

### 13.2. Формат сабмита

Файл содержит ровно три столбца:

| Колонка | Тип |
|---|---|
| `feed_id` | `int32` |
| `item_id` | `int32` |
| `score` | `float32` |

Финальный writer сопоставляет score с `sample_submission.parquet` по `(feed_id, item_id)`, проверяет количество строк, дубликаты, конечность оценок и order-independent fingerprint пар. Fingerprint — две независимые 64-bit агрегатные проверки плюс проверка уникальности и числа строк; как любой hash-подход, он не является формальным доказательством отсутствия коллизий, но даёт практическую проверку целостности.

Для соревнования загружайте **только** `submission_v46_03pct.parquet` (или соответствующий файл 04pct/05pct). Не загружайте feature cache, model checkpoints или raw logs.

## 14. Интерпретация `validation_v46.json`

Главные поля:

| Поле | Интерпретация |
|---|---|
| `train_fraction_requested` | Запрошенная доля Train |
| `train_fraction_effective_by_parts` | Реальная доля выбранных Train part |
| `train_candidates`, `val_candidates` | Число кандидатов после feature extraction |
| `individual_full_val_ndcg_at_30` | Диагностика каждой модели на всей Val; содержит fit часть, не считать независимой оценкой |
| `individual_blend_calibration_ndcg_at_30` | NDCG кандидатов на blend partition, используемой для подбора весов |
| `individual_holdout_ndcg_at_30` | NDCG отдельных моделей на неиспользованном holdout |
| `selected_blend_weights` | Веса моделей, подобранные только по blend calibration |
| `blend_calibration_ndcg_at_30` | Метрика ансамбля на calibration data |
| `untouched_holdout_ndcg_at_30` | Главная независимая локальная оценка выбранных весов |
| `full_val_ensemble_ndcg_at_30` | Полный-Val diagnostic, включая fit partition |
| `catboost_objectives` | CatBoost objectives, которые успешно обучились |
| `xgboost_enabled` | Успешно ли обучен XGBoost ranker |
| `transformer_enabled`, `transformer_models` | Успешно ли обучились Transformers и какие |
| `refit_selected` | Включён ли финальный refit |
| `test_is_full` | Подтверждение полного Test inference |
| `total_seconds` | Время всего pipeline |

Для сравнения 3%, 4% и 5% сначала сравнивайте `untouched_holdout_ndcg_at_30`, а затем `full_val_ensemble_ndcg_at_30`, candidate metrics, время и RAM. Нельзя выбирать конфигурацию только по `full_val` diagnostic — он частично включает early-stopping portion.

## 15. Ресурсы и troubleshooting

Официальная страница Kaggle указывает для T4 × 2 примерно 29 GB RAM, 4 CPU cores, 20 GB сохраняемого `/kaggle/working` пространства и лимит около 12 часов для одной CPU/GPU Notebook-сессии. Эти значения могут быть изменены платформой; проверяйте актуальные Settings/runtime. Источник: [Kaggle Notebooks — Technical Specifications](https://www.kaggle.com/docs/notebooks).

Полный V4.6 тяжелее предыдущей версии: он обучает до пяти CatBoost ranking objectives, отдельный classifier и position model, XGBoost, две нейросети, затем refit выбранных моделей и inference по полному Test. Фактическое время заранее не подтверждено и может приблизиться к лимиту Kaggle. Для первого запуска рекомендуются 3% Train и `REFIT_SELECTED=False`, если сессия близка к лимиту; после успешного прогона можно включить refit.

### XGBoost CUDA не прошёл smoke-test

Pipeline напечатает `[WARN] XGBoost GPU model skipped` и продолжит с другими моделями. Проверь:

```python
import xgboost as xgb
print(xgb.__version__)
import torch
print(torch.cuda.is_available())
```

Также посмотри полный `avito_v46_03pct_run.log`. Если актуальный Kaggle образ/XGBoost wheel несовместим с CUDA, оставь XGBoost отключённым (`--no-xgboost`) и сначала получи валидный сабмит от остальных моделей.

### Transformer CUDA out-of-memory

1. Уменьши `TRANSFORMER_BATCH_SIZE` с 16 до 8.
2. При необходимости уменьши `TRANSFORMER_EPOCHS` до 1.
3. Не запускай параллельно другой GPU процесс.
4. Проверь `nvidia-smi`.

При ошибке Transformer stage pipeline пытается продолжить с tabular candidates. В отчёте проверь `transformer_enabled`.

### MemoryError / превышение memory guard

- Начни с Train 3%; не увеличивай `MAX_TRAIN_VAL_CANDIDATES` без проверки RAM.
- Уменьши `BATCH_FEEDS` с 128 до 64, если ошибка случилась при feature/sequence extraction.
- Для 5% Train сначала оцени реальное число кандидатов и свободную RAM.
- Не запускай несколько обучений в одной сессии.

### Ошибка с поиском датасета/файлов

Убедись, что `/kaggle/input/...` содержит `train/impressions`, `val/impressions`, `test/impressions`, `sample_submission.parquet`, `item_embeddings/data.memmap` и `item_embeddings/data.meta` для каждого split. Не переименовывай эти каталоги.

### Долгая/пустая консоль

Notebook запускает CLI через `python -u`, полный лог постоянно записывается в `/kaggle/working/avito_v46_03pct_run.log`, а вывод на экран фильтруется по этапам. Если консоль не обновляется, открой вторую ячейку и посмотри последние строки:

```python
from pathlib import Path
p = Path('/kaggle/working/avito_v46_03pct_run.log')
print('\n'.join(p.read_text(errors='replace').splitlines()[-80:]))
```

### Повторный запуск

Feature cache и neural cache имеют manifests. Совместимые завершённые cache parts могут быть переиспользованы в той же `/kaggle/working` сессии. Изменение `train_fraction`, seed или схемы признаков приводит к пересозданию соответствующего cache. Не меняйте feature code, оставляя старую версию cache: при изменении схемы обязательно создайте новый `WORK_DIR` или включите `--force-features` и `--force-neural-cache`.

## 16. Проверки качества кода

В среде сборки выполнены:

- `python -m compileall -q .`;
- `pytest -q` — **34 теста пройдены**;
- CPU smoke-test CatBoost YetiRank;
- CPU smoke-test XGBoost LambdaMART;
- проверка формы и конечности предсказаний двух Transformer архитектур;
- тест pairwise list loss;
- проверка rowgroup streaming, целых групп, стабильного sampling, day-stratified validation split;
- проверка bounded Transformer cache chunks, cache reuse и embedding category hashing;
- проверка fixed-epoch Transformer refit;
- проверка Notebook JSON и CLI `--help`.

Предупреждения PyTorch о `norm_first=True` / nested tensor являются предупреждениями оптимизации, а не падениями тестов.

**Не выполнено в build environment:** реальный end-to-end run на 19.2 GB исходных данных, GPU T4 × 2, сравнение всех пяти CatBoost objectives на настоящей Val, настоящий XGBoost CUDA run и полный Test inference. Notebook выполняет соответствующие GPU smoke-tests уже в Kaggle перед стартом тяжёлого pipeline.

## 17. Текущие ограничения и что не обещается

1. **NDCG не гарантируется.** Количество итераций, новые признаки и ансамбль — гипотезы, которые должны подтвердиться на `untouched_holdout` и Public.
2. **3–5% Train — не полный Train.** Это временно распределённая подвыборка целых частей. Модель не обучается на всех 512 Train part.
3. **Официальный Transformer baseline не воспроизведён дословно.** Включён baseline-style user+candidate model и отдельный candidate-to-history attention model. Для строго идентичного baseline нужно интегрировать `neural_baseline.py` из официального `baseline.zip`.
4. **Position marginalization — приближение.** Равномерная сетка синтетических позиций не доказывает устранение bias и может не совпадать с настоящим механизмом показа.
5. **Blend calibration — ограниченный grid search.** Он не гарантирует глобально оптимальные веса и может зависеть от состава Val.
6. **Holdout — day-stratified, а не K-fold OOF.** Это независимая часть Val для проверки веса ансамбля, но не полноценная оценка вариативности по множеству временных фолдов.
7. **T4 × 2 используется не всеми библиотеками одинаково.** CatBoost получает `0:1`, XGBoost и PyTorch работают на `cuda:0` в текущей реализации.
8. **Runtime зависит от реальной среды.** CUDA toolkit/driver, XGBoost wheel, доступная GPU quota, свободное место и Kaggle session limit могут различаться.

## 18. Ссылки и источники

- [Страница соревнования Avito ML Cup 2026](https://ods.ai/competitions/avitotechrecsys2026)
- [Официальные данные и baseline.zip](https://ods.ai/competitions/avitotechrecsys2026/dataset)
- [CatBoost ranking objectives и GPU support](https://catboost.ai/docs/en/concepts/loss-functions-ranking)
- [XGBoost GPU support](https://xgboost.readthedocs.io/en/stable/gpu/)
- [Kaggle Notebook technical specifications](https://www.kaggle.com/docs/notebooks)

---

**Итог:** V4.6 — единая исследовательская система для сравнения CatBoost ranking objectives, GPU LambdaMART и двух Transformer архитектур, выбора ансамбля на calibration Val и независимой проверки на holdout. Финальная цель pipeline — сформировать корректный `submission_v46_03pct.parquet` для всех тестовых `(feed_id, item_id)`.
