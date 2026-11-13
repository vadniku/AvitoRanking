# Avito Recommendation Ranking — V4.0

Полная техническая документация проекта: постановка задачи, структура данных, feature engineering, position-bias experiment, расширенная история пользователя, выборка Train, модели CatBoost, метрика, ансамбль, запуск на Kaggle и выходные файлы.

> **Статус и честные ограничения.** V4.0 — экспериментальный pipeline для соревнования Avito Ranking. В него объединены три направления: (1) position-aware YetiRank с усреднением прогнозов по возможным позициям, (2) расширенные candidate-to-history признаки по истории до 256 событий, (3) увеличение Train с выборкой временно распределённых Parquet-part на 3%, 4% или 5%. Полная Val и весь Test не сокращаются. Код и тесты проверены на синтетических данных; полный запуск V4 на исходных 19,2 GB Parquet и Kaggle T4 × 2 в среде разработки не проводился. Никакая конкретная метрика, NDCG выше 0.5 или первое место не гарантируются.

---

## 1. Задача соревнования

Каждая рекомендательная лента задаётся `feed_id` и содержит несколько объявлений-кандидатов (`item_id`). Для каждого кандидата необходимо предсказать `score`, по которому кандидаты сортируются внутри ленты в порядке убывания.

Целевая переменная:

- `target = 1` — после показа зафиксировано хотя бы одно целевое действие;
- `target = 0` — целевого действия не зафиксировано.

Важные особенности постановки:

1. Ранжирование выполняется **внутри каждой ленты**. Сравнивать абсолютные score между разными `feed_id` не требуется.
2. Основная метрика — средний по лентам `NDCG@30`.
3. Все ленты имеют одинаковый вес независимо от количества кандидатов.
4. При одинаковом `score` отрицательные кандидаты должны идти перед положительными.
5. В Val и Test исходный порядок кандидатов скрыт: кандидаты перемешаны до показа. Поэтому номер строки или текущий порядок массива нельзя использовать как исходную позицию объявления.
6. Test нужно обработать целиком: в итоговом Parquet должны присутствовать все пары `(feed_id, item_id)` из `sample_submission.parquet`.

### 1.1. Формула NDCG@30

Для бинарной метки и ранжирования по убыванию score:

\[
DCG@30 = \sum_{i=1}^{30}\frac{target_i}{\log_2(i+1)}
\]

\[
NDCG@30 = \frac{DCG@30}{IDCG@30}
\]

`IDCG@30` — DCG идеального порядка, в котором все положительные кандидаты расположены первыми. Итоговая оценка — среднее `NDCG@30` по `feed_id`.

В `avito_rank/metrics.py` реализована собственная метрика. Она:

- проверяет бинарность меток и конечность score;
- требует, чтобы строки каждой ленты шли непрерывным блоком;
- сортирует кандидатов по убыванию score;
- при равном score использует `target` как второй ключ в порядке 0, затем 1;
- обрезает DCG на 30 позициях;
- усредняет значения по лентам.

Для ленты без положительных меток код возвращает NDCG = 1.0 — так же, как указано в правилах расчёта соревнования. В подготовленном соревнованием наборе лент ожидаются положительные примеры.

---

## 2. Что именно реализовано в V4.0

V4.0 — это **ансамбль моделей CatBoost**, а не Transformer/XGBoost-решение.

Три обновления реализованы одновременно:

| Направление | Реализация в коде | Как измеряется эффект |
|---|---|---|
| V4.0 Position Bias Correction | Отдельный YetiRank с `position_percentile`; inference усредняет прогноз по 8 синтетическим позициям | Отдельный NDCG position-aware модели и её участие/неучастие в blend |
| V4.1 Advanced User History | Полная матрица candidate-to-history cosine similarity `M × H`, event-aware и recency-признаки | Контрольная модель на точном наборе признаков V3.1 против моделей с расширенной историей |
| V4.2 More Training Data | 3%, 4% или 5% целых временно распределённых Parquet-part | Фактические число частей, лент и кандидатов записываются в JSON |

### 2.1. Какие модели обучаются

При стандартных настройках возможны следующие модели-кандидаты для ансамбля:

1. `ranker_d7_s42` — CatBoost YetiRank, depth 7.
2. `ranker_d8_s2026` — CatBoost YetiRank, depth 8.
3. `ranker_d6_s2027` — CatBoost YetiRank, depth 6.
4. `classifier_balanced` — CatBoostClassifier с балансировкой классов.
5. `ranker_history_ablation_v31_features` — контрольная YetiRank-модель на старом наборе признаков V3.1.
6. `ranker_position_debiased` — отдельная position-aware YetiRank-модель с marginalization по позициям.

Не все модели обязательно войдут в итоговый ансамбль. Их предсказания сравниваются на полной Val, после чего подбираются веса. Модель с нулевым весом не используется при Test inference.

**В V4.0 пока не реализованы:** XGBoost LambdaMART, Transformer, neural retrieval, отдельная двухбашенная модель, learned ranker ensemble и temporal CTR/target encoding. Это кандидаты для будущих версий, но не часть текущего кода.

---

## 3. Структура проекта

```text
avito_kaggle_solution_v4/
├── V4_VERSION.txt
├── README_RU.md
├── kaggle_notebook_v4.ipynb
├── requirements.txt
├── pyproject.toml
├── run.py
├── avito_rank/
│   ├── __init__.py
│   ├── features.py
│   ├── metrics.py
│   ├── predict.py
│   ├── scoring.py
│   └── train.py
└── tests/
    ├── test_catboost_smoke.py
    ├── test_core.py
    ├── test_position_and_sampling.py
    ├── test_rank_blend.py
    ├── test_rowgroup_streaming.py
    └── test_training_orchestration.py
```

### Назначение файлов

| Файл | Назначение |
|---|---|
| `V4_VERSION.txt` | Маркер версии; Kaggle Notebook ищет его, чтобы найти именно исходники V4 |
| `kaggle_notebook_v4.ipynb` | Готовый Notebook: проверка ресурсов, поиск Dataset, установка зависимостей, GPU smoke-test, запуск pipeline и выдача ссылок на output |
| `run.py` | CLI и оркестрация команд `all`, `features`, `train`, `predict` |
| `avito_rank/features.py` | Чтение Parquet и embeddings, выбор Train parts, feature engineering, кэширование Train/Val и потоковые признаки Test |
| `avito_rank/metrics.py` | Официальная локальная NDCG@30, проверка групп, percentile rank и fingerprint пар |
| `avito_rank/train.py` | Подготовка CatBoost Pool, обучение моделей, early stopping, ablation, выбор blend, refit и JSON-отчёт |
| `avito_rank/scoring.py` | Единый интерфейс предсказания; position-aware model оценивает кандидата в нескольких позициях и усредняет score |
| `avito_rank/predict.py` | Загрузка выбранных моделей, streaming inference на всём Test, запись Parquet и проверка пар с шаблоном |
| `requirements.txt` | Минимальные зависимости |
| `tests/` | Тесты метрик, feature engineering, position marginalization, sampling, streaming и orchestration |

### Зависимости

`requirements.txt`:

```text
numpy>=1.26,<3
pandas>=2.1,<3
pyarrow>=16,<25
catboost>=1.2.8,<2
```

Notebook дополнительно проверяет `psutil` для оценки доступной памяти. Если обязательные зависимости отсутствуют или CatBoost ниже минимально допустимой версии, Notebook пытается установить зависимости из `requirements.txt`; для этого Kaggle Internet должен быть включён.

---

## 4. Исходные данные

### 4.1. Ожидаемая структура

```text
competition/
├── sample_submission.parquet
├── train/
│   ├── impressions/
│   │   ├── part-*.parquet
│   │   └── ...
│   └── item_embeddings/
│       ├── data.meta
│       └── data.memmap
├── val/
│   ├── impressions/
│   │   └── part-*.parquet
│   └── item_embeddings/
│       ├── data.meta
│       └── data.memmap
└── test/
    ├── impressions/
    │   └── part-*.parquet
    └── item_embeddings/
        ├── data.meta
        └── data.memmap
```

Для описанной ранее версии датасета имеется 512 файлов Train, 64 Val и 64 Test. Код не зашивает эти числа: он перечисляет `part-*.parquet` в соответствующих директориях и проверяет, что части найдены.

### 4.2. Основные поля Parquet

Для построения признаков требуются следующие столбцы:

| Поле | Назначение |
|---|---|
| `feed_id` | ID ленты; используется как group/query ID |
| `timestamp` | Время формирования ленты |
| `user_id` | ID пользователя; категориальный признак |
| `category_id` | Категория кандидата; категориальный признак |
| `f1` … `f5` | Пять исходных числовых признаков кандидата |
| `item_id__embedding_idx` | Индекс эмбеддинга объявления в memmap |
| `item_id` | ID объявления; категориальный признак и ключ сабмита |
| `user_embedding` | Вектор пользователя размерности 128 |
| `history__item_id` | ID объявлений из истории пользователя |
| `history__category_id` | Категории событий истории |
| `history__event_type` | Типы событий истории |
| `history__event_source` | Источники событий истории |
| `history__item_id__embedding_idx` | Индексы эмбеддингов исторических объявлений |
| `target` | Бинарная метка; обязательна в Train и Val, в Test не используется |
| `pos` | Исходная позиция, если присутствует в Train; для Val/Test не используется как известная позиция |

История может содержать до 256 событий. В коде синхронные массивы истории обрезаются/дополняются до длины `history__item_id`. Расчёт recency признаков предполагает, что индекс 0 соответствует самому недавнему событию, а возраста увеличиваются по мере движения к старым событиям. Это предположение следует сверять с официальной схемой исходного датасета при смене версии данных.

### 4.3. Embeddings

Эмбеддинги хранятся отдельно в `data.memmap`, а описание типа и формы — в `data.meta`.

Код проверяет:

- наличие обоих файлов;
- наличие формы `(N, 128)`;
- dtype и порядок хранения из метаданных;
- соответствие фактического размера memmap ожидаемому числу байт.

Таблица открывается через `numpy.memmap`, поэтому весь файл не копируется в обычный NumPy-массив. Для выбранных кандидатов и событий истории соответствующие строки считываются и преобразуются в `float32` для математических операций.

Опция `PREFETCH_EMBEDDINGS = True` последовательно читает таблицу блоками примерно по 64 MB. Это может прогреть файловый кеш и улучшить последующий случайный доступ, но само по себе не гарантирует ускорения на каждом типе Kaggle-хранилища. При необходимости prefetch отключается флагом `--no-prefetch-embeddings`.

### 4.4. Почему `pos` не передаётся обычным моделям

Обычные модели используют только признаки, доступные в Train, Val и Test. Поскольку исходная позиция отсутствует в перемешанных Val/Test, `position_percentile` исключён из `MODEL_COLUMNS` обычных моделей.

`pos` используется только в отдельной ветке `ranker_position_debiased`. Таким образом, обычные ranker/classifier не зависят от отсутствующего в Test поля.

---

## 5. Подготовка выборок и увеличение Train

### 5.1. Train sampling — важная деталь реализации

Train выбирается **по целым Parquet-файлам (`part`), а не по отдельным строкам или отдельным `feed_id`**.

Алгоритм:

1. Для каждого Train Parquet читается узкий столбец `timestamp`.
2. Рассчитывается медианный timestamp файла.
3. Файлы сортируются по этому времени.
4. Временной диапазон делится максимум на 16 страт.
5. Внутри страт порядок файлов детерминированно перемешивается на основе `train_seed`.
6. Из interleaved-порядка берётся префикс нужной длины.
7. Все ленты и все кандидаты в выбранных файлах сохраняются.

Это не random 3% feed-level sample. Это временно распределённая выборка полных Parquet-part. Фактическая доля кандидатов может отличаться от запрошенной доли, потому что размеры частей не обязаны быть одинаковыми.

### 5.2. Почему выборки 3%, 4% и 5% вложенные

При одинаковом `train_seed` используется один детерминированный interleaved-порядок частей. Поэтому выбранные части для 3% входят в набор 4%, а набор 4% входит в 5%. Новая выборка добавляет части, а не заменяет предыдущие.

Для 512 файлов Train:

| Настройка | `ceil(512 × fraction)` | Доля по числу файлов |
|---:|---:|---:|
| 3% | 16 частей | 3,125% |
| 4% | 21 часть | 4,102% |
| 5% | 26 частей | 5,078% |

Это именно количество файлов. Долю кандидатов и лент нужно читать из `validation_v4.json` и `features/train/manifest.json` после запуска.

### 5.3. Val и Test

- `VAL_FRACTION = 1.0`: используются все доступные Val parts и все ленты.
- Test никогда не сокращается: все исходные Test parts и все кандидаты проходят через prediction.
- `val_seed` предусмотрен CLI для hash sampling, но при `val_fraction=1.0` отбор не удаляет строки.

### 5.4. Почему нельзя сравнивать разные Train fractions без одинаковой Val

В 3%, 4% и 5% экспериментах Val должна оставаться одной и той же полной выборкой, а seeds и остальные параметры — одинаковыми. Иначе прирост нельзя будет однозначно связать с увеличением Train.

Для каждого процента используйте отдельный `WORK_DIR`, чтобы кэш, модели и отчёт одной конфигурации не перезаписали другую. Notebook автоматически формирует отдельные пути по `FRACTION_TAG`.

---

## 6. Feature engineering

В коде строится:

- 111 числовых признаков в полном feature dictionary (включая `position_percentile`);
- 110 числовых признаков для обычных моделей;
- 3 категориальных признака: `user_id`, `item_id`, `category_id`.

Итого обычная модель получает 113 столбцов (3 categorical + 110 numeric). Position-aware модель получает 114 столбцов (3 categorical + 111 numeric, включая position percentile). Контрольная модель V3.1 использует 73 столбца (3 categorical + 70 numeric).

### 6.1. Исходные числовые признаки и преобразования внутри ленты

| Семейство | Число | Примеры | Смысл |
|---|---:|---|---|
| Исходные признаки | 5 | `f1` … `f5` | Исходные нормализованные числовые признаки |
| Ранги внутри ленты | 5 | `f1_rank` … `f5_rank` | Относительное положение значения признака среди кандидатов этой ленты; равные значения получают средний ранг |
| Z-score внутри ленты | 5 | `f1_z` … `f5_z` | Отклонение от среднего ленты, делённое на std с защитой от нулевой дисперсии |
| Pairwise products | 10 | `f1_mul_f2`, …, `f4_mul_f5` | Попарные произведения исходных пяти признаков |

Эти признаки помогают модели оценивать не только абсолютные значения, но и относительное преимущество кандидата внутри конкретной выдачи.

### 6.2. Признаки эмбеддингов пользователя и кандидата

Для каждого кандидата из 128-мерного вектора объявления и 128-мерного user embedding рассчитываются:

- `item_embedding_present` — есть ли валидный индекс эмбеддинга объявления;
- `item_embedding_norm` — L2-норма эмбеддинга кандидата;
- `user_embedding_norm` — L2-норма user embedding;
- `user_item_dot` — скалярное произведение;
- `user_item_cosine` — cosine similarity;
- `user_item_l2` — L2 distance;
- `user_item_block_dot_00` … `user_item_block_dot_07` — восемь скалярных произведений по блокам по 16 координат.

Невалидные индексы эмбеддингов (`-1` и индексы вне диапазона) исключаются; соответствующий вектор кандидата остаётся нулевым. Все числовые признаки приводятся к `float32`, а NaN/Inf заменяются на ноль.

### 6.3. Контекст ленты и времени

- `feed_size` — число кандидатов в ленте;
- `timestamp_day` — timestamp в днях;
- `timestamp_hour_sin`, `timestamp_hour_cos` — циклическое кодирование часа;
- `timestamp_dow_sin`, `timestamp_dow_cos` — циклическое кодирование дня недели;
- `category_feed_count` — сколько кандидатов ленты относятся к категории данного кандидата;
- `category_feed_fraction` — доля данной категории в ленте;
- `category_is_feed_majority` — является ли категория одной из самых частых в этой ленте.

Временные циклические признаки позволяют модели учитывать периодичность без искусственного разрыва между 23:00 и 00:00 или между концом и началом недели.

### 6.4. Общие признаки истории пользователя

Рассчитываются статистики:

- длина истории;
- количество уникальных категорий и объявлений;
- количество уникальных типов и источников событий;
- доля событий с доступным embedding;
- доля самого частого event type и event source;
- среднее, максимум и recency-weighted cosine similarity истории с user embedding;
- количество событий той же категории, recency-weighted частота, возраст последнего события;
- флаги совпадения с самой частой и последней категорией истории;
- факт встречи того же `item_id` в истории;
- возраст последнего просмотра того же объявления.

Для давности используется экспоненциальное затухание вида:

\[
w_j = e^{-age_j/30}
\]

где `age_j` — индекс события в истории (0 — наиболее свежее событие при принятом порядке истории). Это weighting по позиции в массиве истории, а не календарная разница в секундах.

### 6.5. Candidate-to-history similarity — главное расширение V4.1

Пусть:

- `M` — число кандидатов в текущей ленте;
- `H` — число событий истории с валидными embeddings, `H ≤ 256`;
- `E_c` — матрица нормализованных embeddings кандидатов формы `M × 128`;
- `E_h` — матрица нормализованных embeddings событий истории формы `H × 128`.

Вычисляется:

\[
S = E_c E_h^T
\]

Получается матрица cosine similarity формы `M × H`. Код **не создаёт** большой тензор `M × H × 128`: в памяти хранится только матрица сходств и временные матрицы векторов текущей ленты.

На основе `S` строятся агрегаты по кандидатам:

- максимум similarity по всей истории;
- среднее similarity по всей истории;
- среднее пяти и десяти самых похожих событий;
- recency-weighted mean по всей истории;
- top-5 mean для последних 10 событий;
- max/mean/top-5 similarity для окон последних 30, 64, 128 и 256 событий;
- similarity только с событиями той же категории, что у кандидата: max, mean, top-5 mean, recency-weighted агрегат;
- similarity с событиями самого частого и последнего event type;
- similarity с событиями самого частого и последнего event source.

В feature engineering отдельно учитывается наличие embedding: события с отсутствующим embedding не участвуют в cosine similarity, однако их `item_id`, `category_id`, `event_type` и `event_source` продолжают использоваться в счётчиках, категориях и признаках recency.

### 6.6. Event-aware признаки

Для категории кандидата рассчитываются:

- число исторических событий этой категории;
- recency-weighted число таких событий;
- возраст последнего события категории;
- число событий категории с известным `event_type`;
- recency-weighted число событий категории с известным `event_type`;
- максимальная доля типа события и источника внутри этой категории.

Также вычисляются доли самого частого типа и источника событий в последних 10 и 30 позициях истории.

Важно: коды `event_type` и `event_source` в этой версии рассматриваются как идентификаторы/категории, а не как упорядоченные числовые величины. Проект не присваивает им смысл вроде «покупка важнее просмотра», если такой смысл не задан отдельной документацией.

### 6.7. Полный список имён числовых признаков

Ниже перечислены все 111 имён в текущей версии кода. `position_percentile` входит только в position-aware модель; остальные 110 numeric features используются обычными моделями.

```text
f1, f2, f3, f4, f5
f1_rank, f2_rank, f3_rank, f4_rank, f5_rank
f1_z, f2_z, f3_z, f4_z, f5_z
f1_mul_f2, f1_mul_f3, f1_mul_f4, f1_mul_f5
f2_mul_f3, f2_mul_f4, f2_mul_f5
f3_mul_f4, f3_mul_f5
f4_mul_f5

item_embedding_present
item_embedding_norm
user_embedding_norm
user_item_dot
user_item_cosine
user_item_l2
user_item_block_dot_00 ... user_item_block_dot_07

feed_size
timestamp_day
timestamp_hour_sin
timestamp_hour_cos
timestamp_dow_sin
timestamp_dow_cos

history_len
history_unique_categories
history_unique_items
history_unique_event_types
history_unique_event_sources
history_embedding_coverage
history_top_event_type_fraction
history_top_event_source_fraction
history_user_sim_mean
history_user_sim_max
history_user_sim_recent_weighted
history_same_category_count
history_same_category_recent_weighted
history_same_category_latest_age
history_category_is_top
history_category_is_latest
history_same_item_seen
history_candidate_similarity_weighted_mean
history_candidate_similarity_recent10_max
history_candidate_similarity_recent10_mean
history_candidate_similarity_recent5_max
history_candidate_similarity_latest

category_feed_count
category_feed_fraction
category_is_feed_majority

history_candidate_similarity_all_max
history_candidate_similarity_all_mean
history_candidate_similarity_all_top5_mean
history_candidate_similarity_all_top10_mean
history_candidate_similarity_all_recent_weighted
history_candidate_similarity_recent10_top5_mean
history_same_category_similarity_max
history_same_category_similarity_mean
history_same_category_similarity_top5_mean
history_same_category_similarity_recent_weighted
history_top_event_type_similarity_max
history_top_event_type_similarity_mean
history_latest_event_type_similarity_max
history_latest_event_type_similarity_mean
history_top_event_source_similarity_max
history_top_event_source_similarity_mean
history_latest_event_source_similarity_max
history_latest_event_source_similarity_mean
history_same_category_top_event_type_fraction
history_same_category_top_event_source_fraction

history_candidate_similarity_recent30_max
history_candidate_similarity_recent30_mean
history_candidate_similarity_recent30_top5_mean
history_candidate_similarity_recent64_max
history_candidate_similarity_recent64_mean
history_candidate_similarity_recent64_top5_mean
history_candidate_similarity_recent128_max
history_candidate_similarity_recent128_mean
history_candidate_similarity_recent128_top5_mean
history_candidate_similarity_recent256_max
history_candidate_similarity_recent256_mean
history_candidate_similarity_recent256_top5_mean

history_candidate_category_event_count
history_candidate_category_event_recent_weighted
history_candidate_category_last_age
history_item_seen_last_age
history_recent10_event_type_top_fraction
history_recent30_event_type_top_fraction
history_recent10_event_source_top_fraction
history_recent30_event_source_top_fraction

position_percentile
```

---

## 7. Position Bias Correction

### 7.1. Идея

В Train может присутствовать `pos` — позиция кандидата в показанной ленте. В Val/Test исходная позиция недоступна, поскольку кандидаты перемешаны.

Позиция потенциально связана с вероятностью действия: верхние места могут получать больше внимания. Поэтому обучается дополнительная модель, которая видит `position_percentile`.

Нормализация в коде:

\[
position\_percentile = \frac{pos}{\max(\max(pos),\ feed\_size-1,\ 1)}
\]

Для отсутствующих или отрицательных значений позиции используется нейтральное значение `0.5`. Порядок текущего массива кандидатов не используется для восстановления `pos`.

### 7.2. Marginalization на Val/Test

Поскольку реальная позиция неизвестна, модель не получает одну придуманную позицию. Для каждого кандидата она оценивается в восьми точках середины равных интервалов на `[0, 1]`:

\[
p_k = \frac{k+0.5}{8}, \quad k=0,\dots,7
\]

То есть приблизительно:

```text
0.0625, 0.1875, 0.3125, 0.4375,
0.5625, 0.6875, 0.8125, 0.9375
```

Итоговый score position-aware модели:

\[
score_i = \frac{1}{8}\sum_{k=0}^{7} f(x_i,p_k)
\]

Это midpoint approximation математического ожидания по равномерному prior на позиции. Оно соответствует экспериментальной гипотезе, что случайная позиция в перемешанной ленте примерно равномерна.

### 7.3. Ограничения position experiment

Это **не строгое причинное устранение position bias**. `pos` может коррелировать не только с экспозицией, но и с исходным качеством/политикой формирования Train-показа. Кроме того:

- Val не содержит исходной позиции;
- position-aware модель обучается только на Train;
- у неё фиксированное число итераций (`POSITION_ITERATIONS`, по умолчанию 1100), без early stopping по Val;
- на Val и Test она усредняет прогнозы по 8 synthetic positions;
- модель остаётся в ансамбле только если полный-Val blend search назначит ей положительный вес.

Если `position_percentile` в Train отсутствует или имеет меньше пяти уникальных значений, ветка position model пропускается, а остальные модели продолжают обучение.

---

## 8. Модели и обучение

### 8.1. Основные CatBoost YetiRank

Три профиля используют одинаковый базовый набор признаков (3 categorical + 110 numeric), group ID = `feed_id`, loss `YetiRank:mode=Classic` и eval metric `NDCG:top=30`.

При значениях Notebook по умолчанию:

| Имя | Seed | Depth | Learning rate | L2 leaf reg | Максимум итераций |
|---|---:|---:|---:|---:|---:|
| `ranker_d7_s42` | 42 | 7 | 0.050 | 6 | 1600 |
| `ranker_d8_s2026` | 2026 | 8 | 0.040 | 8 | 1600 |
| `ranker_d6_s2027` | 2027 | 6 | 0.0575 | 5 | 1600 |

Для ranker используется early stopping по полной Val с `early_stopping_rounds=180`; в refit применяется выбранное число итераций.

Общие настройки по умолчанию:

- `task_type = GPU`;
- `devices` определяется через CatBoost GPU count и обычно равен `0:1` для двух T4;
- `border_count = 128`;
- `one_hot_max_size = 32`;
- `max_ctr_complexity = 1`;
- `thread_count = 4`;
- metric logging раз в 200 итераций;
- `allow_writing_files = False`.

`YetiRank:mode=Classic` выбран потому, что это поддерживаемый режим GPU YetiRank. В логах CatBoost может предупреждать, что отдельные метрики рассчитываются на CPU; это не означает, что само обучение автоматически переключилось на CPU.

### 8.2. Контрольная модель V3.1 — history ablation

`ranker_history_ablation_v31_features` обучается на том же выбранном Train и полной Val, но использует **точный старый feature set V3.1**: 3 categorical + 70 numeric = 73 столбца.

Зачем она нужна:

- сравнить старый и новый набор признаков на одних и тех же данных;
- отделить пользу Advanced History от эффекта большего Train;
- дать количественный ориентир для feature ablation.

Эта контрольная модель тоже включается в набор кандидатов для blend search. Если она окажется полезной, её можно оставить в финальном ансамбле.

### 8.3. CatBoostClassifier

Классификатор использует:

- `loss_function = Logloss`;
- `auto_class_weights = Balanced`;
- `eval_metric = NDCG:top=30`;
- `group_id = feed_id` в Pool;
- depth 7;
- learning rate 0.05;
- максимум 1300 итераций;
- early stopping 150 итераций.

Хотя loss является бинарным Logloss, остановка и отбор модели ориентируются на NDCG@30. В дальнейшем следует проверять не только классификационную AUC/Logloss, а метрику соревнования.

Если обучение classifier завершается ошибкой, pipeline сообщает предупреждение и продолжает с оставшимися ranker-моделями.

### 8.4. Position-aware YetiRank

Отдельная модель:

- depth `min(8, DEPTH)`;
- learning rate 0.04;
- L2 leaf reg 10;
- seed 8128;
- 1100 итераций;
- 8 synthetic position bins на Validation/Inference.

Модель обучается с реальной `position_percentile` в Train. Для неё не используется Val как `eval_set`, поскольку исходная позиция в Val отсутствует. По этой причине число итераций фиксировано, а полезность проверяется по marginalized NDCG и отбору ансамбля.

Если position model завершится ошибкой, будет выведено предупреждение, её артефакты удалятся, и обучение остальных моделей продолжится.

---

## 9. Выбор ансамбля

### 9.1. Почему нельзя напрямую усреднивать raw scores

У разных моделей могут быть разные масштабы score. Кроме того, ранжирование оценивается внутри каждой ленты. Поэтому перед blending применяется percentile ranking внутри `feed_id`.

Для каждой модели:

1. Получаем raw prediction каждого кандидата.
2. Внутри каждой ленты сортируем score по возрастанию.
3. Заменяем score на нормализованный средний percentile rank от 0 до 1.
4. Равные значения получают одинаковый средний percentile.
5. Чем выше percentile, тем выше кандидат.

### 9.2. Grid search весов

`_search_blend` оценивает:

- каждую модель отдельно;
- все пары моделей с весами на сетке 0.0, 0.1, …, 1.0;
- комбинации трёх лучших одиночных моделей с шагом веса 0.2.

Для выбранных весов итоговый percentile score — взвешенная сумма rank percentiles. Весовая сумма нормализуется к единице.

Таким образом, слабая модель не обязана попадать в ансамбль: ей может быть назначен вес 0.

### 9.3. Важный риск подбора по одной Val

Веса выбираются и качество итоговой комбинации оценивается на одной и той же полной Val. Это может слегка переоптимизировать веса под конкретный holdout. Поэтому `selected_full_val_ndcg_at_30` следует интерпретировать как результат выбора на Val, а не как полностью независимую оценку generalization.

Для дальнейшего развития желательно отдельно проверить blend weights на временных подотрезках Val или через out-of-fold predictions. Не стоит многократно менять сотни параметров и оценивать их только на одном и том же holdout.

---

## 10. Final refit

По умолчанию `REFIT_FINAL_MODELS = True`.

После выбора моделей и весов:

1. Загружаются sampled Train и full Val feature frames.
2. Выбранные **непозиционные** модели переобучаются на объединении sampled Train + full Val.
3. Для обычных ranker/classifier используется best iteration, выбранный на этапе обучения с Val.
4. Position-aware модель не переобучается на Val, потому что Val не содержит исходную `pos`; она сохраняется с обучением только на Train.
5. Если refit обычных моделей не удаётся, pipeline пытается использовать validation-fitted checkpoints.

Важно: blend weights выбраны до refit на validation-fitted prediction. После refit порядок score моделей может немного измениться. Это стандартный компромисс данного pipeline; его стоит учитывать при анализе разницы Val и Public.

Если нужно отключить refit (например, чтобы сократить время или память), Notebook можно запустить с `REFIT_FINAL_MODELS = False` или CLI-флагом `--no-refit`.

---

## 11. Работа с памятью и ускорение

### 11.1. Основные ограничения

Kaggle T4 × 2 даёт две видеокарты, но системная RAM и время сессии также ограничены. GPU не решает задачу нехватки системной RAM автоматически.

Training stage загружает закэшированные Train и Val features в Pandas, после чего формирует CatBoost Pool. Поэтому увеличение Train sampling повышает потребление RAM и время обучения.

### 11.2. Memory guard

Перед загрузкой больших feature frames выполняется грубая оценка размера рабочего набора на основе числа строк, числа numeric features и коэффициента запаса. Также считывается доступная RAM через `psutil`.

По умолчанию:

```python
MAX_TRAIN_VAL_CANDIDATES = 15_000_000
```

Это защитный предел, а не гарантия, что 15 млн строк обязательно помещаются в конкретную сессию. Пиковая память зависит от pandas, категориальных признаков, CatBoost Pool, временных копий, наличия других процессов и состояния runtime.

Если memory guard срабатывает:

1. не повышайте лимит вслепую;
2. начните с 3% Train;
3. отключите лишние процессы и повторно проверьте доступную RAM;
4. при необходимости уменьшите `BATCH_FEEDS` для extraction;
5. если ошибка возникает на обучении, уменьшите `TRAIN_FRACTION` либо временно отключите дополнительные модели.

### 11.3. Arrow и Parquet streaming

- Train перед выбором частей сканируется по узкому столбцу `timestamp`.
- Для выбранных Train parts читаются остальные необходимые колонки.
- Для Parquet с несколькими row groups сначала читается узкий `feed_id`, чтобы определить row groups с выбранными лентами.
- Для single-row-group файлов данные читаются Arrow batches, а не вся часть целиком.
- Feature frames записываются в Parquet cache порциями.
- Test features не кэшируются целиком: они генерируются потоково и сразу передаются в predict/write.

Внутри каждого Arrow batch строки feed превращаются в Python list/dict через `to_pylist()`. Это удобно для ragged/nested массивов и сохраняет простую обработку одной ленты целиком, однако остаётся потенциальным CPU bottleneck. Если дальнейшее ускорение потребуется, следующий кандидат на оптимизацию — заменить per-feed Python conversion на Arrow offsets/values и более векторизованную обработку nested arrays.

---

## 12. Полный pipeline по шагам

```text
Исходный competition Dataset
          │
          ├── Train: timestamp scan → временная стратификация part → выбранные parts
          │                                         │
          │                                         ▼
          │                                  Train feature cache
          │
          ├── Val: все 64 parts ────────────────► Val feature cache
          │
          └── Test: все 64 parts ──────────────► потоковые features
                                                    │
                Train cache + Val cache             │
                         │                          │
                         ▼                          │
                 Проверка RAM и групп              │
                         │                          │
              ┌──────────┼──────────┐               │
              ▼          ▼          ▼               │
           YetiRank   Classifier  History ablation │
           D7/D8/D6                            Position YetiRank
              └──────────┴──────────┘               │
                         │                          │
                         ▼                          │
                Full-Val NDCG и blend search        │
                         │                          │
                         ▼                          │
              Refit выбранных моделей               │
                         │                          │
                         ▼                          ▼
                  models/config.json ─────────► Test inference
                                                    │
                                                    ▼
                                           percentile blend по feed
                                                    │
                                                    ▼
                                           submission Parquet
                                                    │
                                                    ▼
                                  fingerprints + row count validation
```

Более детально `run.py all` делает следующее:

1. Определяет runtime-параметры CPU threading.
2. Подготавливает кэш Train с выбранной долей целых Parquet-part.
3. Подготавливает кэш полной Val.
4. Проверяет число строк, RAM budget, наличие меток и непрерывность групп.
5. Обучает три стандартных YetiRank профиля.
6. Обучает контрольный ranker на старых признаках V3.1.
7. Обучает CatBoostClassifier.
8. Обучает position-aware YetiRank и применяет 8-bin marginalization.
9. Рассчитывает NDCG каждой модели и подбирает веса blend.
10. Переобучает выбранные непозиционные модели на sampled Train + full Val, если включён refit.
11. Сохраняет `validation_v4.json` и `models/config.json`.
12. Загружает только модели с положительным blend weight.
13. Обрабатывает все Test feeds порциями.
14. Для каждой модели считает raw prediction, переводит его в percentile rank внутри feed.
15. Взвешивает percentile и записывает `feed_id`, `item_id`, `score` в Parquet.
16. Сверяет количество строк и order-independent pair fingerprint с `sample_submission.parquet`.

---

## 13. Запуск в Kaggle

### 13.1. Подключение Dataset

Нужны два входа:

- Dataset с исходными данными соревнования, например `vadlenniku/avito-ranking-competition-data`;
- Dataset с кодом V4, например `vadlenniku/avito-kaggle-solution-v4`.

Исходные 19,2 GB данных повторно загружать не нужно, если Dataset уже подключён.

Notebook автоматически ищет:

- `sample_submission.parquet` рядом с `train/impressions`, `val/impressions`, `test/impressions`;
- `V4_VERSION.txt`, `run.py` и директорию `avito_rank` для нахождения кода V4.

Если подключены несколько Dataset с копиями соревнования или несколько V4 source roots, Notebook намеренно остановится и попросит удалить дубликаты, вместо того чтобы молча выбрать неправильный путь.

### 13.2. Настройки Kaggle Notebook

1. Импортируйте `kaggle_notebook_v4.ipynb` в Kaggle.
2. В **Add Input** подключите Dataset с competition data и Dataset с V4 code.
3. В Settings выберите **GPU T4 × 2**, если доступно.
4. Включите Internet только если нужно устанавливать недостающие Python-пакеты.
5. Нажмите **Run All**.

Notebook содержит следующие ячейки:

1. Runtime и проверка оборудования.
2. Поиск путей к Dataset и исходникам V4.
3. Проверка зависимостей.
4. Короткий CatBoost GPU YetiRank smoke-test.
5. Запуск полного pipeline с компактным выводом прогресса и сохранением полного лога.
6. Чтение отчёта, проверка Parquet и ссылки на файлы.

GPU smoke-test подтверждает, что CatBoost может выполнить небольшое тестовое обучение на доступных GPU. Он не гарантирует, что полное обучение поместится в RAM/VRAM или уложится в лимит сессии.

### 13.3. Дефолтные настройки Notebook V4

| Параметр | Значение по умолчанию | Назначение |
|---|---:|---|
| `TRAIN_FRACTION` | 0.03 | Выбор Train parts; это 3% целевых частей, округлённых вверх |
| `VAL_FRACTION` | 1.0 | Полная Validation |
| `TRAIN_SEED` | 4201 | Детерминированный порядок Train parts |
| `VAL_SEED` | 9201 | Seed для Val hash sampling, при 100% не сокращает Val |
| `ITERATIONS` | 1600 | Максимум итераций обычных ranker |
| `DEPTH` | 7 | Базовая глубина первого ranker |
| `SEEDS` | `42,2026,2027` | Три ранкерных профиля |
| `CLASSIFIER_ITERATIONS` | 1300 | Максимум итераций classifier |
| `POSITION_ITERATIONS` | 1100 | Итерации position-aware ranker |
| `POSITION_BINS` | 8 | Число synthetic positions при marginalization |
| `HISTORY_ABLATION_ITERATIONS` | 1300 | Максимум итераций baseline V3.1 history ablation |
| `BATCH_FEEDS` | 128 | Arrow batch size в количестве feed records |
| `MAX_TRAIN_VAL_CANDIDATES` | 15 000 000 | Защитный предел общего числа Train + Val кандидатов |
| `REFIT_FINAL_MODELS` | `True` | Переобучить выбранные непозиционные модели на Train + Val |
| `PREFETCH_EMBEDDINGS` | `True` | Последовательный prefetch memmap перед использованием |

### 13.4. Запустить 3%, 4% и 5%

Notebook запускает только одну долю Train за один Run All. Для отдельного эксперимента поменяйте:

```python
TRAIN_FRACTION = 0.03  # затем отдельные запуски: 0.04 и 0.05
```

Notebook автоматически использует разные пути с тегами `03pct`, `04pct` и `05pct`:

```text
/kaggle/working/avito_work_v4_03pct/
/kaggle/working/avito_work_v4_04pct/
/kaggle/working/avito_work_v4_05pct/
```

Каждый процент лучше запускать отдельной сессией. Важно сохранить одинаковые seeds, параметры моделей и полную Val, чтобы сравнение было корректным.

### 13.5. CLI запуск

Если запускаете `run.py` вручную в Kaggle или совместимой среде:

```bash
python -u run.py all \
  --data-root /kaggle/input/<competition-dataset> \
  --work-dir /kaggle/working/avito_work_v4_03pct \
  --output /kaggle/working/submission_v4_03pct.parquet \
  --sample-submission /kaggle/input/<competition-dataset>/sample_submission.parquet \
  --train-fraction 0.03 \
  --val-fraction 1.0 \
  --train-seed 4201 \
  --val-seed 9201 \
  --batch-feeds 128 \
  --seeds 42,2026,2027 \
  --iterations 1600 \
  --depth 7 \
  --classifier-iterations 1300 \
  --position-iterations 1100 \
  --position-bins 8 \
  --history-ablation-iterations 1300 \
  --max-train-val-candidates 15000000 \
  --devices 0:1
```

Если используется одна GPU, можно задать `--devices 0`; `--devices auto` автоматически запрашивает доступное число GPU у CatBoost.

---

## 14. Команды `run.py`

### `all`

Полный цикл: подготовка Train/Val features → обучение → оценка/ансамбль → refit → полный Test inference.

```bash
python run.py all --data-root <DATA_ROOT> --work-dir <WORK_DIR> --output <SUBMISSION>
```

### `features`

Только feature extraction и запись кэша Train/Val. Полезно, если нужно заранее подготовить признаки и не обучать модели в этой сессии.

```bash
python run.py features --data-root <DATA_ROOT> --work-dir <WORK_DIR> --train-fraction 0.03 --val-fraction 1.0
```

### `train`

Обучение из уже существующего feature cache. Кэш должен соответствовать feature-cache version 4 и выбранным sampling settings.

```bash
python run.py train --work-dir <WORK_DIR>
```

Можно отдельно указать `--cache-dir`.

### `predict`

Загрузка уже сохранённого `models/config.json` и моделей из `models/`, потоковый inference на всём Test и создание Parquet.

```bash
python run.py predict --data-root <DATA_ROOT> --work-dir <WORK_DIR> --output <SUBMISSION>
```

### Полезные флаги

| Флаг | Эффект |
|---|---|
| `--skip-classifier` | Не обучать CatBoostClassifier |
| `--skip-position-model` | Пропустить position-aware ветку |
| `--no-refit` | Не переобучать выбранные модели на Train + Val |
| `--force-features` | Принудительно пересоздать feature cache |
| `--no-prefetch-embeddings` | Отключить последовательное чтение memmap перед feature extraction |
| `--max-train-val-candidates N` | Изменить защитный предел числа Train+Val кандидатов; повышать только после оценки доступной RAM |

---

## 15. Выходные файлы

Для стандартного запуска 3%:

```text
/kaggle/working/
├── submission_v4_03pct.parquet
├── avito_v4_03pct_run.log
└── avito_work_v4_03pct/
    ├── validation_v4.json
    ├── features/
    │   ├── train/
    │   │   ├── cache_config.json
    │   │   ├── manifest.json
    │   │   └── part-*.parquet
    │   └── val/
    │       ├── cache_config.json
    │       ├── manifest.json
    │       └── part-*.parquet
    └── models/
        ├── config.json
        ├── <selected_model>.cbm
        └── validation_tmp/  # временные checkpoints до выбора/refit
```

### 15.1. Главный сабмит

`submission_v4_03pct.parquet` содержит ровно три столбца:

| Колонка | Тип |
|---|---|
| `feed_id` | `int32` |
| `item_id` | `int32` |
| `score` | `float32` |

Score — это blend of within-feed percentile ranks. Это не вероятность и не обязан быть в диапазоне `[0, 1]` после любых будущих изменений, но в текущей реализации percentile blend обычно лежит в `[0, 1]`.

В ODS загружается только этот Parquet. Feature caches, `.cbm`, JSON и логи в соревнование не загружаются.

### 15.2. `validation_v4.json`

Отчёт содержит:

- версию и название метрики;
- число Train/Val кандидатов и лент;
- запрошенную долю Train и фактическую долю выбранных parts;
- количество выбранных/всего Train parts;
- индивидуальный NDCG@30 каждой модели;
- выбранные blend weights;
- итоговый full-Val NDCG@30;
- результат V3.1 feature ablation;
- разницу между лучшим full-history ranker и V3.1 feature set;
- статус position-aware эксперимента и число marginalization bins;
- список моделей и их feature columns;
- информацию о GPU devices и refit.

Для оценки Advanced History смотрите:

```json
{
  "advanced_history_ablation": {
    "v3_1_feature_set_ndcg_at_30": 0.0,
    "full_history_model_scores": {},
    "best_full_history_ranker": "...",
    "feature_set_delta_best_full_minus_v3_1": 0.0
  }
}
```

Если `feature_set_delta_best_full_minus_v3_1 > 0`, лучший расширенный history ranker превысил контрольную модель на этом holdout. Если значение отрицательное — новые признаки в этой конфигурации не дали прироста или ухудшили качество.

Для position experiment смотрите:

```json
{
  "position_bias_experiment": {
    "enabled": true,
    "train_feature": "position_percentile",
    "marginalization_bins": 8,
    "score": 0.0
  }
}
```

Сам по себе `enabled: true` означает, что position model была обучена. Это не означает, что она вошла в ансамбль: проверяйте `selected_blend_weights`.

### 15.3. `models/config.json`

Это конфигурация для `predict.py`. Она содержит:

- список выбранных моделей;
- имена `.cbm` файлов;
- веса ансамбля;
- тип модели (`ranker` или `classifier`);
- feature columns каждой модели;
- признак `position_aware` и число marginalization bins;
- метрику на Val и настройки sampling;
- информацию, что Test prediction должно быть полным.

Prediction использует только модели, у которых вес положительный.

### 15.4. Лог

`avito_v4_03pct_run.log` сохраняет полный stdout/stderr подпроцесса. Notebook показывает компактный прогресс по этапам, но полный лог остаётся доступен для диагностики.

---

## 16. Проверка submission

`avito_rank/predict.py`:

1. потоково читает `sample_submission.parquet` и считает fingerprint пар;
2. потоково обрабатывает Test и записывает предсказания во временный Parquet;
3. проверяет, что score конечны и приведены к `float32`;
4. проверяет количество выходных строк;
5. сравнивает количество и два order-independent 64-bit fingerprint агрегата пар `(feed_id, item_id)` с шаблоном;
6. при несовпадении удаляет потенциально некорректный output и выдаёт ошибку;
7. при совпадении атомарно переименовывает временный Parquet в конечный файл.

Fingerprint обеспечивает надёжную практическую проверку соответствия ключей, но это не математическое доказательство точного set equality: как и любая hash-проверка, теоретически она может иметь коллизии. При нормальном использовании риск пренебрежимо мал.

---

## 17. Как анализировать результаты и улучшать решение

После каждого запуска сохраняйте следующие показатели:

| Что сравнивать | Где смотреть |
|---|---|
| Public score | Leaderboard ODS |
| Full-Val NDCG@30 | `selected_full_val_ndcg_at_30` в `validation_v4.json` |
| Каждая модель по отдельности | `individual_model_ndcg_at_30` |
| Вес каждой модели | `selected_blend_weights` |
| Полезность Advanced History | `advanced_history_ablation` |
| Полезность position-aware model | `position_bias_experiment` + blend weights |
| Реальный объём Train | `train_candidates`, `train_feeds`, `train_parts_selected` |
| Фактическая доля частей | `train_fraction_effective_by_parts` |
| Скорость и ресурсы | полный `.log` и Kaggle resource monitor |

### Рекомендуемый порядок экспериментов

1. Запустите 3% Train, полную Val и все модели V4.
2. Убедитесь, что `advanced_history_ablation` доступен и сравните старые и новые history features.
3. Проверьте индивидуальный NDCG position-aware модели и её blend weight.
4. Если memory guard проходит с запасом, выполните отдельный запуск 4% с теми же seeds/параметрами/Val.
5. Если 4% проходит и остаётся запас RAM/времени, выполните 5%.
6. Сравнивайте Public и Val отдельно: это разные временные срезы, и их абсолютные значения не обязаны совпадать.
7. Не меняйте сразу sampling, features, loss, depth и blend weights одновременно — иначе невозможно понять, что вызвало изменение результата.

### Ограничения текущего эксперимента

- Position correction основан на гипотезе равномерной позиции и не является доказанным causal correction.
- Train sampling делается по целым Parquet-part, поэтому 3/4/5% — приблизительные доли по числу частей; точная доля строк может отличаться.
- Blend weights подбираются на той же полной Val, на которой репортируется blend score; возможна переоптимизация весов под Val.
- Refit меняет обучающий набор непозиционных моделей на Train + Val после выбора весов; их итоговое качество на Public нужно проверять фактически.
- Position model не получает Val labels при обучении и не refit-ится на Val, так как `pos` там отсутствует.
- Полный Test inference потоковый, однако его фактическое время зависит от чтения Parquet, embeddings, размера лент и числа выбранных моделей.
- Доля Train сама по себе не гарантирует улучшения: увеличение количества примеров может и улучшить, и ухудшить score при изменении временной смеси или ограниченном времени обучения.

---

## 18. Проверки, выполненные при подготовке V4

В проекте есть тесты для:

- расчёта признаков и проверки размеров;
- обработки отсутствующих embedding indices;
- корректной матрицы candidate-to-history similarity;
- исключения sentinel values из агрегатов similarity;
- position feature и midpoint marginalization;
- временно стратифицированного вложенного выбора Train parts;
- непрерывности feed groups;
- NDCG@30 и tie-break (negative-before-positive);
- within-feed rank percentile и blend;
- Parquet row-group/batch streaming;
- training orchestration и CatBoost smoke/integration на небольших синтетических данных.

Команды проверки из корня проекта:

```bash
python -m compileall -q .
python -m pytest -q
```

В проверочной среде `python -m pytest -q` проходит 20 тестов. Используйте именно `python -m pytest`, чтобы гарантировать, что корень проекта добавляется в `sys.path`.

**Что не подтверждено этими тестами:** полноценное обучение на всех настоящих competition Parquet, длительность V4 на реальном Kaggle T4 × 2, пиковая RAM/VRAM и фактическое значение NDCG. До первого полного запуска эти характеристики неизвестны.

---

## 19. Краткая памятка

**Для первого запуска:**

- подключить competition Dataset;
- подключить Dataset с кодом V4;
- открыть `kaggle_notebook_v4.ipynb`;
- выбрать GPU T4 × 2;
- оставить `TRAIN_FRACTION = 0.03`, `VAL_FRACTION = 1.0`;
- нажать Run All.

**После завершения скачать:**

1. `submission_v4_03pct.parquet` — для ODS;
2. `validation_v4.json` — для оценки моделей и абляций;
3. `avito_v4_03pct_run.log` — для диагностики.

**Не загружать в ODS:** кэш features, модели `.cbm`, `config.json` или лог.

**Основной принцип проекта:** полный Test, полная Val, Train sampling по целым временно распределённым частям, сравнение моделей на общей метрике NDCG@30 и включение в ансамбль только тех моделей, которые помогают на Val.

## 20. Разработка, тесты и публикация проекта

Для локальной проверки установите проект с development-зависимостями:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
```

В репозиторий GitHub следует добавлять исходный код, тесты, Kaggle Notebook, конфигурацию зависимостей и эту документацию. Исходный датасет соревнования, embeddings, локальные feature caches, обученные модели и файлы submission не входят в репозиторий. Они должны оставаться в Kaggle Dataset или локальном хранилище, в соответствии с правилами соревнования.

Перед публикацией проверьте, что в коммит не попали API-токены, файлы авторизации Kaggle, `.env`, приватные ключи и пользовательские данные. `.gitignore` исключает типовые файлы данных, результатов, моделей, логов и учётных данных, но перед `git push` всё равно просмотрите `git status`.
