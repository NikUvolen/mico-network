# STATUS.md — Текущее состояние проекта `mico-network`

Этот файл предназначен для передачи контекста между AI-агентами (Codex, Google Antigravity и др.) и фиксации проверяемых фактов о состоянии репозитория.

## Текущий этап

- **Этап:** P2–P4 — Векторные представления, семантические графы и сетевой анализ (**завершены**).
- **Следующий этап:** P5 — Извлечение направленных учебных предпосылок с помощью LLM и контролируемая симуляция диагностики пробелов (ожидает согласования; **не начинать автоматически**).
- **Дата обновления:** 2026-12-10
- **Контрольный коммит P0:** `e95b3b290b6c49d3ea78c977f5c42b958b9c13bc`
- **Контрольный коммит P1:** `3b0fc397479dcf13471d8e9aa8e9b37f9f120194`
- **Контрольный коммит P1.2:** `5c0d050caad57f34af985f2f5e69c59cb93c198b`
- **Контрольный коммит P2:** `ba7e4748be130bec1fa348d61a1f4db290a4da4b`
- **Контрольный коммит P3:** `eafad80193bc958e01813238e3de7d4c59145dc3`

## Состояние этапов P2–P4

- **P2 (Векторизация — `experiments/run_p2.py`):**
  - Реализованы и проверены `TF-IDF`, `intfloat/multilingual-e5-small` (локально, префикс `query: `, L2-нормирование) и `Qwen/Qwen3-Embedding-0.6B` (Cloud.ru API, L2-нормирование).
  - Матрицы сходства сохранены в `outputs/metrics/similarity/` и `outputs/embeddings/` (отдельно для MICO 45×45 и AL-CPL Data Mining 120×120); проверены симметричность, диагональ 1.0, отсутствие NaN/Inf.
  - Фактические расходы Cloud.ru API (smoke + MICO + AL-CPL): `0.003875 ₽` (лимит этапа — `5.00 ₽`; запросы к GPT-OSS и DeepSeek не выполнялись).
- **P3 (Семантические графы — `experiments/run_p3.py`):**
  - Зафиксированы сплиты MICO (`semantic_dev.csv`: 21 пара, `semantic_eval.csv`: 30 пар) и контрольные суммы (`data/processed/input_checksums.json`).
  - Построены графы `threshold`, `union_knn`, `mutual_knn`, `hybrid_knn_threshold` (параметры подобраны только на `semantic_dev`).
  - На `semantic_eval` (предварительная разметка): лучший результат `Qwen3-Embedding-0.6B` `union_knn (k=5)` и `hybrid (k=5, tau=0.34)` (`eval_f1 = 0.9302`, `Precision = 0.9524`, `Recall = 0.9091`; у `hybrid` меньше рёбер: 147 против 151 и против 320 у `threshold`).
  - На AL-CPL Data Mining выполнен отдельный анализ сходства относительно учебных предпосылок: ROC-AUC (`all_positive` vs `independent_negative`) составил `0.5138` (TF-IDF), `0.4685` (E5), `0.4824` (Qwen3), при этом прямые предпосылки имеют более высокое среднее сходство, чем транзитивные (`+0.1368` на Qwen3).
- **P4 (Сетевой анализ и визуализация Gephi — `experiments/run_p4.py` + Gephi MCP):**
  - Рассчитаны все сетевые метрики (`p4_mico_network_metrics.csv`, `p4_alcpl_semantic_network_metrics.csv`, `p4_alcpl_reference_dag_metrics.json`, `p4_top_central_nodes.json`). Кратчайшие пути для betweenness рассчитывались по топологии (`weight=None`), без использования сходства как расстояния.
  - Louvain (5 `seed` = 42..46): на MICO `Qwen3-Embedding-0.6B threshold` достиг `ARI = 0.9325`, `NMI = 0.9250`, устойчивость `1.0000`; `Qwen3 hybrid` — `ARI = 0.8129`, `NMI = 0.8411`. В Gephi `gephi_community_stability` на `qwen3_hybrid` дал `mean_stability = 0.8007` (5 устойчивых ядер, 86.7% узлов).
  - Построены и визуально проверены проекты Gephi (`p4_mico_networks.gephi`, `p4_alcpl_dag.gephi`), экспортированы PNG и SVG в `outputs/figures/` (включая транзитивно редуцированный эталонный DAG AL-CPL из всех 120 вершин и 112 рёбер).
- **Тесты (`uv run pytest -v`):** см. актуальный статус (16 тестов: `test_smoke.py`, `test_dataset.py`, `test_external_alcpl.py`, `test_p2_p4.py`).

## Состояние окружения

- **ОС:** macOS (Apple Silicon / arm64)
- **Python:** `3.14.4` (`/opt/homebrew/opt/python@3.14/bin/python3.14`)
- **Менеджер пакетов:** `uv 0.13.8`
- **Git:** `2.51.0`
- **Статус совместимости:** все требуемые библиотеки установились из готовых бинарных wheel-пакетов на Python 3.14.4 без ошибок сборки.

## Установленные библиотеки (зафиксированы в `uv.lock`)

- `networkx==3.7`
- `numpy==2.5.5`
- `pandas==3.1.2`
- `scikit-learn==1.10.0`
- `matplotlib==3.11.2`
- `sentence-transformers==6.3.0` (`torch==2.15.0`, `transformers==5.27.0`, `scipy==1.18.1`)
- `pytest==9.2.0`

*Примечание:* веса предобученных языковых моделей в рамках P0 не скачивались.

## Проверка Gephi MCP (`gephi-ai`)

- **Статус подключения:** активно и работает (при первом вызове сразу после старта Gephi соединение ещё поднималось; повторный `gephi_health_check` прошёл успешно).
- **Версии:** Gephi `0.11.4`, Gephi AI Plugin `1.9.0`, MCP server `1.26.0`, renderer `ok`.
- **Проверенный сквозной сценарий (на отдельном тестовом проекте `p0_gephi_smoke`, без изменения пользовательских проектов):**
  - `gephi_create_project` — успешно;
  - `gephi_add_nodes` (6 узлов) и `gephi_add_edges` (6 направленных рёбер) — успешно;
  - `gephi_compute_degree` (average_degree = 1.0) — успешно;
  - `gephi_compute_modularity` (modularity = 0.2083, 2 сообщества) — успешно;
  - `gephi_run_layout` (`ForceAtlas 2`, 200 итераций, `sync=true`) — успешно;
  - `gephi_size_by_ranking`, `gephi_color_by_partition`, `gephi_set_preview_settings` — успешно;
  - `gephi_save_project` -> `outputs/graphs/p0_gephi_smoke.gephi` — успешно;
  - `gephi_export_png` -> `outputs/figures/p0_gephi_smoke.png` — успешно;
  - `gephi_export_gexf` -> `outputs/graphs/p0_gephi_smoke.gexf` — успешно.
- **Доступные категории инструментов MCP `gephi-ai` (всего 119 инструментов):**
  - управление проектами и воркспейсами (`create`, `open`, `save`, `new/list/switch/duplicate/rename/delete_workspace`, `snapshot`, `undo`);
  - редактирование графа и атрибутов (`add/remove/query_nodes`, `add/remove/query_edges`, `add/edit_column`, `set/batch_set_node_attributes`, `merge_nodes`, `detect_duplicates`);
  - визуализация и укладки (`run_layout`, `community_layout`, `bipartite_layout`, `color_by_partition`, `color_by_ranking`, `size_by_ranking`, `set_preview_settings`, `visual_qa`);
  - сетевые метрики и анализ (`compute_degree`, `compute_betweenness`, `compute_pagerank`, `compute_modularity`, `community_stability`, `compute_connected_components`, `compute_clustering_coefficient`, `compute_avg_path_length`, `compute_hits`, `compute_eigenvector`, `find_shortest_path`, `extract_backbone`, `brokerage`, `compare_to_random`, `whatif`, `edge_sensitivity`);
  - фильтрация и динамика (`filter_by_degree`, `filter_by_edge_weight`, `extract_ego_network`, `extract_giant_component`, `time_slice`);
  - импорт/экспорт (`import/export_gexf`, `graphml`, `csv`, `png`, `pdf`, `svg`, `export_web_map`, `export_figure`, `export_legend`).

## Команды воспроизведения

```bash
uv sync
uv run python -m mico_network.import_alcpl
uv run python experiments/run_p2.py
uv run python experiments/run_p3.py
uv run python experiments/run_p4.py
uv run pytest -v
```

## Ограничения и заметки для следующего агента

- Не начинать этап P5 (LLM-извлечение предпосылок и симуляцию диагностики пробелов) без отдельного согласования с пользователем.
- Никогда не выводить содержимое `.env` / `CLOUDRU_API_KEY`; запросы к GPT-OSS и DeepSeek разрешены только на следующем этапе P5 с контролем бюджета.
- Метаданные `topic` и `difficulty` не должны автоматически попадать во входной текст моделей семантического анализа.
- При работе с Gephi MCP всегда проверять `gephi_health_check` и `gephi_get_project_info`, чтобы не затронуть пользовательские проекты.
