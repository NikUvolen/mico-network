# STATUS.md — Текущее состояние проекта `mico-network`

Этот файл предназначен для передачи контекста между AI-агентами (Codex, Google Antigravity и др.) и фиксации проверяемых фактов о состоянии репозитория.

## Текущий этап

- **Этап:** P1 — Методология исследования и экспериментальный датасет (**завершён**; разметка носит предварительный характер до проверки исследователем).
- **Следующий этап:** P2 — Построение графов и базовый сетевой анализ (ожидает согласования и проверки разметки исследователем; **не начинать автоматически**).
- **Дата обновления:** 2026-12-10
- **Контрольный коммит P0:** `e95b3b290b6c49d3ea78c977f5c42b958b9c13bc`

## Состояние этапа P1

- **Экспериментальный датасет (`data/raw/cards.csv`):**
  - 45 карточек: `Python` (15), `SQL` (15), `Алгоритмы и структуры данных` (15); по 5 карточек уровней `basic`, `intermediate`, `advanced` в каждой теме.
- **Предварительная разметка (`data/reference/`):**
  - `topics.csv`: 3 канонические тематические группы.
  - `semantic_relations.csv`: 51 размеченная пара из 990 возможных (`positive`: 37 [30 внутритемных, 7 межтемных; 11 без учебной предпосылки], `negative`: 14; остальные 939 пар явно считаются неразмеченными).
  - `prerequisites.csv`: 75 размеченных направленных пар из 1980 возможных (`positive`: 53 [`direct`: 40, `transitive`: 13; `within_topic`: 50, `cross_topic`: 3; с ожидаемо низкой лексико-семантической близостью: 15], `negative`: 22; ацикличность DAG подтверждена).
  - Статус разметки: `preliminary_agent` (требует ручной проверки исследователем по чек-листу `docs/research/annotation-review.md`).
- **Документация этапа P1:**
  - `docs/research/dataset-description.md`
  - `docs/research/methodology.md` (гипотезы H1–H5, метрики, ограничения, правила не-утечки и не-цикличности H5)
  - `docs/research/experiment-plan.md`
  - `docs/research/annotation-review.md`
- **Тесты (`uv run pytest -v`):** 7 passed (`tests/test_smoke.py` + `tests/test_dataset.py`).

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
uv run pytest -v
```

## Ограничения и заметки для следующего агента

- Не начинать этап P2 (реализацию embeddings, сетевых алгоритмов и симуляции) до утверждения исследователем методологии и ручной проверки разметки в `data/reference/`.
- Метаданные `topic` и `difficulty` не должны автоматически попадать во входной текст моделей семантического анализа.
- Не скачивать крупные веса моделей без предварительного обоснования.
- При работе с Gephi MCP всегда проверять `gephi_health_check` и `gephi_get_project_info`, чтобы не затронуть пользовательские проекты.
