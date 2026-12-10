# STATUS.md — Текущее состояние проекта `mico-network`

Этот файл предназначен для передачи контекста между AI-агентами (Codex, Google Antigravity и др.) и фиксации проверяемых фактов о состоянии репозитория.

## Текущий этап

- **Этап:** P0 — Инициализация исследовательского проекта (**завершён**).
- **Следующий этап:** P1 — Методология, формализация данных и независимая эталонная разметка (ожидает согласования с пользователем; **не начинать автоматически**).
- **Дата обновления:** 2026-12-10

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

- Не начинать реализацию исследовательских алгоритмов до согласования методологии на этапе P1.
- Не скачивать крупные веса моделей без предварительного обоснования.
- При работе с Gephi MCP всегда проверять `gephi_health_check` и `gephi_get_project_info`, чтобы не затронуть пользовательские проекты.
