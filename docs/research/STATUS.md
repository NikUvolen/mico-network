# STATUS.md — Текущее состояние проекта `mico-network`

Этот файл предназначен для передачи контекста между AI-агентами (Codex, Google Antigravity и др.) и фиксации проверяемых фактов о состоянии репозитория.

## Текущий этап

- **Этап:** P1.2 — Интеграция внешнего научного датасета (**завершён**).
- **Следующий этап:** P2 — Построение графов и базовый сетевой анализ (ожидает согласования исследователем; **не начинать автоматически**, платные API-запросы не запускать до отдельного подтверждения).
- **Дата обновления:** 2026-12-10
- **Контрольный коммит P0:** `e95b3b290b6c49d3ea78c977f5c42b958b9c13bc`
- **Контрольный коммит P1:** `3b0fc397479dcf13471d8e9aa8e9b37f9f120194`

## Состояние этапа P1.2

- **Внешний научный benchmark (`data/external/al-cpl/` и `data/processed/al_cpl/`):**
  - Выбран **AL-CPL Dataset** (`harrylclc/AL-CPL-dataset`, commit `11397eaa3ea01c5e06fefcfc1c02a84f21164081`, лицензия `CC BY-NC-SA 4.0`).
  - LectureBank (`Yale-LILY/LectureBank`, commit `b237565...`) отклонён как основной эталон из-за отсутствия файла лицензии в репозитории, 6 циклов / 12 двунаправленных рёбер (`is_DAG=False`), 410 дубликатов, 4 противоречий и 829 строк с несуществующими ID `210..211`.
  - Импорт выполнен скриптом `src/mico_network/import_alcpl.py` без изменения исходных меток; зафиксированы SHA-256 контрольные суммы (`data/external/al-cpl/checksums.sha256`, `METADATA.json`).
  - Основной домен для быстрого эксперимента — `data_mining` (120 понятий, 826 пар: 292 `positive` [112 прямых, 180 транзитивных] и 534 `negative` [292 обратных, 242 независимых]; `is_DAG=True`, 0 дубликатов/петель/противоречий).
  - Сформированы сплиты (`seed=42`, без пересечения по неупорядоченным парам `{A, B}`): `data_mining_dev_fast.csv` (120 пар), `data_mining_eval_fast.csv` (238 пар), `data_mining_dev_full.csv` (251 пара), `data_mining_eval_full.csv` (575 пар).
- **Прикладной датасет MICO (`data/raw/cards.csv` + `data/reference/`):** сохранён полностью без удаления артефактов P1 (45 русскоязычных карточек, предварительная разметка `preliminary_agent`).
- **Модели для P2–P3 (Cloud.ru API и локальные):**
  - `TF-IDF` (локально), `intfloat/multilingual-e5-small` (локально);
  - `Qwen/Qwen3-Embedding-0.6B` (`0,854 ₽` / 1M входных), `openai/gpt-oss-120b` (`15,86 ₽` / 1M входных, `61,00 ₽` / 1M выходных), `deepseek-ai/DeepSeek-V4-Pro` (`183,00 ₽` / 1M входных, `732,00 ₽` / 1M выходных).
  - Сравнение и оценка стоимости зафиксированы в `docs/references/external-benchmarks.md`.
- **Тесты (`uv run pytest -v`):** 10 passed (`test_smoke.py`, `test_dataset.py`, `test_external_alcpl.py`).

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
uv run pytest -v
```

## Ограничения и заметки для следующего агента

- Не начинать этап P2 (реализацию embeddings, сетевых алгоритмов и симуляции) до утверждения исследователем методологии и ручной проверки разметки в `data/reference/`.
- До отдельного согласования не запускать платные запросы Cloud.ru API; ключи передавать только через переменные окружения (`CLOUDRU_API_KEY`), с кэшированием (`outputs/cache/`), лимитом `max_tokens` и учётом бюджета.
- Метаданные `topic` и `difficulty` не должны автоматически попадать во входной текст моделей семантического анализа.
- Не скачивать крупные веса моделей без предварительного обоснования.
- При работе с Gephi MCP всегда проверять `gephi_health_check` и `gephi_get_project_info`, чтобы не затронуть пользовательские проекты.
