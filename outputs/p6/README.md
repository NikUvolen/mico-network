# Данные P6

[Протокол](../../docs/research/p6-simulation.md) · [Отчёт](../../docs/research/p6-report.md) · [Параметры](../../experiments/p6/config.json) · [SHA-256](checksums.sha256)

Всё дерево относится к синтетической диагностике. Строки CSV в UTF-8. Разделитель полей — запятая, списков ID внутри поля — вертикальная черта. Пустая ячейка метрики означает неприменимость или отсутствие успеха для условного времени. При импорте задавайте тип string для полей битов, чтобы сохранить начальные нули.

| Файл | Ключ и смысл |
|---|---|
| [design/inputs.json](design/inputs.json) | Хеши каждого источника P2–P5, исходных таблиц AL-CPL и конфигурации. |
| [design/qwen3.csv](design/qwen3.csv) | Оси — упорядоченные ID, значения — косинус Qwen3. |
| [design/scenarios.csv](design/scenarios.csv) | `scenario_id` задаёт корни, старт, тип, расстояния и размер объединения потомков. G и D с одинаковым номером имеют общий старт. |
| [profiles.csv.gz](results/profiles.csv.gz) | Ключ K = (scenario_id, mode, seed). По порядку ID из qwen3.csv единица в missing_bits означает неусвоение, в correct_bits — верный потенциальный ответ. permutation задаёт порядок случайного выбора. |
| [routes.csv.gz](results/routes.csv.gz) | K + strategy. questions содержит 12 вопросов. Порядок битов здесь совпадает с порядком вопросов. correct_bits — правильность, random_bits — применение общего случайного правила. |
| [runs.csv.gz](results/runs.csv.gz) | K + strategy + budget. raw_ids — все ошибочные ответы, strict_ids — гипотезы после фильтра. Остальные поля соответствуют метрикам протокола. |
| [scenarios_mean.csv.gz](results/scenarios_mean.csv.gz) | Сценарий, режим, стратегия, бюджет и подгруппа. Сначала усреднены применимые повторы, n_seeds — размер подгруппы до исключения пропусков из условных времён. |
| [summary.csv](results/summary.csv) | Невзвешенные средние строк предыдущей таблицы по выбранному срезу. n_profiles — число профилей с учётом повторов, n_scenarios — число сценариев с повторами в срезе, n_root_scenarios — из них с корнями. |
| [paired.csv](results/paired.csv) | Разность left минус right на общих сценариях для всех десяти пар. wins, ties, losses — доли сценариев с положительной, нулевой и отрицательной разностью Root Recall. Условные времена сравниваются там, где хотя бы по одному успеху у каждой стратегии, успешные seed могут различаться. Для общего сравнения используйте first_capped и all_capped. |

Для основного результата в summary.csv выберите `scope=gaps`, `mode=A`, `subset=all`, `budget=8`. Поле `scope` также принимает all (все применимые профили), control, четыре типа пробелов и d1, d2, d3+ по ближайшему корню. Срезы пересекаются. Складывать их нельзя. В `subset=initial_error` остаются только повторы с первой ошибкой. Если подходящих повторов нет, строка отсутствует. Для D используются обозначения A, B05, B10, B15 по уровню шума. C50 и C75 относятся только к G.

## Воспроизведение из корня проекта

Нужно установленное по uv.lock окружение. При повторе replay.py создаёт временные каталоги, блокирует сетевые подключения через Python audit hook и сравнивает каждый файл design и results по SHA-256. audit.py независимо сверяет содержимое архива.

```bash
uv run --locked --offline pytest -q
PYTHONHASHSEED=123 uv run --offline --no-sync python experiments/p6/replay.py
uv run --offline --no-sync python experiments/p6/audit.py
(cd outputs/p6 && shasum -a 256 -c checksums.sha256)
```

Для сохранения собственного повтора выполните следующие команды. Назначение каждой команды должно быть новым каталогом. run пересоздаёт дизайн в памяти и проверяет его побайтно по зафиксированному в репозитории. figures и maps читают архивный результат.

```bash
work=$(mktemp -d)
uv run --offline --no-sync python experiments/run_p6.py prepare "$work/design"
PYTHONHASHSEED=42 uv run --offline --no-sync python experiments/run_p6.py run "$work/results"
diff -qr outputs/p6/design "$work/design"
diff -qr outputs/p6/results "$work/results"
uv run --offline --no-sync python experiments/p6/figures.py "$work/charts"
uv run --offline --no-sync python experiments/p6/maps.py "$work/maps"
```

## Аналитические карты

[Графики PNG и SVG](../figures/p6/charts/) · [Шесть GEXF и проект Gephi](../graphs/p6/) · [Экспорты Gephi](../figures/p6/gephi/)

Экспорт через Gephi Desktop 0.11.4, Gephi AI 1.9.0, MCP 1.26.0. Проверить gephi_health_check, список областей и текущий проект. Работать в отдельном проекте с сохранением прежнего состояния. Импортировать каждый GEXF через gephi_import_file в новую область. Название области совпадает с именем файла без расширения с пробелами вместо подчёркиваний. Сохранить координаты, размеры и цвета из файла. Не применять дополнительную раскладку или фильтры. Проверить gephi_profile_graph и gephi_visual_qa, затем применить gephi_set_preview_settings.

```json
{
  "edge.show": true, "edge.color": "#8391a5", "edge.opacity": 90,
  "edge.curved": false, "edge.thickness": 2.5, "arrow.size": 5,
  "node.opacity": 100, "node.border.width": 0.5,
  "node.label.show": true, "node.label.proportinalSize": false,
  "node.label.font": "Arial 16 Bold", "node.label.color": "#142239",
  "node.label.avoidOverlap": false, "node.label.outline.size": 4,
  "node.label.outline.opacity": 95
}
```

Для *_clean.png отключить подписи и вызвать gephi_export_png на 3840×2160. С подписями использовать gephi_export_png на 2600×1460 и gephi_export_svg. Сохранить отдельный проект через gephi_save_project. Ручной экспорт Gephi не входит в проверку численной воспроизводимости.

**Подпись к картам.** AL-CPL Data Mining, сценарии G016, G001 и G284, режим A, seed 42, восемь вопросов. Узлы — объединение двух маршрутов и истинных корней. Фиксированная сетка 210 × 135 единиц для каждой пары. Стрелки идут по порядку вопросов, номера показывают шаг. Фиолетовый обозначает истинный корень, оранжевый — иную ошибку, бирюзовый — верный ответ, серый — другое непроверенное понятие. Размеры 13, 22 и 33 обозначают непроверенное понятие, обычную проверку и гипотезу строгого фильтра. Ненумерованный фиолетовый узел — пропущенный корень. Пространственная близость не отражает сходства. Карты иллюстрируют отдельные синтетические исходы.

Данные и имена понятий производны от [AL-CPL, Liang et al., 2018](https://github.com/harrylclc/AL-CPL-dataset), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Добавлены прогнозы, подмножества, симулированные ответы и маршруты. Производные материалы AL-CPL сохраняют эти условия.
