# vibromon — система мониторинга вибрации

Учебный проект по дисциплине «Программное и аппаратное обеспечение информационных систем»
(ЛР № 1–4). Модель элемента Интернета вещей: датчик вибрации → АЦП → приём и буферизация →
предварительная обработка → шифрование → база данных.

Вариант 3: амплитуды гармоник A = (2; 1,5; 0,75) мм/с, частоты F = (0,5; 0,7; 2,4) Гц.

## Структура

| Путь | Что внутри | ЛР |
|---|---|---|
| `docs/diagrams/` | структурная и функциональная схемы, UML (Mermaid / Graphviz + PNG) | 1–4 |
| `docs/schema.dbml` | схема БД для dbdiagram.io | 1, 4 |
| `docs/tasks_trello.csv` | список задач для импорта в Trello / Jira | 1 |
| `vibromon/sensor.py` | модель датчика и нормирующего преобразователя | 2 |
| `vibromon/adc.py` | модель АЦП: квантование (ЛР 2), дискретизация и ОСШ (ЛР 3) | 2, 3 |
| `vibromon/buffer.py` | кольцевой буфер отсчётов | 2 |
| `vibromon/config.py` | параметры системы, таблица вариантов, проверка параметров | 2, 3 |
| `vibromon/acquisition.py` | приём данных, синхронизация выборки, пакетная выдача из буфера | 2, 3 |
| `vibromon/filters.py` | EMA, SMA, КИХ-фильтр, подбор N | 2 |
| `vibromon/pipeline.py`, `vibromon/plots.py` | конвейер обработки и графики | 2 |
| `scripts/experiments.py` | эксперименты и графики для отчётов | 2–4 |
| `vibromon/crypto.py` | AES-256-GCM, ключ из пароля через scrypt | 4 |
| `vibromon/storage.py` | схема SQLite и слой доступа к данным | 4 |
| `main.py` | консольная программа: полный цикл работы системы | 2–4 |
| `gui.py` | графическое окно: вариант, пароль, кнопка «Запустить», графики и записи из БД | 4 |
| `tests/` | модульные тесты (pytest), по файлу на работу | 2–4 |

## Запуск

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 17 тестов
python main.py --variant 3                            # спросит парольную фразу БД (не короче 8 символов)
python gui.py                                         # то же в графическом окне
python scripts/experiments.py --variant 3             # графики в out/
```

Диаграммы Mermaid (`*.mmd`) открываются в draw.io: «Упорядочить → Вставить → Дополнительно → Mermaid».

## Публикация на GitHub

```bash
git remote add origin https://github.com/YurinaE/Vibromon.git
git push -u origin main --tags
```
