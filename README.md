# Прогнозирование стоимости аренды квартиры
Bариант 34. Целевая переменная — rent_rub (месячная стоимость аренды, ₽). Метрики — R^2, MAE, RMSE.

## Окружение

Python 3.14.3. Установка зависимостей из корня репозитория:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Jupyter запускается из корня репозитория, чтобы работал import modules:

    python -m jupyter lab

## Данные

Папка data/ не отслеживается гитом. Перед запуском положите выданные файлы в data/raw:

    data/raw/rent_v34.csv
    data/raw/data_description_v34.md

data/interim и data/processed создают ноутбуки. Ноутбук 01 сохраняет сырую тестовую выборку в data/interim/test.csv до какой-либо обработки — inference.py подаёт в модель именно этот файл.

## Порядок запуска

| Шаг | Ноутбук | Что делает |
|---:|---|---|
| 1 | notebooks/01_datapreparation.ipynb | Проверяет формат, чистит целевую переменную, удаляет дубли, делит данные на train, validation и test |
| 2 | notebooks/02_feature_engineering.ipynb | Аудит train: распределения, корреляции, аномалии, связь цены с признаками |
| 3 | notebooks/03_preprocessing.ipynb | Собирает Pipeline предобработки, обучает его на train и сохраняет артефакты |
| 4 | notebooks/04_modeling.ipynb | Подбирает гиперпараметры, сравнивает модели, анализирует остатки и сохраняет лучшую модель |

Все ноутбуки исполняются сверху вниз в указанном порядке. RANDOM_STATE = 42.

## Инференс

Команда запускается из корня репозитория:

    python inference.py --test_path data/interim/test.csv

Скрипт загружает models/best_model.joblib и сырой CSV, получает прогнозы, считает R^2, MAE и RMSE на всём тесте и сохраняет рядом с тестовым файлом:

| Файл | Содержимое |
|---|---|
| test_predicts.csv | та же тестовая выборка с дополнительной колонкой predict |
| test_metrics.txt | одна строка `R2=...|MAE=...|RMSE=...` |

Можно передать другой путь к модели:

    python inference.py --test_path path/to/test.csv --model_path models/best_model.joblib

## Структура репозитория

| Путь | Назначение |
|---|---|
| README.md | инструкция запуска и описание файлов |
| requirements.txt | точные версии библиотек |
| inference.py | прогноз на сырой тестовой выборке и метрики |
| TASK.md | текст задания |
| notebooks/ | ноутбуки подготовки данных и моделирования |
| modules/data.py | загрузка CSV, типы, очистка целевой переменной |
| modules/outliers.py | обработка аномалий площади и этажей |
| modules/preprocessing.py | кастомные трансформеры и сборка Pipeline |
| modules/importance.py | метрики, permutation importance, group drop-column |
| modules/plots.py | оформление графиков |
| models/best_model.joblib | лучший Pipeline: предобработка и Ridge |
| models/preprocessor.joblib | полный препроцессор из ноутбука 03 |
| data/raw/ | исходные файлы варианта, не в гите |
| data/interim/ | сырые train, validation, test и результаты инференса, не в гите |
| data/processed/ | подготовленные train и validation для моделирования, не в гите |

## Результат

Выбрана Ridge с alpha 0.01 на log1p(rent_rub) с нелинейными признаками площади и флагами дорогих районов и ремонтов, 57 признаков.

| Выборка | R^2 | MAE, ₽ | RMSE, ₽ |
|---|---:|---:|---:|
| Test | 0.917061 | 2 890.03 | 4 154.11 |
