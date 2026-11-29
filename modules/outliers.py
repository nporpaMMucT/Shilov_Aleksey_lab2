"""Обработка логических выбросов в объявлениях об аренде квартир."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Исправляет логические ошибки в площадях и этажности.

    - total_area > 300: восстанавливается knn моделью, обученной на нормальных строках.
      Признаки knn: living_area, kitchen_area,
      ceiling_height, floors_total, floor, max_tenants, balcony,
      house_type, rooms.
    - living_area > total_area: по типичной доле living_area / total_area;
    - living_area + kitchen_area > total_area: приводим компоненты
      к типичному соотношению
    - floors_total = 0 и floor > floors_total: этажность по соседям: house_type + десятилетие постройки + elevator,
      затем house_type + elevator, затем house_type, затем общая медиана.
    """

    REQUIRED_COLUMNS = (
        "house_type",
        "year_built",
        "floors_total",
        "floor",
        "elevator",
        "rooms",
        "total_area",
        "living_area",
        "kitchen_area",
        "ceiling_height",
        "max_tenants",
        "balcony",
    )

    NUMERIC_INPUT_COLUMNS = (
        "year_built",
        "floors_total",
        "floor",
        "total_area",
        "living_area",
        "kitchen_area",
        "ceiling_height",
        "max_tenants",
        "balcony",
    )

    TOTAL_AREA_NUMERIC_FEATURES = (
        "living_area",
        "kitchen_area",
        "ceiling_height",
        "floors_total",
        "floor",
        "max_tenants",
        "balcony",
    )

    TOTAL_AREA_CATEGORICAL_FEATURES = (
        "house_type",
        "rooms",
    )

    FLAG_COLUMNS = (
        "area_reconstructed",
        "floors_total_reconstructed",
        "floor_set_missing",
    )

    def __init__(
        self,
        large_area_threshold: float = 300.0,
        knn_neighbors: int = 10,
        min_group_size: int = 5,
        floor_tolerance: int = 3,
        min_component_share_ratio: float = 0.7,
    ):
        if large_area_threshold <= 0:
            raise ValueError("large_area_threshold должен быть больше 0")
        if knn_neighbors < 1:
            raise ValueError("knn_neighbors должен быть не меньше 1")
        if min_group_size < 1:
            raise ValueError("min_group_size должен быть не меньше 1")
        if floor_tolerance < 0:
            raise ValueError("floor_tolerance не может быть отрицательным")
        if not 0 < min_component_share_ratio <= 1:
            raise ValueError(
                "min_component_share_ratio должен быть в диапазоне (0, 1]"
            )

        self.large_area_threshold = large_area_threshold
        self.knn_neighbors = knn_neighbors
        self.min_group_size = min_group_size
        self.floor_tolerance = floor_tolerance
        self.min_component_share_ratio = min_component_share_ratio

    def fit(self, X, y=None):
        """Считает доли площадей и медианы этажности только на train."""
        data = self._validate_frame(X)
        data = self._coerce_numeric_columns(data.copy())
        self.feature_names_in_ = list(data.columns)

        # ТОЛЬКО TRAAAAAAAAAAIN
        self._fit_area_statistics(data)
        self._fit_floors_statistics(data)
        self._fit_total_area_model(data)

        return self

    def transform(self, X):
        """Применяет исправления, не меняя число строк."""
        data = self._validate_frame(X).copy()
        data = self._coerce_numeric_columns(data)

        self._init_flags(data)
        self._mark_area_issues(data)

        # порядок важно сохранить:
        # сначала площадь, затем суммы компонент площади, потом этажи
        self._fix_large_total_area(data)
        self._fix_zero_areas(data)
        self._fix_living_area_above_total(data)
        self._fix_area_sum_above_total(data)
        self._fix_area_sum_below_typical(data)
        self._fix_floors_total_and_floor(data)

        return data

    def _fit_area_statistics(self, data: pd.DataFrame) -> None:
        """Считает типичные доли площадей на нормальных строках train."""
        valid_total_area_mask = ( # нормальные строки
            data["total_area"].notna()
            & (data["total_area"] > 0)
            & (data["total_area"] <= self.large_area_threshold)
        )
        component_sum = data["living_area"] + data["kitchen_area"]

        
        living_share_mask = (
            valid_total_area_mask
            & data["living_area"].notna()
            & (data["living_area"] <= data["total_area"])
        )
        living_share_data = data.loc[living_share_mask].copy()
        living_share_data["rooms_count"] = self._rooms_count( # кол-во комнат посредством перевода из строк в числа
            living_share_data["rooms"]
        )
        living_share_data["living_share"] = (
            living_share_data["living_area"] / living_share_data["total_area"]
        )

        self.living_area_share_overall_ = float(
            living_share_data["living_share"].median()
        )
        self.living_share_by_rooms_count_ = ( # соотношение жилой площади по комнатам
            living_share_data.groupby(
                "rooms_count",
                observed=True,
            )["living_share"]
            .median()
        )

        kitchen_share_mask = (
            valid_total_area_mask
            & data["kitchen_area"].notna()
            & (data["kitchen_area"] <= data["total_area"])
        )
        kitchen_share_data = data.loc[kitchen_share_mask].copy()
        kitchen_share_data["rooms_count"] = self._rooms_count(
            kitchen_share_data["rooms"]
        )
        kitchen_share_data["kitchen_share"] = (
            kitchen_share_data["kitchen_area"] / kitchen_share_data["total_area"]
        )
        self.kitchen_share_overall_ = float(
            kitchen_share_data["kitchen_share"].median()
        )
        self.kitchen_share_by_rooms_count_ = ( # соотношение площади кухни по кол-ву комнат
            kitchen_share_data.groupby(
                "rooms_count",
                observed=True,
            )["kitchen_share"]
            .median()
        )

        component_share_mask = ( 
            valid_total_area_mask
            & data["living_area"].notna()
            & data["kitchen_area"].notna()
            & (component_sum > 0)
            & (component_sum <= data["total_area"])
        )
        component_share_data = data.loc[component_share_mask].copy()
        component_share_data["house_type_key"] = (
            component_share_data["house_type"].astype("string")
        )
        component_share_data["rooms_count"] = self._rooms_count(
            component_share_data["rooms"]
        )
        component_share_data["component_share"] = (
            (
                component_share_data["living_area"]
                + component_share_data["kitchen_area"]
            )
            / component_share_data["total_area"]
        )

        self.component_share_overall_ = float(
            component_share_data["component_share"].median()
        )
        self.component_share_by_house_type_ = ( # группииуем отношение компонент к общей плошади по типу дома
            component_share_data.groupby(
                "house_type_key",
                observed=True,
            )["component_share"]
            .median()
        )
        self.component_share_by_rooms_count_ = ( # по кол-ву комнат
            component_share_data.groupby(
                "rooms_count",
                observed=True,
            )["component_share"]
            .median()
        )

        
        component_share_group_statistics = ( # по кол-ву комнат и по типу дома
            component_share_data.groupby(
                ["house_type_key", "rooms_count"],
                observed=True,
            )["component_share"]
            .agg(["median", "count"])
        )
        self.component_share_by_house_type_rooms_count_ = (
            component_share_group_statistics
        )

    def _fit_floors_statistics(self, data: pd.DataFrame) -> None:
        """Считает медианы этажности по группам домов на train."""
        valid_floors_mask = data["floors_total"] > 0
        floors_data = data.loc[
            valid_floors_mask,
            ["house_type", "year_built", "elevator", "floors_total"],
        ].copy()

        floors_data["house_type_key"] = floors_data["house_type"].astype("string")
        floors_data["elevator_key"] = floors_data["elevator"].astype("string")
        floors_data["decade_built"] = self._make_decade(floors_data["year_built"])

        self.floors_total_overall_median_ = float(
            floors_data["floors_total"].median()
        )

        self.floors_total_by_house_type_ = (
            floors_data.groupby("house_type_key", observed=True)["floors_total"] # медиана этажей по типу дома
            .median()
        )
        self.floors_total_by_house_type_elevator_ = (
            floors_data.groupby(
                ["house_type_key", "elevator_key"],
                observed=True,
            )["floors_total"]
            .median()
        )

        # для точной группы исключаются строки без года постройки
        # decade_built = -1 означает, что год неизвестен.
        floors_with_decade = floors_data.loc[floors_data["decade_built"] >= 0]
        group_statistics = (
            floors_with_decade.groupby(
                ["house_type_key", "decade_built", "elevator_key"],
                observed=True,
            )["floors_total"]
            .agg(["median", "count"])
        )
        self.floors_total_group_median_ = group_statistics["median"]
        self.floors_total_group_count_ = group_statistics["count"]

    def _fit_total_area_model(self, data: pd.DataFrame) -> None:
        """Обучает KNN на нормальных строках для восстановления total_area."""
        # обучается только на валидных строках
        normal_total_area_mask = (
            data["total_area"].notna()
            & (data["total_area"] <= self.large_area_threshold)
        )
        normal_total_area = data.loc[normal_total_area_mask].copy()

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ])

        total_area_preprocessor = ColumnTransformer([
            (
                "numeric",
                numeric_pipeline,
                list(self.TOTAL_AREA_NUMERIC_FEATURES),
            ),
            (
                "categorical",
                categorical_pipeline,
                list(self.TOTAL_AREA_CATEGORICAL_FEATURES),
            ),
        ])

        self.total_area_model_ = Pipeline([
            ("preprocess", total_area_preprocessor),
            (
                "knn",
                KNeighborsRegressor(
                    n_neighbors=self.knn_neighbors,
                    weights="distance",
                ),
            ),
        ])
        self.total_area_model_.fit(
            normal_total_area[
                list(self.TOTAL_AREA_NUMERIC_FEATURES)
                + list(self.TOTAL_AREA_CATEGORICAL_FEATURES)
            ],
            normal_total_area["total_area"],
        )

    def _mark_area_issues(self, data: pd.DataFrame) -> None:
        """Ставит общий флаг, если площади были логически противоречивы."""
        component_sum = data["living_area"] + data["kitchen_area"]
        both_components_present = (
            data["living_area"].notna()
            & data["kitchen_area"].notna()
        )
        total_area_positive = data["total_area"].gt(0)

        actual_component_share = (
            component_sum / data["total_area"].replace(0, np.nan)
        )
        expected_component_share = self._component_share_for_rows(data)

        component_share_too_low = (
            both_components_present
            & total_area_positive
            & expected_component_share.notna()
            & actual_component_share.notna()
            & (
                actual_component_share
                < expected_component_share * self.min_component_share_ratio
            )
        )

        zero_area_mask = (
            data["living_area"].eq(0)
            | data["kitchen_area"].eq(0)
        )

        invalid_area_mask = (
            (data["total_area"] > self.large_area_threshold)
            | (data["living_area"] > data["total_area"])
            | (component_sum > data["total_area"])
            | component_share_too_low
            | zero_area_mask
        ).fillna(False)

        data.loc[invalid_area_mask, "area_reconstructed"] = 1

    def _fix_large_total_area(self, data: pd.DataFrame) -> None:
        """Восстанавливает total_area > 300 с помощью KNN-модели."""
        large_area_mask = data["total_area"] > self.large_area_threshold
        if not large_area_mask.any():
            return

        feature_columns = (
            list(self.TOTAL_AREA_NUMERIC_FEATURES)
            + list(self.TOTAL_AREA_CATEGORICAL_FEATURES)
        )
        predicted_total_area = self.total_area_model_.predict(
            data.loc[large_area_mask, feature_columns]
        )

        # проверка предсказания knn, чтоб он не выходил за пределы нормы
        known_component_sum = (
            data["living_area"].fillna(0)
            + data["kitchen_area"].fillna(0)
        )
        predicted_total_area = np.maximum(
            predicted_total_area,
            known_component_sum.loc[large_area_mask].to_numpy(),
        )

        data.loc[large_area_mask, "total_area"] = predicted_total_area

    def _fix_zero_areas(self, data: pd.DataFrame) -> None:
        """Заменяет нулевые living_area и kitchen_area типичными долями."""
        zero_living_area = data["living_area"].eq(0)
        zero_kitchen_area = data["kitchen_area"].eq(0)

        if not zero_living_area.any() and not zero_kitchen_area.any():
            return

        total_area_positive = data["total_area"].gt(0)
        living_share = self._living_share_for_rows(data)
        kitchen_share = self._kitchen_share_for_rows(data)

        living_area_to_fix = zero_living_area & total_area_positive
        kitchen_area_to_fix = zero_kitchen_area & total_area_positive

        data.loc[living_area_to_fix, "living_area"] = (
            data.loc[living_area_to_fix, "total_area"]
            * living_share.loc[living_area_to_fix]
        )
        data.loc[kitchen_area_to_fix, "kitchen_area"] = (
            data.loc[kitchen_area_to_fix, "total_area"]
            * kitchen_share.loc[kitchen_area_to_fix]
        )

        # если нет общей площади - восстановить компоненты не получится
        data.loc[zero_living_area & ~total_area_positive, "living_area"] = np.nan
        data.loc[zero_kitchen_area & ~total_area_positive, "kitchen_area"] = np.nan

    def _fix_living_area_above_total(self, data: pd.DataFrame) -> None:
        """Восстанавливает living_area, если она больше total_area."""
        invalid_living_area_mask = data["living_area"] > data["total_area"]
        if not invalid_living_area_mask.any():
            return

        living_share = self._living_share_for_rows(data)
        data.loc[invalid_living_area_mask, "living_area"] = (
            data.loc[invalid_living_area_mask, "total_area"]
            * living_share.loc[invalid_living_area_mask]
        )

    def _fix_area_sum_above_total(self, data: pd.DataFrame) -> None:
        """Согласует сумму жилой и кухонной площади с общей площадью."""
        component_sum = data["living_area"] + data["kitchen_area"]
        both_components_present = (
            data["living_area"].notna()
            & data["kitchen_area"].notna()
        )
        sum_above_total = component_sum > data["total_area"]
        rows_to_adjust = sum_above_total & both_components_present

        if not rows_to_adjust.any():
            return

        component_share = self._component_share_for_rows(data)
        target_component_sum = data["total_area"] * component_share

        rows_to_adjust = (
            rows_to_adjust
            & target_component_sum.notna()
            & (target_component_sum > 0)
        )

        # если жилая площадь уже помещается в типичную сумму компонент,
        # оставляем её и пересчитываем только кухню.
        keep_living_mask = (
            rows_to_adjust
            & (data["living_area"] <= target_component_sum)
        )

        # если даже одна жилая площадь больше типичной суммы компонент,
        # масштабируем обе площади пропорционально.
        scale_both_mask = rows_to_adjust & ~keep_living_mask

        data.loc[keep_living_mask, "kitchen_area"] = (
            target_component_sum.loc[keep_living_mask]
            - data.loc[keep_living_mask, "living_area"]
        )

        scale_factor = (
            target_component_sum.loc[scale_both_mask]
            / component_sum.loc[scale_both_mask]
        )
        data.loc[scale_both_mask, "living_area"] = (
            data.loc[scale_both_mask, "living_area"] * scale_factor
        )
        data.loc[scale_both_mask, "kitchen_area"] = (
            data.loc[scale_both_mask, "kitchen_area"] * scale_factor
        )

    def _fix_area_sum_below_typical(self, data: pd.DataFrame) -> None:
        """Увеличивает компоненты, если их сумма сильно ниже типичной доли."""
        component_sum = data["living_area"] + data["kitchen_area"]
        both_components_present = (
            data["living_area"].notna()
            & data["kitchen_area"].notna()
        )
        total_area_positive = data["total_area"].gt(0)

        component_share = (
            component_sum / data["total_area"].replace(0, np.nan)
        )
        expected_component_share = self._component_share_for_rows(data)

        rows_to_adjust = (
            both_components_present
            & total_area_positive
            & (component_sum > 0)
            & expected_component_share.notna()
            & component_share.notna()
            & (
                component_share
                < expected_component_share * self.min_component_share_ratio
            )
        )

        if not rows_to_adjust.any():
            return

        target_component_sum = (
            data["total_area"] * expected_component_share
        )
        scale_factor = (
            target_component_sum.loc[rows_to_adjust]
            / component_sum.loc[rows_to_adjust]
        )

        data.loc[rows_to_adjust, "living_area"] = (
            data.loc[rows_to_adjust, "living_area"] * scale_factor
        )
        data.loc[rows_to_adjust, "kitchen_area"] = (
            data.loc[rows_to_adjust, "kitchen_area"] * scale_factor
        )
        data.loc[rows_to_adjust, "area_reconstructed"] = 1

    def _fix_floors_total_and_floor(self, data: pd.DataFrame) -> None:
        """Восстанавливает этажность по соседям и убирает противоречия."""
        expected_floors_total = self._expected_floors_total_for_rows(data)

        floors_total_zero = data["floors_total"].eq(0)
        floors_total_missing = data["floors_total"].isna()
        floor_above_total = data["floor"] > data["floors_total"]
        invalid_floors_mask = (
            floors_total_zero
            | floors_total_missing
            | floor_above_total
        )

        if not invalid_floors_mask.any():
            return

        # если этаж не сильно выше ожидаемой этажности, ошибка скорее всего в этажности дома
        floor_is_plausible = (
            data["floor"] <= expected_floors_total + self.floor_tolerance
        )
        keep_floor_mask = invalid_floors_mask & floor_is_plausible
        drop_floor_mask = invalid_floors_mask & ~floor_is_plausible

        corrected_floors_total = pd.concat(
            [
                data["floors_total"],
                expected_floors_total,
                data["floor"],
            ],
            axis=1,
        ).max(axis=1)

        data.loc[keep_floor_mask, "floors_total"] = (
            corrected_floors_total.loc[keep_floor_mask]
            .round()
            .astype("Int64")
        )

        # если этаж явно выше соседей, ошибка скорее всего в этаже
        data.loc[drop_floor_mask, "floor"] = np.nan
        corrected_without_floor = pd.concat(
            [
                data["floors_total"],
                expected_floors_total,
            ],
            axis=1,
        ).max(axis=1)
        data.loc[drop_floor_mask, "floors_total"] = (
            corrected_without_floor.loc[drop_floor_mask]
            .round()
            .astype("Int64")
        )

        data.loc[invalid_floors_mask, "floors_total_reconstructed"] = 1
        data.loc[drop_floor_mask, "floor_set_missing"] = 1

    def _component_share_for_rows(self, data: pd.DataFrame) -> pd.Series:
        """Возвращает типичную долю компонент площади для каждой строки.

        Иерархия:
        1. house_type + rooms_count, если группа достаточно большая;
        2. rooms_count;
        3. house_type;
        4. общая медиана.
        """
        house_type_keys = data["house_type"].astype("string")
        rooms_count = self._rooms_count(data["rooms"])

        share = pd.Series(
            self.component_share_overall_,
            index=data.index,
            dtype="float64",
        )

        share_by_house_type = house_type_keys.map(
            self.component_share_by_house_type_
        )
        share = share_by_house_type.fillna(share)

        share_by_rooms_count = rooms_count.map(
            self.component_share_by_rooms_count_
        )
        share = share_by_rooms_count.fillna(share)

        group_keys = list(zip(house_type_keys, rooms_count))
        group_median = (
            self.component_share_by_house_type_rooms_count_["median"]
            .reindex(group_keys)
            .to_numpy()
        )
        group_count = (
            self.component_share_by_house_type_rooms_count_["count"]
            .reindex(group_keys)
            .to_numpy()
        )
        use_group = (
            pd.Series(group_count, index=data.index)
            .ge(self.min_group_size)
            .fillna(False)
        )
        share = share.where(
            ~use_group,
            pd.Series(group_median, index=data.index),
        )

        return share

    def _living_share_for_rows(self, data: pd.DataFrame) -> pd.Series:
        """Возвращает долю жилой площади с поправкой на число комнат."""
        rooms_count = self._rooms_count(data["rooms"])
        share_by_rooms_count = rooms_count.map(
            self.living_share_by_rooms_count_
        )
        return share_by_rooms_count.fillna(self.living_area_share_overall_)

    def _kitchen_share_for_rows(self, data: pd.DataFrame) -> pd.Series:
        """Возвращает долю кухни с поправкой на число комнат."""
        rooms_count = self._rooms_count(data["rooms"])
        share_by_rooms_count = rooms_count.map(
            self.kitchen_share_by_rooms_count_
        )
        return share_by_rooms_count.fillna(self.kitchen_share_overall_)

    def _expected_floors_total_for_rows(self, data: pd.DataFrame) -> pd.Series:
        """Возвращает ожидаемую этажность по иерархии групп."""
        expected_floors_total = pd.Series(
            self.floors_total_overall_median_,
            index=data.index,
            dtype="float64",
        )

        house_type_keys = data["house_type"].astype("string")
        elevator_keys = data["elevator"].astype("string")
        decade_values = self._make_decade(data["year_built"])

        # Уровень 1: тип дома.
        by_house_type = house_type_keys.map(self.floors_total_by_house_type_)
        expected_floors_total = by_house_type.fillna(expected_floors_total)

        # Уровень 2: тип дома + лифт.
        house_type_elevator_keys = list(zip(house_type_keys, elevator_keys))
        by_house_type_elevator = self.floors_total_by_house_type_elevator_.reindex(
            house_type_elevator_keys
        ).to_numpy()
        expected_floors_total = pd.Series(
            by_house_type_elevator,
            index=data.index,
        ).fillna(expected_floors_total)

        # Уровень 3: тип дома + десятилетие + лифт, но только если
        # в группе достаточно наблюдений.
        decade_keys = list(zip(house_type_keys, decade_values, elevator_keys))
        by_decade = self.floors_total_group_median_.reindex(decade_keys).to_numpy()
        decade_group_size = self.floors_total_group_count_.reindex(decade_keys).to_numpy()

        use_decade_group = (
            pd.Series(decade_group_size, index=data.index)
            .ge(self.min_group_size)
            .fillna(False)
        )
        expected_floors_total = expected_floors_total.where(
            ~use_decade_group,
            pd.Series(by_decade, index=data.index),
        )

        return expected_floors_total

    @staticmethod
    def _rooms_count(rooms: pd.Series) -> pd.Series:
        """Переводит текст rooms в число комнат; студия = 0."""
        rooms_text = rooms.astype("string")
        rooms_count = (
            rooms_text
            .str.extract(r"(\d+)", expand=False)
            .astype("float64")
        )
        is_studio = rooms_text.str.contains("студия", case=False, na=False)
        return rooms_count.mask(is_studio, 0.0)

    @staticmethod
    def _make_decade(year_built: pd.Series) -> pd.Series:
        """Переводит год постройки в десятилетие; пропуск года = -1."""
        year_text = (
            year_built.astype("string")
            .str.strip()
            .str.replace(" ", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        year_number = pd.to_numeric(year_text, errors="coerce")
        return ((year_number // 10) * 10).fillna(-1).astype("int64")

    def _init_flags(self, data: pd.DataFrame) -> None:
        """Создаёт бинарные флаги исправлений, сохраняя уже выставленные."""
        for column in self.FLAG_COLUMNS:
            if column in data.columns:
                data[column] = data[column].fillna(0).astype("int8")
            else:
                data[column] = np.int8(0)

    def _coerce_numeric_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Приводит числовые колонки к числу после перемешивания значений."""
        for column in self.NUMERIC_INPUT_COLUMNS:
            data[column] = (
                pd.to_numeric(data[column], errors="coerce")
                .astype("float64")
            )
        return data

    def _validate_frame(self, X) -> pd.DataFrame:
        """Проверяет, что на вход пришёл DataFrame с нужными колонками."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("OutlierHandler ожидает pandas DataFrame")

        missing_columns = set(self.REQUIRED_COLUMNS) - set(X.columns)
        if missing_columns:
            raise ValueError(
                "В OutlierHandler не хватает колонок: "
                f"{sorted(missing_columns)}"
            )

        return X
