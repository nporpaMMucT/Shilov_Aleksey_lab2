"""Преобразование признаков для модели прогнозирования аренды."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from modules.outliers import OutlierHandler

RENOVATION_MAP = {
    "нет ремонта": "без ремонта",
    "косметический ремонт": "косметический",
    "косметика": "косметический",
    "косм.": "косметический",
    "евро": "евроремонт",
    "евро-ремонт": "евроремонт",
    "дизайнерский ремонт": "дизайнерский",
    "дизайн": "дизайнерский",
    "авторский": "дизайнерский",
}

CATEGORICAL_COLUMNS = [
    "district",
    "house_type",
    "renovation",
    "furniture",
    "parking",
    "seller_type",
]

NUMERIC_COLUMNS = [
    "total_area",
    "living_area",
    "kitchen_area",
    "ceiling_height",
    "distance_to_center_km",
    "description_length",
    "photos_count",
    "max_tenants",
    "balcony",
    "floors_total",
    "floor",
    "rooms_count",
    "flat_age",
    "metro_km",
]

BINARY_COLUMNS = [
    "elevator",
    "appliances",
    "pets_allowed",
    "is_first_floor",
    "is_last_floor",
    "area_reconstructed",
    "floors_total_reconstructed",
    "floor_set_missing",
]

DROP_COLUMNS = [
    "listing_id",
    "publication_date",
    "rooms",
    "year_built",
    "metro_distance_m",
    "rent_rub",
]


class CategoryCleaner(BaseEstimator, TransformerMixin):
    """Нормализует renovation и заполняет пропуски категорий."""

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        data = X.copy()

       
        renovation_normalized = (
            data["renovation"]
            .astype("string")
            .str.strip()
            .str.lower()
            .replace(RENOVATION_MAP)
        )
        data["renovation"] = renovation_normalized.fillna("unknown")

        for column in ["district", "furniture", "parking"]:
            data[column] = data[column].astype("string").fillna("unknown")

        return data


class MissingValueFiller(BaseEstimator, TransformerMixin):
    """Заполняет числовые пропуски по статистикам train."""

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
        "description_length",
        "photos_count",
    )

    def __init__(self, min_group_size: int = 5):
        if min_group_size < 1:
            raise ValueError("min_group_size должен быть не меньше 1")
        self.min_group_size = min_group_size

    def fit(self, X, y=None):
        data = self._coerce_numeric_columns(X.copy())
        self.feature_names_in_ = list(data.columns)

        # доли нужны только для заполнения kitchen и living area
        total_area_positive = data["total_area"].gt(0)
        rooms_count = self._rooms_count(data["rooms"])
        data_with_rooms = data.assign(rooms_count=rooms_count)

        living_share_mask = (
            total_area_positive
            & data["living_area"].notna()
            & (data["living_area"] <= data["total_area"])
        )
        living_share_data = data_with_rooms.loc[living_share_mask].copy()
        living_share_data["living_share"] = (
            living_share_data["living_area"] / living_share_data["total_area"]
        )
        self.living_area_median_ = float(data["living_area"].median())
        self.living_share_overall_ = float(
            living_share_data["living_share"].median()
        )
        self.living_share_by_rooms_count_ = (
            living_share_data.groupby(
                "rooms_count",
                observed=True,
            )["living_share"]
            .median()
        )

        kitchen_share_mask = (
            total_area_positive
            & data["kitchen_area"].notna()
            & (data["kitchen_area"] <= data["total_area"])
        )
        kitchen_share_data = data_with_rooms.loc[kitchen_share_mask].copy()
        kitchen_share_data["kitchen_share"] = (
            kitchen_share_data["kitchen_area"] / kitchen_share_data["total_area"]
        )
        self.kitchen_area_median_ = float(data["kitchen_area"].median())
        self.kitchen_share_overall_ = float(
            kitchen_share_data["kitchen_share"].median()
        )
        self.kitchen_share_by_rooms_count_ = (
            kitchen_share_data.groupby(
                "rooms_count",
                observed=True,
            )["kitchen_share"]
            .median()
        )

        # заполнение года постройки по типу дома
        self.year_built_overall_median_ = float(data["year_built"].median())
        self.year_built_by_house_type_ = (
            data.assign(
                house_type_key=data["house_type"].astype("string")
            )
            .dropna(subset=["year_built"])
            .groupby("house_type_key", observed=True)["year_built"]
            .median()
        )

        # потолок по типу дома
        self.ceiling_height_overall_median_ = float(
            data["ceiling_height"].median()
        )
        self.ceiling_height_by_house_type_ = (
            data.assign(
                house_type_key=data["house_type"].astype("string")
            )
            .dropna(subset=["ceiling_height"])
            .groupby("house_type_key", observed=True)["ceiling_height"]
            .median()
        )

        floor_data = data.loc[
            data["floor"].notna()
            & data["floors_total"].notna()
            & (data["floors_total"] > 0)
        ].copy()
        floor_data["house_type_key"] = floor_data["house_type"].astype("string")
        floor_group_statistics = (
            floor_data.groupby(
                ["house_type_key", "floors_total"],
                observed=True,
            )["floor"]
            .agg(["median", "count"])
        )
        self.floor_group_median_ = floor_group_statistics["median"]
        self.floor_group_count_ = floor_group_statistics["count"]
        self.floor_by_floors_total_ = (
            floor_data.groupby("floors_total", observed=True)["floor"].median()
        )
        self.floor_overall_median_ = float(data["floor"].median())

        self.max_tenants_overall_median_ = float(data["max_tenants"].median())
        self.max_tenants_by_rooms_count_ = (
            data_with_rooms.dropna(subset=["max_tenants"])
            .groupby("rooms_count", observed=True)["max_tenants"]
            .median()
        )

        self.balcony_overall_median_ = float(data["balcony"].median())
        self.description_length_overall_median_ = float(
            data["description_length"].median()
        )
        self.photos_count_overall_median_ = float(data["photos_count"].median())

        return self

    def transform(self, X):
        # меняем только пропуски
        data = self._coerce_numeric_columns(X.copy())

        rooms_count = self._rooms_count(data["rooms"])
        total_area_positive = data["total_area"].gt(0)

        # living_area / kitchen_area: доля от total_area по rooms_count -> общая доля
        living_share = (
            rooms_count
            .map(self.living_share_by_rooms_count_)
            .fillna(self.living_share_overall_)
        )
        kitchen_share = (
            rooms_count
            .map(self.kitchen_share_by_rooms_count_)
            .fillna(self.kitchen_share_overall_)
        )

        missing_living_area = data["living_area"].isna()
        missing_kitchen_area = data["kitchen_area"].isna()

        # living_area = total_area * доля (только пропуски, где total_area > 0)
        data.loc[
            missing_living_area & total_area_positive,
            "living_area",
        ] = (
            data.loc[missing_living_area & total_area_positive, "total_area"]
            * living_share.loc[missing_living_area & total_area_positive]
        )
        # kitchen_area = total_area * доля (только пропуски, где total_area > 0)

        data.loc[
            missing_kitchen_area & total_area_positive,
            "kitchen_area",
        ] = (
            data.loc[missing_kitchen_area & total_area_positive, "total_area"]
            * kitchen_share.loc[missing_kitchen_area & total_area_positive]
        )

        # остаток (total_area пустой/нулевой): общая медиана площади
        data.loc[
            data["living_area"].isna(),
            "living_area",
        ] = self.living_area_median_
        data.loc[
            data["kitchen_area"].isna(),
            "kitchen_area",
        ] = self.kitchen_area_median_

        house_type_keys = data["house_type"].astype("string")

        # year_built: медиана по типу дома -> общая медиана -> round()
        year_built_by_house_type = house_type_keys.map(
            self.year_built_by_house_type_
        )
        data["year_built"] = (
            data["year_built"]
            .fillna(year_built_by_house_type)
            .fillna(self.year_built_overall_median_)
            .round()
            .astype("Int64")
        )

        # ceiling_height: медиана по типу дома -> общая медиана
        ceiling_height_by_house_type = house_type_keys.map(
            self.ceiling_height_by_house_type_
        )
        data["ceiling_height"] = (
            data["ceiling_height"]
            .fillna(ceiling_height_by_house_type)
            .fillna(self.ceiling_height_overall_median_)
        )

        # floor: группа (тип дома, этажность) при count >= min_group_size ->
        # медиана по floors_total -> общая медиана -> round()
        expected_floor = self._expected_floor_for_rows(data)
        data["floor"] = (
            data["floor"]
            .fillna(expected_floor)
            .fillna(self.floor_overall_median_)
            .round()
            .astype("Int64")
        )

        # max_tenants: медиана по rooms_count -> общая медиана -> round()
        max_tenants_by_rooms_count = rooms_count.map(
            self.max_tenants_by_rooms_count_
        )
        data["max_tenants"] = (
            data["max_tenants"]
            .fillna(max_tenants_by_rooms_count)
            .fillna(self.max_tenants_overall_median_)
            .round()
            .astype("Int64")
        )

        # balcony / description_length / photos_count: только общая медиана -> round()
        data["balcony"] = (
            data["balcony"]
            .fillna(self.balcony_overall_median_)
            .round()
            .astype("Int64")
        )
        data["description_length"] = (
            data["description_length"]
            .fillna(self.description_length_overall_median_)
            .round()
            .astype("Int64")
        )
        data["photos_count"] = (
            data["photos_count"]
            .fillna(self.photos_count_overall_median_)
            .round()
            .astype("Int64")
        )

        return data

    def _coerce_numeric_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        # приводит числовые колонки к числу
        for column in self.NUMERIC_INPUT_COLUMNS:
            data[column] = (
                pd.to_numeric(data[column], errors="coerce")
                .astype("float64")
            )
        return data

    def _expected_floor_for_rows(self, data: pd.DataFrame) -> pd.Series:
        """возвращает ожидаемый этаж по группе домов."""
        house_type_keys = data["house_type"].astype("string")
        floors_total = data["floors_total"].astype("Int64")

        expected_floor = pd.Series(
            self.floor_overall_median_,
            index=data.index,
            dtype="float64",
        )

        by_floors_total = floors_total.map(self.floor_by_floors_total_)
        expected_floor = by_floors_total.fillna(expected_floor)

        group_keys = list(zip(house_type_keys, floors_total))
        group_median = (
            self.floor_group_median_.reindex(group_keys).to_numpy()
        )
        group_count = ( 
            self.floor_group_count_.reindex(group_keys).to_numpy()
        )
        use_group = (
            pd.Series(group_count, index=data.index)
            .ge(self.min_group_size)
            .fillna(False)
        )
        expected_floor = expected_floor.where(
            ~use_group,
            pd.Series(group_median, index=data.index),
        )

        return expected_floor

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


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Создаёт итоговые признаки и удаляет лишние колонки."""

    def __init__(self, current_year: int = 2026):
        self.current_year = current_year

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        data = X.copy()

        data["rooms_count"] = self._rooms_count(data["rooms"])
        data["flat_age"] = self.current_year - data["year_built"]
        data["metro_km"] = data["metro_distance_m"] / 1000

        data["is_first_floor"] = (
            data["floor"].eq(1).fillna(False).astype("int8")
        )
        data["is_last_floor"] = (
            data["floor"].eq(data["floors_total"]).fillna(False).astype("int8")
        )

        total_area = (
            pd.to_numeric(data["total_area"], errors="coerce")
            .astype("float64")
        )
        total_area_positive = total_area.clip(lower=0)

        
        data["area_log"] = np.log1p(total_area_positive)
        data["area_x_distance"] = (
            total_area
            * pd.to_numeric(
                data["distance_to_center_km"],
                errors="coerce",
            ).astype("float64")
        )

        district_text = data["district"].astype("string")
        renovation_text = data["renovation"].astype("string")
        is_central = district_text.eq("Центральный")
        is_oktyabrsky = district_text.eq("Октябрьский")
        is_designer = renovation_text.eq("дизайнерский")
        is_euroremont = renovation_text.eq("евроремонт")

        data["central_x_designer"] = (
            is_central & is_designer
        ).astype("int8")
        data["oktyabrsky_x_designer"] = (
            is_oktyabrsky & is_designer
        ).astype("int8")
        # кодировка совместных флагов
        data["central_x_euroremont"] = (
            is_central & is_euroremont
        ).astype("int8")
        data["oktyabrsky_x_euroremont"] = (
            is_oktyabrsky & is_euroremont
        ).astype("int8")

        for column in ["elevator", "appliances", "pets_allowed"]:
            data[column] = pd.to_numeric(
                data[column].astype("string"),
                errors="coerce",
            ).astype("Int8")

        columns_to_drop = [
            column for column in DROP_COLUMNS
            if column in data.columns
        ]
        data = data.drop(columns=columns_to_drop)

        return data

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


def build_preprocessor(
    outlier_handler: OutlierHandler | None = None,
    drop_features: list[str] | None = None,
    extra_numeric_features: list[str] | None = None,
):
    if outlier_handler is None:
        outlier_handler = OutlierHandler(
            large_area_threshold=300.0,
            knn_neighbors=10,
            min_group_size=5,
            floor_tolerance=3,
            min_component_share_ratio=0.7,
        )

    dropped_features = set(drop_features or [])
    # extra numeric feature - новые числовые признаки, созданные на feature builder
    extra_numeric = [
        column
        for column in dict.fromkeys(extra_numeric_features or [])
        if column not in dropped_features
    ]

    numeric_columns = [
        column for column in NUMERIC_COLUMNS
        if column not in dropped_features
    ]
    numeric_columns.extend(
        column
        for column in extra_numeric
        if column not in numeric_columns
    )
    categorical_columns = [
        column for column in CATEGORICAL_COLUMNS
        if column not in dropped_features
    ]
    binary_columns = [
        column for column in BINARY_COLUMNS
        if column not in dropped_features
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="constant", fill_value="unknown"),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False, # вмест матрицы вернуть снова numpy массив, после onehot encoder
            ),
        ),
    ])

    columns = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
            ("binary", "passthrough", binary_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    columns.set_output(transform="pandas")

    return Pipeline([
        ("outliers", outlier_handler),
        ("categories", CategoryCleaner()),
        ("missing", MissingValueFiller()),
        ("features", FeatureBuilder(current_year=2026)),
        ("columns", columns),
    ])
