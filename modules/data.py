"""
; - разделитель, запятая как десятичный разделитель, utf-8
"""

from pathlib import Path

import pandas as pd

TARGET = "rent_rub"
AREA = "total_area"

RENT_DTYPES = {
    "listing_id": "string",
    "district": "category",
    "house_type": "category",
    "year_built": "Int64",
    "floors_total": "Int64",
    "floor": "Int64",
    "elevator": "category",
    "rooms": "category",
    "total_area": "float64",
    "living_area": "float64",
    "kitchen_area": "float64",
    "ceiling_height": "float64",
    "renovation": "string",
    "furniture": "category",
    "appliances": "category",
    "balcony": "Int64",
    "parking": "category",
    "metro_distance_m": "Int64",
    "distance_to_center_km": "float64",
    "pets_allowed": "category",
    "seller_type": "category",
    "description_length": "Int64",
    "photos_count": "Int64",
    "max_tenants": "Int64",
    "rent_rub": "string",
}

DATE_FORMAT = "%d.%m.%Y"


def load_rent_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype=RENT_DTYPES,
        sep=";",
        decimal=",",
        parse_dates=["publication_date"],
        date_format={"publication_date": DATE_FORMAT},
        keep_default_na=False,
        na_values=[""],
        encoding="utf-8",
    )


def clean_rent_target(target: pd.Series) -> pd.Series:
    values = pd.to_numeric(
        target.astype("string").str.replace(" ", "", regex=False),
        errors="coerce",
    ).astype("float64")

   # есть цены без тысяч, просто 16, или 25, умножаем их на 1000
    return values.mask(values < 1000, values * 1000)
