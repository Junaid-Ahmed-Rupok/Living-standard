"""The data contract: every column the project reads, in one place.

Validation, the synthetic generator, the API and the web form are all driven by
these specs, so a rename or a new bound is a one-line change.
"""

from __future__ import annotations

from dataclasses import dataclass

TARGET = "Human Development Index"
CITY = "City"

LIFE = "Life Expectancy (years)"
EDUCATION = "Education Index"
GDP = "GDP per Capita (USD)"

#: The three quantities that *define* HDI. Everything else is context.
COMPONENTS = [LIFE, EDUCATION, GDP]


@dataclass(frozen=True, slots=True)
class Numeric:
    """A numeric column and the bounds outside which a value is impossible."""

    name: str
    low: float
    high: float
    step: float = 1.0

    def snap(self, value: float) -> float:
        """Round to the step a person would type, e.g. 3153.885 becomes 3150."""
        return round(round(value / self.step) * self.step, 6)


@dataclass(frozen=True, slots=True)
class Categorical:
    name: str
    levels: tuple[str, ...]


CITIES = (
    "Barishal",
    "Chattogram",
    "Dhaka",
    "Khulna",
    "Mymensingh",
    "Rajshahi",
    "Rangpur",
    "Sylhet",
)

FEATURES: tuple[Numeric | Categorical, ...] = (
    Categorical(CITY, CITIES),
    Numeric("Population Density", 0, 100_000),
    Numeric("Unemployment Rate (%)", 0, 100, 0.1),
    Numeric("Average Household Income (USD)", 0, 1_000_000),
    Numeric(GDP, 101, 75_000, 10),
    Numeric("Poverty Rate (%)", 0, 100, 0.1),
    Numeric("Gini Index", 0, 1, 0.01),
    Numeric("Access to Electricity (%)", 0, 100),
    Numeric("Access to Clean Water (%)", 0, 100),
    Numeric("Sanitation Coverage (%)", 0, 100),
    Numeric("Internet Penetration Rate (%)", 0, 100),
    Categorical("Public Transport Availability", ("Low", "Medium", "High")),
    Numeric("Road Quality Index", 0, 10),
    Numeric("Literacy Rate (%)", 0, 100),
    Numeric(EDUCATION, 0.01, 1, 0.01),
    Numeric(LIFE, 21, 85, 0.1),
    Numeric("Infant Mortality Rate", 0, 1000),
    Numeric("Hospital Beds per 1000", 0, 100, 0.1),
    Numeric("Air Quality Index (AQI)", 0, 1000),
    Numeric("Crime Rate (per 1000)", 0, 1000, 0.1),
    Numeric("Green Space (m² per capita)", 0, 10_000, 0.1),
    Numeric("Disaster Risk Index", 0, 10),
    Numeric("Happiness Index", 0, 10, 0.1),
)

SPECS: dict[str, Numeric | Categorical] = {f.name: f for f in FEATURES}
FEATURE_NAMES = [f.name for f in FEATURES]
CATEGORICAL = [f.name for f in FEATURES if isinstance(f, Categorical)]
NUMERIC_SPECS = {f.name: f for f in FEATURES if isinstance(f, Numeric)}
NUMERIC = list(NUMERIC_SPECS)
CONTEXT = [name for name in FEATURE_NAMES if name not in COMPONENTS]

#: UNDP human-development groups, as (lower bound, label).
TIERS = ((0.0, "Low"), (0.55, "Medium"), (0.70, "High"), (0.80, "Very high"))


def tier(hdi: float) -> str:
    """Return the UNDP human-development group for an HDI value."""
    return [label for bound, label in TIERS if hdi >= bound or bound == 0.0][-1]
