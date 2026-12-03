"""Shared configuration, page definitions, feature groups, and palette tokens."""

APP_TITLE = "MalariaScope"
APP_SUBTITLE = (
    "Hierarchical Clustering of Malaria Surveillance and Entomological Data "
    "to Reveal Transmission-Pattern Regions"
)

PAGES = [
    "Data",
    "Preprocessing",
    "EDA",
    "Clustering",
    "Validation",
    "Region Profiles",
    "Map",
    "Export",
]

PAGE_META = {
    "Data": {
        "icon": "🗂️",
        "title": "Surveillance & Entomological Data",
        "subtitle": "Ingest sentinel-site surveillance records, inspect schema integrity, or generate a benchmark dataset.",
    },
    "Preprocessing": {
        "icon": "⚗️",
        "title": "Feature Preprocessing & Scaling",
        "subtitle": "Handle missingness, stabilize skewed epidemiological rates, and standardize feature spaces.",
    },
    "EDA": {
        "icon": "📊",
        "title": "Exploratory Data Analysis",
        "subtitle": "Examine indicator distributions, vector-parasite correlations, and multicollinearity.",
    },
    "Clustering": {
        "icon": "🌿",
        "title": "Hierarchical Clustering",
        "subtitle": "Construct agglomerative linkage trees, inspect dendrograms, and assign transmission clusters.",
    },
    "Validation": {
        "icon": "📐",
        "title": "Cluster Validation & Selection",
        "subtitle": "Benchmark linkage methods via cophenetic correlation, Silhouette, Calinski-Harabasz, and Davies-Bouldin.",
    },
    "Region Profiles": {
        "icon": "🧬",
        "title": "Transmission-Pattern Region Profiles",
        "subtitle": "Characterize epidemiological & entomological signatures across discovered clusters.",
    },
    "Map": {
        "icon": "🗺️",
        "title": "Geospatial Transmission Map",
        "subtitle": "Explore spatial distribution of transmission-pattern regions across sentinel sites.",
    },
    "Export": {
        "icon": "📦",
        "title": "Export Artifacts & Reports",
        "subtitle": "Download clustered datasets, preprocessing parameters, and region profile summaries.",
    },
}

ID_COLUMNS = ["district"]
GEO_COLUMNS = ["latitude", "longitude"]

SURVEILLANCE_FEATURES = [
    "confirmed_cases",
    "incidence_per_1000",
    "test_positivity_rate",
]

ENTOMOLOGICAL_FEATURES = [
    "anopheles_density",
    "biting_rate",
    "sporozoite_rate",
    "EIR",
    "larval_habitat_count",
    "insecticide_resistance_pct",
]

ENVIRONMENTAL_FEATURES = [
    "rainfall_mm",
    "temperature_c",
    "humidity_pct",
]

ALL_NUMERIC_FEATURES = (
    SURVEILLANCE_FEATURES + ENTOMOLOGICAL_FEATURES + ENVIRONMENTAL_FEATURES
)

# Palette harmonized with warm cream / charcoal / golden amber UI
CLUSTER_PALETTE = [
    "#232325",  # Obsidian Charcoal
    "#F5CA44",  # Marigold Amber
    "#5E8B7E",  # Sage Teal
    "#D96B43",  # Terracotta
    "#4B6B94",  # Slate Blue
    "#9B6A8E",  # Muted Plum
    "#8D8741",  # Olive Ochre
    "#6E6D68",  # Warm Graphite
]
