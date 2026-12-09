# Example (from a notebook that has put references/ on sys.path)::

#     import visualisation_utils as viz
#     viz.set_visual_theme()
#     print(viz.get_colour_map("model"))
#     # Data loading requires the genuine saved file path and columns:
#     # df = viz.read_result(viz.result_path("...", "results.csv"), ["model", "accuracy"])
#     # df = viz.order_categories(df, "model", viz.MODEL_ORDER)


from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from plotnine import (
    aes,
    element_blank,
    element_line,
    element_rect,
    element_text,
    facet_wrap,
    geom_line,
    geom_point,
    geom_segment,
    geom_vline,
    ggplot,
    labs,
    scale_color_manual,
    scale_shape_manual,
    theme,
    theme_minimal,
    theme_set,
)


# ---------------------------------------------------------------------------
# A. Canonical roles, labels, orders and accessible palettes
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_VERSION = "nllb_direct_v1"
RESULTS_ROOT = PROJECT_ROOT / "data" / "results" / DATASET_VERSION
OUTPUT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "V1"
OUTPUT_TABLES_DIR = PROJECT_ROOT / "reports" / "tables" / "V1"

# Widths from the current manuscript conventions: single vs double column.
# Height is an editable starting point; examine each export at final print size.
FIGURE_SIZES = {"single": (3.03, 2.8), "double": (6.30, 4.0)}  # inches

OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",  # Avoid fine yellow strokes on white.
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}
PALETTE = {
    "primary": OKABE_ITO["blue"],
    "secondary": OKABE_ITO["orange"],
    "contrast": OKABE_ITO["vermilion"],
    "positive": OKABE_ITO["bluish_green"],
    "text": "#222222",
    "muted": "#777777",
    "grid": "#E5E5E5",
    "missing": "#EEEEEE",
    "white": "#FFFFFF",
}
SEQUENTIAL_CMAP = "cividis"
DIVERGING_CMAP = "PuOr"  # Centre on a scientifically meaningful reference.

MODEL_ORDER = ("llama", "qwen", "gemma")
CORPUS_ORDER = ("MELD", "Bhaav", "KEmoFact", "CPED")
LANGUAGE_ORDER = ("english", "hindi", "korean", "chinese")
EMOTION_ORDER = ("surprise", "joy", "neutral", "sad", "anger/fear")
# The conceptual order of explicit task framing, NOT a quantitative rating.
# Analysis notebooks may loop in a different execution order.

# Ordered by increasing fixed-template word count, treated as increasing prompt scaffolding/task framing.
# This is an ordinal experimental condition, not an isolated causal manipulation of prompt length.
PROMPT_ORDER = (
    "no_prompt",
    "minimalist",
    "declarative",
    "instructional",
    "definitional",
)
###
PROMPT_SCAFFOLDING_COLOURS = {
    "no_prompt": "#A0A0A0",
    "minimalist": "#777777",
    "declarative": "#525252",
    "instructional": "#303030",
    "definitional": "#101010",
}

PROMPT_SCAFFOLDING_LINEWIDTHS = {
    "no_prompt": 1.55,
    "minimalist": 1.30,
    "declarative": 1.10,
    "instructional": 0.95,
    "definitional": 0.85,
}
# PROMPT_SCAFFOLDING_COLOURS = {
#     "no_prompt": "#858585",
#     "minimalist": "#6D6D6D",
#     "declarative": "#555555",
#     "instructional": "#383838",
#     "definitional": "#191919",
# }

# PROMPT_SCAFFOLDING_LINEWIDTHS = {
#     "no_prompt": 1.45,
#     "minimalist": 1.20,
#     "declarative": 1.05,
#     "instructional": 0.90,
#     "definitional": 0.80,
# }
INPUT_CONDITION_ORDER = ("original", "english")
PROVENANCE_ORDER = ("upstream_english", "saved_english", "korean")

# Within-/cross-language evaluation is a nominal distinction.
# It is independent of the language or rendering of the input.
EVALUATION_TYPE_ORDER = ("within", "cross")

EVALUATION_TYPE_LABELS = {
    "within": "Within-language",
    "cross": "Cross-language",
}

EVALUATION_TYPE_COLOUR = "#444444"

EVALUATION_TYPE_FILLS = {
    "within": EVALUATION_TYPE_COLOUR,
    "cross": PALETTE["white"],
}


CATEGORY_ORDERS = {
    "model": MODEL_ORDER,
    "source_corpus": CORPUS_ORDER,
    "input_language": LANGUAGE_ORDER,
    "original_language": LANGUAGE_ORDER,
    "emotion": EMOTION_ORDER,
    "binned_emotion": EMOTION_ORDER,
    "prompt": PROMPT_ORDER,
    "prompt_type": PROMPT_ORDER,
    "input_condition": INPUT_CONDITION_ORDER,
    "provenance": PROVENANCE_ORDER,
    "evaluation_type": EVALUATION_TYPE_ORDER,
}

PROMPT_LABELS = {
    "no_prompt": "No prompt",
    "minimalist": "Minimalist",
    "declarative": "Declarative",
    "instructional": "Instructional",
    "definitional": "Definitional",
}
CONDITION_LABELS = {
    # "original": "Original-language rendering",
    # "english": "English rendering",
    "original": "Source-language inputs",
    "english": "Common-English inputs",
    "upstream_english": "Upstream English",
    "saved_english": "Saved English",
    "korean": "Korean rendering",
}
SELECTIVITY_TARGET_LABELS = {
    "emotion": "Emotion labels",
    "language": "Source provenance",
}

# Raw target keys differ between analysis notebooks.
# These are display aliases, not replacements for raw target identities.
DECODING_TARGET_LABELS = {
    "emotion": "Emotion labels (5-class)",
    "binned_emotion": "Emotion labels (5-class)",
    "source_corpus": "Source provenance (4-class)",
    "original_language": "Source provenance (4-class)",
    "input_language": "Current input language (4-class)",
}

CATEGORY_LABELS = {
    "model": {"llama": "Llama", "qwen": "Qwen", "gemma": "Gemma"},
    "source_corpus": {key: key for key in CORPUS_ORDER},
    "input_language": {key: key.title() for key in LANGUAGE_ORDER},
    "original_language": {key: key.title() for key in LANGUAGE_ORDER},
    "emotion": {key: key.title() for key in EMOTION_ORDER},
    "binned_emotion": {key: key.title() for key in EMOTION_ORDER},
    "prompt": PROMPT_LABELS,
    "prompt_type": PROMPT_LABELS,
    "input_condition": {key: CONDITION_LABELS[key] for key in INPUT_CONDITION_ORDER},
    "provenance": {key: CONDITION_LABELS[key] for key in PROVENANCE_ORDER},
    # Additional Selectivity Target
    "selectivity_target": SELECTIVITY_TARGET_LABELS,
    "evaluation_type": EVALUATION_TYPE_LABELS,
}

# Nominal categories get distinct hues. They do NOT inherit 'light-to-dark'
# semantics, and independent variables use independent legends or facets.
_CATEGORY_COLOURS = {
    "model": {"llama": "#0072B2", "qwen": "#D55E00", "gemma": "#009E73"},
    "source_corpus": {
        "MELD": "#0072B2",
        "Bhaav": "#D55E00",
        "KEmoFact": "#009E73",
        "CPED": "#CC79A7",
    },
    "input_language": {
        "english": "#0072B2",
        "hindi": "#D55E00",
        "korean": "#009E73",
        "chinese": "#CC79A7",
    },
    "emotion": {
        "surprise": "#0072B2",
        "joy": "#009E73",
        "neutral": "#555555",
        "sad": "#CC79A7",
        "anger/fear": "#D55E00",
    },
    "input_condition": {"original": "#0072B2", "english": "#D55E00"},
    "provenance": {
        "upstream_english": "#0072B2",
        "saved_english": "#D55E00",
        "korean": "#009E73",
    },
    ##
    "selectivity_target": {
        "emotion": "#009E73",
        "language": "#CC79A7",
    },
    "evaluation_type": {
        "within": EVALUATION_TYPE_COLOUR,
        "cross": EVALUATION_TYPE_COLOUR,
    },
}

_CATEGORY_COLOURS["original_language"] = _CATEGORY_COLOURS["input_language"]
_CATEGORY_COLOURS["binned_emotion"] = _CATEGORY_COLOURS["emotion"]

PROMPT_MARKERS = {
    "no_prompt": "o",
    "minimalist": "s",
    "declarative": "^",
    "instructional": "D",
    "definitional": "P",
}
_CATEGORY_SHAPES = {
    "model": dict(zip(MODEL_ORDER, ("o", "s", "^"))),
    "source_corpus": dict(zip(CORPUS_ORDER, ("o", "s", "^", "D"))),
    "input_language": dict(zip(LANGUAGE_ORDER, ("o", "s", "^", "D"))),
    "emotion": dict(zip(EMOTION_ORDER, ("o", "s", "^", "D", "P"))),
    "prompt": PROMPT_MARKERS,
    "input_condition": {"original": "o", "english": "s"},
    "provenance": {"upstream_english": "o", "saved_english": "s", "korean": "D"},
    ##
    "selectivity_target": {
        "emotion": "o",
        "language": "s",
    },
    "evaluation_type": {
        "within": "o",
        "cross": "D",
    },
}
_CATEGORY_SHAPES["original_language"] = _CATEGORY_SHAPES["input_language"]
_CATEGORY_SHAPES["binned_emotion"] = _CATEGORY_SHAPES["emotion"]
_CATEGORY_SHAPES["prompt_type"] = _CATEGORY_SHAPES["prompt"]

_CATEGORY_LINETYPES = {
    "model": {"llama": "solid", "qwen": "dashed", "gemma": "dashdot"},
    "input_condition": {"original": "solid", "english": "dashed"},
    "provenance": {
        "upstream_english": "solid",
        "saved_english": "dashed",
        "korean": "dotted",
    },
}


# The lightest tones have been darkened for thin strokes on white backgrounds.
# The intensity rank is conceptual, not an interval or ratio measurement.
SELECTIVITY_PALETTES = {
    1: {
        "name": "Blue / Orange",
        "emotion_mean": ("#4292C6", "#2C82BD", "#1A6FB0", "#115794", "#083E78"),
        "language_mean": ("#E46B23", "#D45B16", "#B94B0C", "#963706", "#732503"),
    },
    2: {
        "name": "Blue / Purple",
        "emotion_mean": ("#4292C6", "#2C82BD", "#1A6FB0", "#115794", "#083E78"),
        "language_mean": ("#9D7CB9", "#8A66AC", "#754F9C", "#603A83", "#482766"),
    },
    3: {
        "name": "Teal / Vermilion",
        "emotion_mean": ("#459C94", "#328E86", "#1A7F78", "#0A6B65", "#00504B"),
        "language_mean": ("#D57550", "#C3643E", "#AD4F30", "#90391F", "#70230F"),
    },
}
DEFAULT_SELECTIVITY_OPTION = 1
NULL_REFERENCE_STYLE = {"color": PALETTE["muted"], "linestyle": ":", "linewidth": 1.2}


def get_colour_map(
    variable: str,
    *,
    selectivity_target: str | None = None,
    selectivity_option: int = DEFAULT_SELECTIVITY_OPTION,
) -> dict[str, str]:
    """Return a fresh category-to-hex mapping for a recognised variable.

    For ``prompt``/``prompt_type`` the default is the ordered blue ramp.
    Set selectivity_target='language_mean' for the source-label orange ramp.
    ``selectivity_option`` chooses one of the three V2-inspired families.
    """
    if variable in {"prompt", "prompt_type"}:
        if selectivity_option not in SELECTIVITY_PALETTES:
            raise ValueError(
                f"Unknown selectivity palette option: {selectivity_option}"
            )
        target = selectivity_target or "emotion_mean"
        if target not in {"emotion_mean", "language_mean"}:
            raise ValueError(
                "selectivity_target must be 'emotion_mean' or 'language_mean'"
            )
        return dict(zip(PROMPT_ORDER, SELECTIVITY_PALETTES[selectivity_option][target]))
    if selectivity_target is not None:
        raise ValueError("selectivity_target applies only to prompt/prompt_type")
    if variable not in _CATEGORY_COLOURS:
        raise ValueError(
            f"Unknown colour variable {variable!r}; supply an explicit map"
        )
    return dict(_CATEGORY_COLOURS[variable])


def get_shape_map(variable: str) -> dict[str, str]:
    """Return stable Matplotlib/plotnine marker symbols for a nominal variable."""
    if variable not in _CATEGORY_SHAPES:
        raise ValueError(f"Unknown shape variable: {variable!r}")
    return dict(_CATEGORY_SHAPES[variable])


def get_linetype_map(variable: str) -> dict[str, str]:
    """Return available line types; absent mappings should use solid lines."""
    if variable not in _CATEGORY_LINETYPES:
        raise ValueError(f"No line-type mapping defined for {variable!r}")
    return dict(_CATEGORY_LINETYPES[variable])


def get_style_map(
    variable: str,
    *,
    selectivity_target: str | None = None,
    selectivity_option: int = DEFAULT_SELECTIVITY_OPTION,
) -> dict[str, dict[str, str]]:
    """Unified colour/marker/line-style/label values for either backend.

    The maps are keyed by *raw data categories*. Do not rename data to a
    display label and accidentally change the category identity.
    """
    colours = get_colour_map(
        variable,
        selectivity_target=selectivity_target,
        selectivity_option=selectivity_option,
    )
    shapes = get_shape_map(variable)
    linetypes = _CATEGORY_LINETYPES.get(variable, {})
    labels = CATEGORY_LABELS[variable]
    return {
        category: {
            "color": colour,
            "marker": shapes[category],
            "linetype": linetypes.get(category, "solid"),
            "label": labels[category],
        }
        for category, colour in colours.items()
    }


def selectivity_style(
    target: str,
    prompt: str,
    *,
    option: int = DEFAULT_SELECTIVITY_OPTION,
) -> dict[str, object]:
    """Matplotlib ``ax.plot(..., **selectivity_style(target, prompt))`` style."""
    styles = get_style_map(
        "prompt", selectivity_target=target, selectivity_option=option
    )
    if prompt not in styles:
        raise ValueError(f"Unrecognised prompt: {prompt!r}")
    style = styles[prompt]
    return {
        "color": style["color"],
        "marker": style["marker"],
        "linestyle": "-",
        "linewidth": 2.0,
        "markersize": 5.5,
        "markeredgecolor": "#333333",
        "markeredgewidth": 0.5,
    }


# ---------------------------------------------------------------------------
# B. Theme + read-only data loading and explicit category validation
# ---------------------------------------------------------------------------


def set_visual_theme(*, base_size: float = 9.0):
    """Opt in to the shared plotnine and Matplotlib notebook themes.

    This intentionally changes plotting globals and should be called at the
    start of each visualisation notebook, NOT at module-import time.
    Returns the plotnine theme object for optional per-plot addition.
    """
    if base_size <= 0:
        raise ValueError("base_size must be positive")
    mpl.rcParams.update(
        {
            "figure.figsize": FIGURE_SIZES["double"],
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.size": base_size,
            "axes.titlesize": base_size + 1,
            "axes.titleweight": "bold",
            "axes.labelsize": base_size,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,  # Keep text editable in exported PDFs.
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.prop_cycle": mpl.cycler(
                color=[
                    OKABE_ITO["blue"],
                    OKABE_ITO["vermilion"],
                    OKABE_ITO["bluish_green"],
                    OKABE_ITO["reddish_purple"],
                    OKABE_ITO["orange"],
                    OKABE_ITO["sky_blue"],
                ]
            ),
        }
    )
    shared_theme = theme_minimal(base_size=base_size) + theme(
        figure_size=FIGURE_SIZES["double"],
        plot_title=element_text(weight="bold", size=base_size + 1),
        panel_grid_minor=element_blank(),
        panel_grid_major_x=element_blank(),
    )
    theme_set(shared_theme)
    return shared_theme


def separated_facet_theme(
    *,
    spacing_x: float = 0.05,
    spacing_y: float = 0.035,
):
    """Opt-in panel separation for faceted plotnine figures.

    Panel spacing is expressed as a fraction of figure width.
    Add to an individual plot after the notebook's shared theme
    is set.

    Does not change theme_set or Matplotlib rcParams.
    """
    return theme(
        panel_spacing_x=spacing_x,
        panel_spacing_y=spacing_y,
        panel_border=element_rect(
            fill="none",
            color="#B8B8B8",
            size=0.6,
        ),
        strip_background=element_rect(
            fill="#F0F0F0",
            color="#B8B8B8",
            size=0.6,
        ),
        strip_text=element_text(
            color=PALETTE["text"],
            weight="bold",
        ),
        panel_grid_major_y=element_line(
            color="#EFEFEF",
            size=0.4,
        ),
    )


def result_path(*parts: str | Path, dataset_version: str = DATASET_VERSION) -> Path:
    """Resolve the **actual** V2 result namespace without file discovery.

    Analysis notebooks use ``data/results/nllb_direct_v1/...``. Do not call
    util.results_path(), which currently adds an unused ``v5_`` prefix.
    """
    if (
        dataset_version in {"", ".", ".."}
        or Path(dataset_version).name != dataset_version
    ):
        raise ValueError("dataset_version must be a single directory name")
    for part in parts:
        p = Path(part)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(
                "result_path parts must be relative and cannot contain '..'"
            )
    return PROJECT_ROOT / "data" / "results" / dataset_version / Path(*parts)


def _require_columns(
    frame: pd.DataFrame, columns: Sequence[str], *, context: str
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{context}: missing required column(s): {missing}")


def read_result(
    path: str | Path,
    required_columns: Sequence[str] = (),
    key_columns: Sequence[str] | None = None,
    *,
    json_records_key: str | None = None,
    allow_empty: bool = False,
    report: bool = True,
) -> pd.DataFrame:
    """Read an existing saved CSV, CSV.GZ or records-oriented JSON artifact.

    No filename guesses, imputations, deduplication or type conversions except
    preserving CSV ``source_uid`` as string. If the JSON document is a metadata
    object, inspect it directly with json.load instead of treating it as rows.
    For object-wrapped JSON records, pass the exact ``json_records_key``.
    Columns with NAs are *reported*, not discarded. Null/duplicated join keys
    are fatal when ``key_columns`` is provided.
    """
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Saved result does not exist: {file}")
    if file.name.endswith((".csv", ".csv.gz")):
        frame = pd.read_csv(file, dtype={"source_uid": "string"}, low_memory=False)
    elif file.suffix == ".json":
        with file.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if json_records_key is not None:
            if not isinstance(payload, dict) or json_records_key not in payload:
                raise ValueError(
                    f"{file}: JSON has no records key {json_records_key!r}"
                )
            payload = payload[json_records_key]
        if not isinstance(payload, list) or not all(
            isinstance(item, dict) for item in payload
        ):
            raise ValueError(
                f"{file}: expected a JSON list of record objects; "
                "use json.load for settings/manifest objects"
            )
        frame = pd.DataFrame.from_records(payload)
    else:
        raise ValueError(f"Unsupported saved-result format: {file.name}")

    _require_columns(frame, required_columns, context=str(file))
    if frame.empty and not allow_empty:
        raise ValueError(f"{file}: saved result is empty")
    if key_columns is not None:
        if not key_columns:
            raise ValueError("key_columns must be nonempty if supplied")
        _require_columns(frame, key_columns, context=str(file))
        if frame[list(key_columns)].isna().any().any():
            raise ValueError(f"{file}: null values in key columns {list(key_columns)}")
        duplicated = frame.duplicated(subset=list(key_columns))
        if duplicated.any():
            raise ValueError(
                f"{file}: {int(duplicated.sum())} duplicate row(s) "
                f"for key columns {list(key_columns)}"
            )
    if report:
        na_counts = frame.isna().sum()
        nonzero = {str(k): int(v) for k, v in na_counts.items() if v}
        print(
            f"[read_result] {file}: rows={len(frame):,}, columns={len(frame.columns)}, NA={nonzero}"
        )
    return frame


def order_categories(
    frame: pd.DataFrame,
    column: str,
    order: Sequence[str] | None = None,
    *,
    require_all: bool = False,
) -> pd.DataFrame:
    """Return a copy with an explicit ordered categorical; never drop rows.

    Unknown labels raise rather than silently turning into missing values.
    The default order is looked up by variable name in CATEGORY_ORDERS.
    ``require_all`` is appropriate for complete 4x4 transfer matrices but
    usually False for figure subsets and single-corpus contrasts.
    """
    _require_columns(frame, [column], context="order_categories")
    levels = list(CATEGORY_ORDERS[column] if order is None else order)
    if not levels or len(set(levels)) != len(levels):
        raise ValueError(f"{column}: category order must be nonempty and unique")
    observed = set(frame[column].dropna().astype(str).unique())
    unexpected = sorted(observed.difference(levels))
    if unexpected:
        raise ValueError(f"{column}: unexpected category values: {unexpected}")
    if require_all:
        absent = sorted(set(levels).difference(observed))
        if absent:
            raise ValueError(f"{column}: absent required categories: {absent}")
    result = frame.copy()
    result[column] = pd.Categorical(result[column], categories=levels, ordered=True)
    return result


def _check_numeric(frame: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    _require_columns(frame, columns, context=context)
    for column in columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(f"{context}: {column!r} must be numeric")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{context}: {column!r} has missing/non-finite values")


def _check_colour_coverage(
    frame: pd.DataFrame, variable: str, colours: Mapping[str, str]
) -> None:
    _require_columns(frame, [variable], context="plot style")
    unexpected = sorted(set(frame[variable].dropna().astype(str)) - set(colours))
    if unexpected:
        raise ValueError(f"{variable}: no colour defined for categories {unexpected}")


# ---------------------------------------------------------------------------
# C. Small reusable visual forms (no statistical aggregation or CI estimation)
# ---------------------------------------------------------------------------


def plot_depth_profile(
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    group: str | None = None,
    facet: str | None = None,
    colour_map: Mapping[str, str] | None = None,
    shape_map: Mapping[str, str] | None = None,
    selectivity_target: str | None = None,
    selectivity_option: int = DEFAULT_SELECTIVITY_OPTION,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
):
    """plotnine points + trajectories through *ordered* x values.

    Supply a pre-filtered, pre-aggregated frame with **one row per intended
    x/group/facet cell**. The function checks uniqueness and never computes an
    average. For original-vs-English effects it is often better to facet by
    input_condition than overload a combined colour legend.
    """
    columns = [x, y] + ([group] if group else []) + ([facet] if facet else [])
    _require_columns(frame, columns, context="plot_depth_profile")
    _check_numeric(frame, [y], "plot_depth_profile")
    if frame.duplicated(
        [x] + ([group] if group else []) + ([facet] if facet else [])
    ).any():
        raise ValueError(
            "plot_depth_profile: duplicate x/group/facet cells; aggregate explicitly"
        )
    if pd.api.types.is_numeric_dtype(frame[x]):
        _check_numeric(frame, [x], "plot_depth_profile")
    elif (
        not isinstance(frame[x].dtype, pd.CategoricalDtype) or not frame[x].cat.ordered
    ):
        raise TypeError(
            "plot_depth_profile: x must be numeric or an ordered categorical"
        )

    plot_data = frame
    mapping: dict[str, str] = {"x": x, "y": y}
    if group:
        plot_data = (
            order_categories(frame, group) if group in CATEGORY_ORDERS else frame
        )
        colours = (
            dict(colour_map)
            if colour_map is not None
            else get_colour_map(
                group,
                selectivity_target=selectivity_target,
                selectivity_option=selectivity_option,
            )
        )
        shapes = dict(shape_map) if shape_map is not None else get_shape_map(group)
        _check_colour_coverage(plot_data, group, colours)
        if set(colours) != set(shapes):
            raise ValueError(
                "plot_depth_profile: colour and shape maps must have identical keys"
            )
        mapping.update({"group": group, "color": group, "shape": group})
    else:
        colours = shapes = None
    if facet in CATEGORY_ORDERS and facet != group:
        plot_data = order_categories(plot_data, facet)
    chart = (
        ggplot(plot_data, aes(**mapping)) + geom_line(size=0.7) + geom_point(size=2.0)
    )
    if group:
        chart += scale_color_manual(values=colours)
        chart += scale_shape_manual(values=shapes)
    if facet:
        chart += facet_wrap(f"~{facet}", scales="fixed")
    return chart + labs(title=title, x=x_label or x, y=y_label or y)


def plot_paired_dots(
    frame: pd.DataFrame,
    *,
    category: str,
    first: str,
    second: str,
    first_label: str | None = None,
    second_label: str | None = None,
    title: str | None = None,
    x_label: str = "Estimate",
):
    """Plot two measurements on the same scale, matched by one category.

    Requires exactly one paired row per category. Wide-to-long reshaping is
    performed purely for display; there is no statistical aggregation or test.
    Provide explicit column/condition labels in the notebook's Grammar Spec.
    """
    if first == second or category in {first, second}:
        raise ValueError(
            "plot_paired_dots: category, first and second must be distinct"
        )
    _require_columns(frame, [category, first, second], context="plot_paired_dots")
    _check_numeric(frame, [first, second], "plot_paired_dots")
    if frame[category].isna().any() or frame.duplicated(category).any():
        raise ValueError(
            "plot_paired_dots: category must uniquely identify non-null pairs"
        )
    one = first_label or first
    two = second_label or second
    if one == two:
        raise ValueError(
            "plot_paired_dots: first and second display labels must differ"
        )
    long = frame[[category, first, second]].melt(
        id_vars=[category],
        value_vars=[first, second],
        var_name="_series",
        value_name="_estimate",
    )
    long["_series"] = long["_series"].map({first: one, second: two})
    long["_series"] = pd.Categorical(
        long["_series"], categories=[one, two], ordered=True
    )
    chart = (
        ggplot(frame, aes(y=category))
        + geom_segment(
            aes(x=first, xend=second, yend=category),
            color="#BDBDBD",
            size=0.8,
        )
        + geom_point(
            data=long,
            mapping=aes(x="_estimate", y=category, color="_series", shape="_series"),
            size=2.7,
            inherit_aes=False,
        )
        + scale_color_manual(values={one: "#0072B2", two: "#D55E00"})
        + scale_shape_manual(values={one: "o", two: "D"})
        + labs(title=title, x=x_label, y=None, color=None, shape=None)
    )
    return chart


def plot_delta_intervals(
    frame: pd.DataFrame,
    *,
    label: str,
    estimate: str,
    lower: str | None = None,
    upper: str | None = None,
    title: str | None = None,
    x_label: str,
    colour: str = "#0072B2",
):
    """Zero-centred estimate plot; optional **precomputed** valid intervals.

    This function does *not* infer interval type, level or independence. If
    lower/upper are supplied, the notebook must name the underlying interval
    (e.g. source-cluster paired bootstrap, 95%) in its caption. ``x_label``
    is required: label units explicitly and distinguish proportions from
    percentage-point differences.
    """
    if (lower is None) != (upper is None):
        raise ValueError(
            "plot_delta_intervals: provide both interval bounds or neither"
        )
    columns = [label, estimate] + ([lower, upper] if lower is not None else [])
    _require_columns(frame, columns, context="plot_delta_intervals")
    _check_numeric(
        frame,
        [estimate] + ([lower, upper] if lower is not None else []),
        "plot_delta_intervals",
    )
    if frame[label].isna().any() or frame.duplicated(label).any():
        raise ValueError(
            "plot_delta_intervals: labels must uniquely identify non-null estimates"
        )
    chart = ggplot(frame, aes(x=estimate, y=label)) + geom_vline(
        xintercept=0, linetype="dotted", color=PALETTE["muted"], size=0.6
    )
    if lower is not None and upper is not None:
        if ((frame[lower] > frame[estimate]) | (frame[estimate] > frame[upper])).any():
            raise ValueError(
                "plot_delta_intervals: every lower <= estimate <= upper is required"
            )
        chart += geom_segment(
            aes(x=lower, xend=upper, yend=label), color=colour, size=0.8
        )
    return (
        chart
        + geom_point(color=colour, size=2.5)
        + labs(title=title, x=x_label, y=None)
    )


def plot_annotated_matrix(
    frame: pd.DataFrame,
    *,
    row: str,
    column: str,
    value: str,
    row_order: Sequence[str] | None = None,
    column_order: Sequence[str] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = None,
    cmap: str | None = None,
    fmt: str = ".2f",
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    colorbar_label: str | None = None,
    annotate: bool = True,
    figsize: tuple[float, float] = (4.8, 3.8),
) -> tuple[mpl.figure.Figure, mpl.axes.Axes]:
    """Matplotlib directed matrix, never symmetrised or implicitly averaged.

    Rows and columns follow explicit orders (or first appearance). Missing
    matrix cells remain grey/labelled as missing; they are **not zero**.
    Pass common vmin/vmax when comparing matrices between models or panels.
    ``center`` selects a diverging normalisation for meaningful signed deltas.
    """
    _require_columns(frame, [row, column, value], context="plot_annotated_matrix")
    if frame[[row, column]].isna().any().any():
        raise ValueError("plot_annotated_matrix: missing row/column identity")
    if frame.duplicated([row, column]).any():
        raise ValueError(
            "plot_annotated_matrix: duplicate row/column cells; aggregate explicitly"
        )
    if not pd.api.types.is_numeric_dtype(frame[value]):
        raise TypeError("plot_annotated_matrix: value must be numeric")
    rows = list(row_order) if row_order is not None else list(pd.unique(frame[row]))
    cols = (
        list(column_order)
        if column_order is not None
        else list(pd.unique(frame[column]))
    )
    if (
        not rows
        or not cols
        or len(rows) != len(set(rows))
        or len(cols) != len(set(cols))
    ):
        raise ValueError(
            "plot_annotated_matrix: nonempty, unique row/column orders required"
        )
    if set(frame[row].dropna()) - set(rows) or set(frame[column].dropna()) - set(cols):
        raise ValueError(
            "plot_annotated_matrix: supplied orders exclude observed cells"
        )
    matrix = frame.pivot(index=row, columns=column, values=value).reindex(
        index=rows, columns=cols
    )
    numbers = matrix.to_numpy(dtype=float)
    if np.isinf(numbers).any():
        raise ValueError("plot_annotated_matrix: infinite metric encountered")
    valid = numbers[np.isfinite(numbers)]
    if not len(valid):
        raise ValueError("plot_annotated_matrix: no non-missing numeric values")
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError("plot_annotated_matrix: vmin must be < vmax")
    norm = None
    if center is not None:
        radius = max(
            abs(float(valid.min()) - center), abs(float(valid.max()) - center), 1e-10
        )
        low = vmin if vmin is not None else center - radius
        high = vmax if vmax is not None else center + radius
        if not low < center < high:
            raise ValueError("plot_annotated_matrix: require vmin < center < vmax")
        norm = TwoSlopeNorm(vmin=low, vcenter=center, vmax=high)
    palette = mpl.colormaps[
        cmap or (DIVERGING_CMAP if center is not None else SEQUENTIAL_CMAP)
    ].copy()
    palette.set_bad(PALETTE["missing"])
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(
        np.ma.masked_invalid(numbers),
        cmap=palette,
        norm=norm,
        vmin=None if norm is not None else vmin,
        vmax=None if norm is not None else vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xticks(range(len(cols)), labels=cols)
    ax.set_yticks(range(len(rows)), labels=rows)
    ax.set_xlabel(x_label or column)
    ax.set_ylabel(y_label or row)
    if title:
        ax.set_title(title, loc="left")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if annotate:
        for i in range(len(rows)):
            for j in range(len(cols)):
                v = numbers[i, j]
                if np.isnan(v):
                    text, foreground = "—", PALETTE["muted"]
                else:
                    text = format(v, fmt)
                    rgba = image.cmap(image.norm(v))
                    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    foreground = "#222222" if luminance > 0.55 else "#FFFFFF"
                ax.text(
                    j, i, text, ha="center", va="center", color=foreground, fontsize=8
                )
    bar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.04)
    if colorbar_label:
        bar.set_label(colorbar_label)
    fig.tight_layout()
    return fig, ax


def display_result_table(
    frame: pd.DataFrame,
    *,
    caption: str | None = None,
    formats: Mapping[str, str] | None = None,
) -> pd.io.formats.style.Styler:
    """Return a notebook-ready styled table; use ``display(styler)``.

    Formats are for presentation only. Neither displayed rounding nor
    formatting changes the saved numerical data.
    """
    styler = frame.style
    if caption is not None:
        styler = styler.set_caption(caption)
    if formats:
        _require_columns(frame, list(formats), context="display_result_table")
        styler = styler.format(dict(formats))
    return styler


# ---------------------------------------------------------------------------
# D. Publication exporters -- notebook 007 ONLY; never called on import
# ---------------------------------------------------------------------------


def _export_file(directory: Path, stem: str, suffix: str, *, overwrite: bool) -> Path:
    if not stem or Path(stem).name != stem or Path(stem).suffix or stem in {".", ".."}:
        raise ValueError("Export stem must be a nonempty basename WITHOUT extension")
    output = directory / f"{stem}.{suffix}"
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite manuscript asset: {output}")
    return output


def export_tacl_figure(
    plot: object,
    stem: str,
    *,
    width: str = "double",
    height: float | None = None,
    formats: Sequence[str] = ("pdf",),
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Export a plotnine ggplot or Matplotlib Figure to vector PDF/SVG.

    Only call this from notebook 007. A preflight checks ALL output names for
    collisions before writing anything. Matplotlib figure size is adjusted
    in-place for export; make the plot again if an independent size is needed.
    """
    if width not in FIGURE_SIZES:
        raise ValueError(f"Unknown figure width {width!r}: choose 'single' or 'double'")
    if (
        not formats
        or len(set(formats)) != len(formats)
        or set(formats) - {"pdf", "svg"}
    ):
        raise ValueError("formats must contain distinct items from ('pdf', 'svg')")
    figure_width, default_height = FIGURE_SIZES[width]
    figure_height = default_height if height is None else height
    if not np.isfinite(figure_height) or figure_height <= 0:
        raise ValueError("Figure height must be positive and finite")
    directory = Path(output_dir) if output_dir is not None else TACL_FIGURES_DIR
    destinations = tuple(
        _export_file(directory, stem, extension, overwrite=overwrite)
        for extension in formats
    )
    if not isinstance(plot, (ggplot, mpl.figure.Figure)):
        raise TypeError("plot must be a plotnine ggplot or a matplotlib Figure")
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(plot, ggplot):
        for destination in destinations:
            plot.save(
                destination,
                width=figure_width,
                height=figure_height,
                units="in",
                verbose=False,
                limitsize=False,
            )
    else:
        plot.set_size_inches(figure_width, figure_height)
        for destination in destinations:
            plot.savefig(
                destination, format=destination.suffix.lstrip("."), bbox_inches="tight"
            )
    return destinations


def export_tacl_table(
    frame: pd.DataFrame,
    stem: str,
    *,
    caption: str,
    label: str,
    column_format: str | None = None,
    float_format: str = "%.3f",
    index: bool = False,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a source-backed numeric DataFrame as a LaTeX manuscript table.

    Table values, uncertainty labels and comparisons must be prepared/audited
    visibly in notebook 007. ``float_format`` changes only display precision.
    """
    if not caption.strip() or not label.strip():
        raise ValueError("Both a descriptive caption and a LaTeX label are required")
    directory = Path(output_dir) if output_dir is not None else TACL_TABLES_DIR
    destination = _export_file(directory, stem, "tex", overwrite=overwrite)
    latex = frame.to_latex(
        caption=caption,
        label=label,
        column_format=column_format,
        float_format=float_format,
        index=index,
        escape=True,
        na_rep="--",
    )
    directory.mkdir(parents=True, exist_ok=True)
    destination.write_text(latex, encoding="utf-8")
    return destination


__all__ = [
    "PROJECT_ROOT",
    "DATASET_VERSION",
    "RESULTS_ROOT",
    "TACL_FIGURES_DIR",
    "TACL_TABLES_DIR",
    "FIGURE_SIZES",
    "OKABE_ITO",
    "PALETTE",
    "SEQUENTIAL_CMAP",
    "DIVERGING_CMAP",
    "MODEL_ORDER",
    "CORPUS_ORDER",
    "LANGUAGE_ORDER",
    "EMOTION_ORDER",
    "PROMPT_ORDER",
    "INPUT_CONDITION_ORDER",
    "PROVENANCE_ORDER",
    "CATEGORY_ORDERS",
    "CATEGORY_LABELS",
    "PROMPT_LABELS",
    "CONDITION_LABELS",
    "PROMPT_MARKERS",
    "SELECTIVITY_PALETTES",
    "DEFAULT_SELECTIVITY_OPTION",
    "NULL_REFERENCE_STYLE",
    "get_colour_map",
    "get_shape_map",
    "get_linetype_map",
    "get_style_map",
    "selectivity_style",
    "set_visual_theme",
    "result_path",
    "read_result",
    "order_categories",
    "plot_depth_profile",
    "plot_paired_dots",
    "plot_delta_intervals",
    "plot_annotated_matrix",
    "display_result_table",
    "export_tacl_figure",
    "export_tacl_table",
    "SELECTIVITY_TARGET_LABELS",
    "PROMPT_SCAFFOLDING_COLOURS",
    "PROMPT_SCAFFOLDING_LINEWIDTHS",
    "EVALUATION_TYPE_ORDER",
    "EVALUATION_TYPE_LABELS",
    "EVALUATION_TYPE_COLOUR",
    "EVALUATION_TYPE_FILLS",
    "DECODING_TARGET_LABELS",
    "separated_facet_theme",
]
