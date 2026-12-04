"""Tests for sage/utils/labels.py (table labels with variant tags)."""

import pandas as pd

from sage.utils.labels import (BASE_ORDER, color_of, display_name, frame_labels, hatch_of, label_from_meta,
                               order_labels, short_name)
from sage.utils.plotting import MODEL_COLORS


def test_frame_labels_with_and_without_tags_column():
    df = pd.DataFrame({"model": ["mamba_only", "sage_ts", "sage_ts", "transformer_only"],
                       "router": [None, "learned", "wavelet_prior", None]})
    assert frame_labels(df) == ["mamba_only", "sage_learned", "sage_wavelet_prior", "transformer_only"]
    df["tags"] = [None, "", "lin+pm", "lin"]  # old rows read from a merged csv have NaN tags
    assert frame_labels(df) == ["mamba_only", "sage_learned", "sage_wavelet_prior_lin_pm", "transformer_only_lin"]


def test_label_from_meta():
    assert label_from_meta({"model": "sage_ts", "router": "wavelet_calibrated", "tags": ["lin"]}) == \
        "sage_wavelet_calibrated_lin"
    assert label_from_meta({"model": "mamba_only", "router": None}) == "mamba_only"  # old meta.json: no tags


def test_names_colours_hatches():
    assert display_name("sage_wavelet_prior_lin_pm") == "SAGE-TS (wavelet prior) + linear, param-matched"
    assert display_name("transformer_only_lin") == "Transformer-only + linear"
    assert display_name("sage_learned_balanced") == "SAGE-TS (learned, load-balanced)"
    assert short_name("sage_wavelet_calibrated_lin_pm") == "SAGE calibrated +lin pm"
    assert color_of("sage_random_lin_pm") == MODEL_COLORS["sage_random"]
    assert hatch_of("sage_random") == "" and hatch_of("sage_random_lin") == "//" and hatch_of("sage_random_lin_pm") == "xx"
    for base in BASE_ORDER:  # every base label has a colour and a name
        assert base in MODEL_COLORS and display_name(base)


def test_order_groups_tags_after_their_base():
    labels = ["sage_random_lin", "transformer_only_lin", "sage_wavelet_calibrated_lin_pm", "dlinear",
              "sage_wavelet_calibrated", "zzz_unknown", "sage_wavelet_calibrated_lin"]
    assert order_labels(labels) == ["dlinear", "transformer_only_lin", "sage_random_lin", "sage_wavelet_calibrated",
                                    "sage_wavelet_calibrated_lin", "sage_wavelet_calibrated_lin_pm", "zzz_unknown"]
