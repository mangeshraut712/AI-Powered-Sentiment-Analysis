"""Verify plot data and label geometry on small, filtered datasets."""
import numpy as np
import pandas as pd
import pytest

from src import visualization as plots


@pytest.fixture(autouse=True)
def close_figures(monkeypatch):
    monkeypatch.setattr(plots.plt, "show", lambda: None)
    yield
    plots.plt.close("all")


@pytest.mark.parametrize("counts", [(3, 2, 1), (5000, 3000, 2000)])
def test_bar_counts_stay_inside_the_plot_above_their_bars(counts):
    data = pd.DataFrame({"emotion": np.repeat(["a", "b", "c"], counts)})
    plots.plot_sentiment_distribution(data, sentiment_column="emotion")
    ax = plots.plt.gca()
    ax.figure.canvas.draw()
    assert [label.get_text() for label in ax.texts] == list(map(str, counts))
    for bar, label in zip(ax.patches, ax.texts):
        bounds = label.get_window_extent()
        assert bar.get_window_extent().y1 <= bounds.y0 <= bounds.y1 <= ax.bbox.y1


def test_polarity_groups_share_edges_and_preserve_counts():
    cluster = [0.010, 0.0151, 0.020]
    data = pd.DataFrame({
        "sentiment": ["a"] * 3 + ["b"] * 5,
        "polarity": cluster + cluster + [-1.0, 1.0],
    })
    plots.plot_sentiment_polarity(data)
    first, second = plots.plt.gca().containers
    assert len(first) == len(second) == 30
    for a, b in zip(first, second):
        assert a.get_x() == pytest.approx(b.get_x())
        assert a.get_width() == pytest.approx(b.get_width())
    assert sum(bar.get_height() for bar in first) == 3
    assert sum(bar.get_height() for bar in second) == 5
    assert first[15].get_height() == second[15].get_height() == 3


def test_one_emotion_has_one_cloud_and_no_unused_axes_visible():
    data = pd.DataFrame({"sentiment": ["joy"], "cleaned_text": ["lovely bright day"]})
    plots.plot_sentiment_word_clouds(data)
    axes = plots.plt.gcf().axes
    assert axes[0].get_title() == "Joy"
    assert len(axes[0].images) == 1
    assert all(not ax.axison for ax in axes[1:])


@pytest.mark.parametrize("order", [None, [5, 2]])
def test_confusion_axes_match_observed_or_explicit_label_order(order):
    plots.plot_confusion_matrix([2, 2], [2, 5], labels=order)
    ax = plots.plt.gcf().axes[0]
    expected = ["2", "5"] if order is None else ["5", "2"]
    assert [label.get_text() for label in ax.get_xticklabels()] == expected
    assert [label.get_text() for label in ax.get_yticklabels()] == expected
    assert ax.images[0].get_array()[expected.index("2"), expected.index("5")] == 1


def test_comparison_plot_accepts_trained_models_and_exports_their_scores(tmp_path):
    from src.models import compare_models

    results = compare_models(
        [[5, 0], [4, 1], [1, 4], [0, 5]], [[5, 0], [0, 5], [1, 4]],
        ["joy", "joy", "sad", "sad"], ["joy", "sad", "joy"],
    )
    output = tmp_path / "comparison.png"
    plots.plot_model_comparison(results, save_path=output)
    assert output.read_bytes().startswith(b"\x89PNG")
    expected = pd.DataFrame({name: row["metrics"] for name, row in results.items()}).T
    assert_comparison(expected)
    assert all("classifier" in row for row in results.values())


def test_comparison_keeps_flat_metrics_aligned_by_name():
    results = {"first": {"accuracy": 0.8, "recall": 0.7},
               "second": {"recall": 0.4, "accuracy": 0.5}}
    plots.plot_model_comparison(results)
    assert_comparison(pd.DataFrame(results).T)


def assert_comparison(expected):
    bars, heatmap = plots.plt.gcf().axes[:2]
    assert [label.get_text() for label in bars.get_xticklabels()] == list(expected.index)
    assert [label.get_text() for label in heatmap.get_xticklabels()] == list(expected.columns)
    assert [label.get_text() for label in heatmap.get_yticklabels()] == list(expected.index)
    assert bars.get_legend_handles_labels()[1] == list(expected.columns)
    for column, container in zip(expected.columns, bars.containers):
        np.testing.assert_allclose([bar.get_height() for bar in container], expected[column])
    np.testing.assert_allclose(heatmap.collections[0].get_array().reshape(expected.shape), expected)


@pytest.mark.parametrize("missing_values", [{}, {"recall": pd.NA}, {"recall": None}])
def test_missing_score_is_distinct_from_zero_in_both_panels(missing_values):
    plots.plot_model_comparison({
        "first": {"precision": 0.8, "recall": 0},
        "second": {"precision": 0.7, **missing_values},
    })
    bars, heatmap = plots.plt.gcf().axes[:2]
    zero, missing = bars.containers[1]
    assert zero.get_visible() and zero.get_height() == 0
    assert not missing.get_visible()
    assert [text.get_text() for text in bars.texts] == ["N/A"]
    assert bars.texts[0].xy[0] == pytest.approx(missing.get_x() + missing.get_width() / 2)
    labels = {text.get_position(): text.get_text() for text in heatmap.texts}
    assert labels[1.5, 0.5] == "0.000"
    assert labels[1.5, 1.5] == "N/A"


@pytest.mark.parametrize("results", [{}, {"a": {"accuracy": np.nan}}, {"a": {"accuracy": np.inf}}])
def test_unusable_comparison_fails_before_opening_a_figure(results):
    with pytest.raises(ValueError, match="finite"):
        plots.plot_model_comparison(results)
    assert not plots.plt.get_fignums()
