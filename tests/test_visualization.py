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
