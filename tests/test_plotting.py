from dataclasses import replace

import numpy as np


def test_default_plot(result):
    fig = result.plot()
    assert [trace.name for trace in fig.data] == ["A", "B", "A censored", "B censored"]
    np.testing.assert_allclose(fig.data[0].y, result.control_curve)
    assert list(fig.data[2].x) == [1, 3]
    texts = [note.text for note in fig.layout.annotations]
    assert f"p = {result.p_value:.3f}" in texts
    assert texts[:5] == ["A", "3", "3", "2", "2"]  # number at risk


def test_custom_labels_and_colors(result):
    fig = result.plot(
        title="Toxicity",
        x_title="Weeks",
        y_title="Health",
        control_color="#222222",
        experimental_color="green",
        width=900,
        height=600,
    )
    assert fig.layout.title.text == "Toxicity"
    assert fig.layout.xaxis.title.text == "Weeks"
    assert fig.layout.yaxis.title.text == "Health"
    assert [trace.line.color for trace in fig.data[:2]] == ["#222222", "green"]
    assert [trace.marker.color for trace in fig.data[2:]] == ["#222222", "green"]
    assert (fig.layout.width, fig.layout.height) == (900, 600)


def test_tiny_p_value_is_not_shown_as_zero(result):
    fig = replace(result, p_value=1e-9).plot()
    assert "p < 0.001" in [note.text for note in fig.layout.annotations]


def test_state_counts_plot(result):
    fig = result.plot_state_counts()
    assert [bar.name for bar in fig.data] == ["A", "B"]
    assert list(fig.data[0].y) == [2, 2, 3, 0]
    assert fig.layout.yaxis.title.text != (
        result.plot_state_counts(normalize=True).layout.yaxis.title.text
    )


def test_plot_saves_as_image(result, tmp_path):
    path = tmp_path / "cwta.png"
    result.plot().write_image(path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_states_over_time_plot(result):
    fig = result.plot_states_over_time("experimental")
    assert [trace.name for trace in fig.data] == ["State 0", "State 1", "State 2", "State 3"]
    assert list(fig.data[0].y) == [2, 3, 2, 1]
    assert "B" in fig.layout.title.text
