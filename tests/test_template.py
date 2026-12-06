import pandas as pd
import pytest

import cwta
from cwta.template import parse_bool, parse_color, parse_max_stage, read_config

EXPECTED = {
    "CWTA_Template_NEW.xlsx": (0.3505626366787623, 16),
    "CWTA_Generic_Efficacy_Template.xlsx": (0.03633944222393183, 12),
    "CWTA_Advanced_Cancer_Efficacy_RECIST_1.1_Template.xlsx": (0.010923944587813884, 43),
    "CWTA_CTCAE_Toxicity_Template.xlsx": (0.023818331802677103, 18),
}


def config_sheet(settings: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {"Format Category": list(settings.keys()), "Preference": list(settings.values())}
    )


def write_template(path, df, settings, data_sheet="Rapid Analysis Data", config_name="Configs"):
    with pd.ExcelWriter(path) as writer:
        df.to_excel(writer, sheet_name=data_sheet, index=False)
        config_sheet(settings).to_excel(writer, sheet_name=config_name, index=False)
    return path


@pytest.mark.parametrize("name", EXPECTED)
def test_templates_give_expected_results(templates, name):
    p_value, state_1_total = EXPECTED[name]
    result = cwta.analyze_template(templates / name)
    assert result.p_value == pytest.approx(p_value, rel=1e-12)
    counts = result.state_counts().set_index("State")
    assert counts.loc[1, "Total"] == state_1_total


def test_excel_and_dataframe_give_the_same_result(templates):
    path = templates / "CWTA_Template_NEW.xlsx"
    from_excel = cwta.analyze_template(path)
    df = pd.read_excel(path, sheet_name="Rapid Analysis Data")
    from_df = cwta.analyze(
        df, control="Placebo", experimental="Beta-Blocker", max_stage=4, max_absorbing=True
    )
    assert from_df.p_value == from_excel.p_value


def test_settings_are_used(tmp_path, long_df, result):
    settings = {
        "control_arm": "A",
        "experimental_arm": "B",
        "max_stage": 3,
        "max_absorbing": "no",
        "control_name": "Placebo",
        "experimental_name": "Drug",
        "control_colour": "Red: #FF0000",
        "figure_title": "My trial",
    }
    path = write_template(tmp_path / "t.xlsx", long_df, settings, "Data", "Settings")
    loaded = cwta.analyze_template(path, data_sheet="Data", config_sheet="Settings")
    assert loaded.p_value == result.p_value
    assert loaded.max_absorbing is False
    assert (loaded.control_name, loaded.experimental_name) == ("Placebo", "Drug")

    fig = loaded.plot(x_title="Months")
    assert fig.layout.title.text == "My trial"
    assert fig.layout.xaxis.title.text == "Months"
    assert fig.data[0].line.color == "#FF0000"
    assert loaded.plot(title="Other").layout.title.text == "Other"


def test_labels_and_colors_are_optional(tmp_path, long_df, result):
    settings = {"control_arm": "A", "treatment_arm": "B", "max_stage": 3, "max_absorbing": True}
    loaded = cwta.analyze_template(write_template(tmp_path / "t.xlsx", long_df, settings))
    assert loaded.p_value == result.p_value
    assert loaded.control_name == "A"


def test_missing_settings_raise(tmp_path, long_df):
    path = write_template(tmp_path / "t.xlsx", long_df, {"control_arm": "A", "max_stage": 3})
    with pytest.raises(ValueError, match="experimental_arm"):
        cwta.analyze_template(path)


def test_read_config_prefers_experimental_keys_and_skips_blanks():
    config = read_config(
        config_sheet(
            {
                "treatment_arm": "old",
                "experimental_arm": "new",
                "treatment_name": "Drug",
                "figure_title": None,
                None: "ignored",
            }
        )
    )
    assert config == {"experimental_arm": "new", "experimental_name": "Drug"}


def test_read_config_uses_treatment_key_when_experimental_is_blank():
    config = read_config(config_sheet({"experimental_arm": None, "treatment_arm": "old"}))
    assert config == {"experimental_arm": "old"}


@pytest.mark.parametrize("value", [True, "TRUE", "yes", "1", 1, 1.0])
def test_parse_bool_true(value):
    assert parse_bool(value) is True


@pytest.mark.parametrize("value", [False, "false", "No", "0", 0, 0.0])
def test_parse_bool_false(value):
    assert parse_bool(value) is False


def test_parse_bool_rejects_other_text():
    with pytest.raises(ValueError, match="true or false"):
        parse_bool("maybe")


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Black: #000000", "#000000"), ("#abcdef", "#abcdef"), ("red", "red")],
)
def test_parse_color(value, expected):
    assert parse_color(value) == expected


@pytest.mark.parametrize("value", [4, 4.0, "4", "4.0", " 4.0 "])
def test_parse_max_stage_accepts_whole_numbers(value):
    assert parse_max_stage(value) == 4
    assert isinstance(parse_max_stage(value), int)


@pytest.mark.parametrize("value", ["4.5", 4.5, "four", "nan", "inf"])
def test_parse_max_stage_rejects_other_values(value):
    with pytest.raises(ValueError, match="max_stage must be a whole number"):
        parse_max_stage(value)


def test_template_max_stage_may_be_text_with_decimal(tmp_path, long_df):
    settings = {
        "control_arm": "A",
        "experimental_arm": "B",
        "max_stage": "3.0",
        "max_absorbing": True,
    }
    path = write_template(tmp_path / "t.xlsx", long_df, settings)
    assert cwta.analyze_template(path).max_stage == 3


def test_max_absorbing_must_be_set(tmp_path, long_df):
    settings = {"control_arm": "A", "experimental_arm": "B", "max_stage": 3}
    path = write_template(tmp_path / "t.xlsx", long_df, settings)
    with pytest.raises(ValueError, match="max_absorbing"):
        cwta.analyze_template(path)


def template_with(tmp_path, long_df, **extra):
    settings = {"control_arm": "A", "experimental_arm": "B", "max_stage": 3, "max_absorbing": True}
    path = write_template(tmp_path / "t.xlsx", long_df, {**settings, **extra})
    return cwta.analyze_template(path)


@pytest.mark.parametrize(
    ("choice", "symbol"),
    [("Vertical Line (|)", "line-ns"), ("X (x)", "x"), ("Tri Up (Y)", "y-up")],
)
def test_censoring_symbol_is_used(tmp_path, long_df, choice, symbol):
    fig = template_with(tmp_path, long_df, censoring_symbol=choice).plot()
    assert [trace.marker.symbol for trace in fig.data[2:]] == [symbol, symbol]


def test_censoring_symbol_none_hides_markers(tmp_path, long_df):
    fig = template_with(tmp_path, long_df, censoring_symbol="None").plot()
    assert len(fig.data) == 4  # "None" reads as blank in Excel, so the default x is kept
    fig = template_with(tmp_path, long_df, censoring_symbol="none").plot()
    assert len(fig.data) == 2


def test_unknown_censoring_symbol_warns(tmp_path, long_df):
    with pytest.warns(UserWarning, match="censoring_symbol"):
        fig = template_with(tmp_path, long_df, censoring_symbol="Star").plot()
    assert fig.data[2].marker.symbol == "x"


def test_text_font_and_time_unit_are_used(tmp_path, long_df):
    loaded = template_with(tmp_path, long_df, text_font="Arial", time_unit="month")
    for fig in (loaded.plot(), loaded.plot_state_counts(), loaded.plot_states_over_time("control")):
        assert fig.layout.font.family == "Arial"
    assert loaded.plot().layout.xaxis.title.text == "Time (months)"
    assert loaded.plot(x_title="Weeks").layout.xaxis.title.text == "Weeks"


def test_unused_settings_warn_only_when_unusual(tmp_path, long_df, recwarn):
    template_with(tmp_path, long_df, time_interval=1, figure_format="PNG", figure_dpi=600)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match=r"time_interval=3.*figure_format='SVG'"):
        template_with(tmp_path, long_df, time_interval=3, figure_format="SVG")
