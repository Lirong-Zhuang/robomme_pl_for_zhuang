import pytest

from harness.verification_window import VerificationWindow


def test_unset_overrides_keep_the_task_config_defaults() -> None:
    config = {"k": 3, "interval": 16, "views": ["overall", "wrist"]}
    window = VerificationWindow.from_task_config(config)
    assert window.views_by_timepoint(3) == [("overall", "wrist")] * 3
    assert window.prompt_parameters(config)["history_sizes"] == {"overall": 3, "wrist": 3}


def test_overall_and_wrist_limits_can_differ_in_either_direction() -> None:
    config = {"k": 3, "interval": 16, "views": ["overall"]}
    overall_longer = VerificationWindow.from_task_config(config, overall_override=4, wrist_override=2)
    assert overall_longer.views_by_timepoint(4) == [
        ("overall",), ("overall",), ("overall", "wrist"), ("overall", "wrist"),
    ]
    assert overall_longer.views_by_timepoint(2) == [("overall", "wrist")] * 2
    wrist_longer = VerificationWindow.from_task_config(config, overall_override=1, wrist_override=3)
    assert wrist_longer.views_by_timepoint(3) == [("wrist",), ("wrist",), ("overall", "wrist")]
    assert wrist_longer.enabled_views == ("overall", "wrist")
    assert wrist_longer.capacity == 3


def test_cli_overrides_win_per_view_and_zero_disables_wrist() -> None:
    config = {"k": 3, "interval": 16, "views": ["overall"], "history_sizes": {"overall": 5, "wrist": 2}}
    window = VerificationWindow.from_task_config(config, wrist_override=0)
    assert window.views_by_timepoint(5) == [("overall",)] * 5
    assert window.enabled_views == ("overall",)
    assert window.prompt_parameters(config)["history_sizes"] == {"overall": 5, "wrist": 0}
    assert config["history_sizes"]["wrist"] == 2


@pytest.mark.parametrize("configured", [{"overall": 0}, {"wrist": -1}, {"rear": 2}, {"wrist": True}])
def test_invalid_task_view_history_is_rejected(configured: dict) -> None:
    config = {"k": 3, "interval": 16, "views": ["overall"], "history_sizes": configured}
    with pytest.raises(ValueError, match="history_sizes"):
        VerificationWindow.from_task_config(config)
