import pytest

from raingauge.cli import COMMANDS, build_parser


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_every_command_has_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([command, "--help"])
    assert exc.value.code == 0


def test_global_options_and_model_choice():
    args = build_parser().parse_args(["--set", "train.epochs=2", "infer", "--audio-dir", "x", "--run", "r"])
    assert args.overrides == ["train.epochs=2"] and args.run == "r"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["infer", "--audio-dir", "x", "--run", "r", "--weights", "w"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["infer"])  # needs --audio-dir or --live
