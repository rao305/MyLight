from mylight.cli import main


def test_help_exits_cleanly(capsys):
    assert main([]) == 0
    assert "mylight" in capsys.readouterr().out


def test_planned_command_reports_not_implemented(capsys):
    assert main(["replay"]) == 2
    assert "not implemented" in capsys.readouterr().out
