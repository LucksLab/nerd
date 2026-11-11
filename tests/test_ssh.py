from nerd.ssh import rsync_base, ssh_base, ssh_destination


def test_ssh_base_enforces_unattended_connection_settings():
    options = {
        "host": "quest-login",
        "user": "abc123",
        "port": 2222,
        "ssh_options": "-t -o BatchMode=no -o RemoteCommand='echo interactive'",
    }

    command = ssh_base(options)

    assert command[:5] == [
        "ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none",
    ]
    assert command[-1] == "-T"
    assert command[command.index("-p") + 1] == "2222"
    assert ssh_destination(options) == "abc123@quest-login"


def test_rsync_uses_the_same_automation_safe_ssh_command():
    command = rsync_base({"host": "quest-login"})

    assert command[:2] == ["rsync", "-e"]
    assert "BatchMode=yes" in command[2]
    assert "RemoteCommand=none" in command[2]
    assert command[2].endswith(" -T")
