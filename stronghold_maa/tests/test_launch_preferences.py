import json

import pytest

from agent.launch_preferences import load_launch_choices, save_launch_choices


def test_restore_inactive_choices_only(tmp_path):
    path = tmp_path / "presets" / "workbench_preferences.json"
    prefs = dict(mode="auto", brainZone="coop", lastCoopModelId="unified_metav3",
                 lastSoloModelId="models/solo20_junge_tiny3.onnx",
                 decisionMode="model", avoid=["炎", "乌萨斯"], farmBadges=True,
                 autoNext=True, scale="0.9", packetLiveSource="live://npcap",
                 packetEngine="node", perceptionMode="packet_fast",
                 device="adb-native", adbAddress="127.0.0.1:16384",
                 preferredManualStrategy="band_jesica", manualLockStrategy=False,
                 coopCustomFallbacks={"unified_metav3": ["band_jesica", "band_ioleta"]})
    save_launch_choices(path, dict(prefs, paused=True, ready=True, password="private",
                                   pending_commands=[{"command": "sell"}],
                                   packetSource="file:///D:/log.pcapng", task="run"))
    assert load_launch_choices(path) == prefs
    save_launch_choices(path, {"farmBadges": False, "autoNext": False, "avoid": []})
    assert load_launch_choices(path) == dict(prefs, farmBadges=False, autoNext=False, avoid=[])
    assert "private" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("payload", ["", "null", "[]", '{"version":1,"settings":[]}',
                                      '{"version":2,"settings":{"mode":"auto"}}', "broken"])
def test_launch_choices_ignore_corrupt_config(tmp_path, payload):
    path = tmp_path / "prefs.json"
    path.write_text(payload, encoding="utf-8")
    assert load_launch_choices(path) == {}
    assert save_launch_choices(path, {"mode": "dry"}) == {"mode": "dry"}


def test_launch_choices_restrict_types_and_paths(tmp_path):
    path = tmp_path / "prefs.json"
    with pytest.raises(ValueError):
        save_launch_choices(path, {"mode": "exec", "adbAddress": "192.0.2.9:81",
                                   "lastSoloModelId": "models/../../foo.onnx",
                                   "packetLiveSource": "https://example.com", "hotkeys": "true",
                                   "lastCoopModelId": "xx/unknown"})
    assert not path.exists()
    assert save_launch_choices(path, {"farmBadges": True, "autoNext": False,
                                      "ldAddress": "127.0.0.1:5555"}) == {
        "farmBadges": True, "autoNext": True, "ldAddress": "127.0.0.1:5555",
    }
    assert not list(tmp_path.glob("*.part"))
