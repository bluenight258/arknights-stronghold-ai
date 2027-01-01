from types import SimpleNamespace as NS

import pytest

from agent.stronghold_proto import StrongholdBinaryDecoder


def boards(decoder, key):
    chess = decoder.catalog.key_to_identifier[key]
    me = NS(head=NS(seat=1, round=5))
    mate = NS(head=NS(seat=2, round=5, level=4, hp=12),
              chars=[NS(entity_id=7, chess=chess, equips=())], items=[],
              units=[NS(f=0, e=7, x=2, y=7, d=1)], unknown_char_ids=(), unknown_item_ids=())
    team = decoder._simulation_team([me, mate], [], 5)
    return team["teammates_info"][0]["board"][0], team["mates"][0]["board"][0]


@pytest.mark.parametrize("suffix,elite", [("a", False), ("b", True)])
def test_stand_in_display_and_simulation_are_separate(suffix, elite):
    decoder = StrongholdBinaryDecoder()
    decoder.my_seat = 1
    entry = NS(char_id="char_609_acguad", char_type=1)
    decoder.player_loadout_by_key[2] = {"chess_char_4_23_a": entry}
    shown, simulated = boards(decoder, "chess_char_4_23_" + suffix)
    assert shown["name"] == "Sharp"
    assert shown["elite"] is elite
    assert simulated == dict(shown, name="仇白")


@pytest.mark.parametrize("mapping,expected", [
    ({}, "自选1"), ({"5:2": "char_609_acguad"}, "自选1"),
    ({"5:1": "char_609_acguad"}, "Sharp"),
])
def test_teammate_diy_never_inherits_local_slot(mapping, expected):
    decoder = StrongholdBinaryDecoder()
    decoder.my_seat = 1
    decoder.catalog.set_diy_map({"5:1": "char_1050_chen3"})
    decoder._diy_by_seat[2] = mapping
    key = "chess_char_5_diy1_a"
    shown, simulated = boards(decoder, key)
    assert shown["name"] == simulated["name"] == expected
    assert decoder._resolve_char(decoder.catalog.key_to_identifier[key], 1)[0] == "赤刃明霄陈"
