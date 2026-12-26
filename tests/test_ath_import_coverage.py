"""ATH settings that new imports used to refuse and now read as ATH V2026-09a does."""

import math

import pytest

from hornlab_mesher.config_parser import parse_text_config
from hornlab_mesher.profile_common import eval_param

OSSE = "OSSE = {\n L = 120\n r0 = 12.7\n a0 = 10\n a = 45\n k = 1\n s = 0.7\n n = 4\n q = 0.99\n}\n"
BOX = "Mesh.Enclosure = {\n Spacing = %s\n Depth = %s\n EdgeRadius = 4\n}\n"


@pytest.mark.parametrize("formula,p,value", [
    ("trwu(1,2,3,p)", 0.99, 0.0), ("trwu(1,2,3,p)", 1.5, math.sin(math.pi / 4) ** 3), ("trwu(1,2,3,p)", 2.0, 1.0),
    ("trwd(1,2,3,p)", 0.99, 1.0), ("trwd(1,2,3,p)", 1.5, math.cos(math.pi / 4) ** 3), ("trwd(1,2,3,p)", 2.0, 0.0),
    ("trwu(2,1,2,p)", 1.9, 0.0), ("trwu(2,1,2,p)", 2.1, 1.0), ("trwd(1,1,2,p)", 1.0, 0.0),
])
def test_transitions_are_aths(formula, p, value):
    assert eval_param(formula, p) == pytest.approx(value, abs=1e-12)


def test_only_the_number_at_the_start_of_a_box_size_counts():
    text = OSSE + "ABEC.SimType = 2\n"
    assert (parse_text_config(text + BOX % ("19,20,21,22Curve", "280mm"))["enclosure"]
            == parse_text_config(text + BOX % ("19,20,21,22", "280"))["enclosure"])


def test_an_infinite_baffle_has_no_box():
    text = OSSE + "ABEC.SimType = 1\n"
    assert not parse_text_config(text + BOX % ("19,19,19,19", "280")).get("enclosure")


def test_an_abec_block_does_not_choose_the_baffle():
    assert parse_text_config(OSSE + "ABEC = {\n SimType = 2\n}\n")["mode"] == parse_text_config(OSSE)["mode"]
