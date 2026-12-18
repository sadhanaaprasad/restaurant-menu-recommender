"""
Unit tests for the non-AI safety logic (no API key needed).
Run:  python -m pytest tests/test_core.py -q
"""
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import core  # noqa: E402

MENU = core.load_menu(Path(__file__).resolve().parent.parent / "data" / "restaurant_menu.csv").menu


def test_sample_menu_has_at_least_50_valid_rows():
    assert len(MENU) >= 50


def test_missing_column_gives_clear_error():
    bad = io.StringIO("item_id,dish_name,price\nM1,Dosa,100\n")
    with pytest.raises(core.MenuError, match="Missing required column"):
        core.load_menu(bad)


def test_empty_file_gives_clear_error():
    with pytest.raises(core.MenuError):
        core.load_menu(io.StringIO(""))


def test_invalid_rows_are_skipped_not_crashing():
    csv = ("item_id,dish_name,cuisine,veg,spice_level,price,allergens\n"
           "A1,Good Dish,X,Yes,2,100,none\nA2,Bad Price,X,Yes,2,abc,none\nA3,Bad Spice,X,Yes,9,100,none\n")
    rep = core.load_menu(io.StringIO(csv))
    assert list(rep.menu["item_id"]) == ["A1"]
    assert len(rep.dropped_rows) == 2


@pytest.mark.parametrize("text", ["I'm allergic to nuts", "peanut allergy", "cashew-free please",
                                  "no almonds", "I can't eat walnuts", "nut free"])
def test_nut_allergy_always_detected(text):
    assert "nuts" in core.detect_allergens_in_text(text)


def test_liking_paneer_is_not_an_allergy():
    assert core.detect_allergens_in_text("I love paneer and cheese") == set()


def test_no_nut_dish_ever_passes_the_filter():
    prefs = core.Preferences(avoid_allergens=["nuts"])
    fr = core.filter_menu(MENU, prefs, max_rows=500)
    assert all("nuts" not in s for s in fr.candidates["allergen_set"])


def test_impossible_budget_returns_nothing_with_clear_reason():
    fr = core.filter_menu(MENU, core.Preferences(max_budget=10))
    assert fr.candidates.empty
    assert "cheapest" in fr.empty_reason.lower()


def test_invented_dish_is_rejected_and_replaced():
    prefs = core.Preferences(diet="veg", max_budget=300, avoid_allergens=["nuts"])
    fr = core.filter_menu(MENU, prefs)
    ai = {"recommendations": [{"item_id": "FAKE1", "dish_name": "Pepperoni Pizza", "reason": "x"},
                              {"item_id": "M020", "reason": "Kaju curry has nuts!"}],   # real dish but has nuts
          "combo": {"main_item_id": "FAKE2", "side_item_id": "M005"}}
    res = core.verify_recommendations(ai, fr.candidates, MENU, prefs)
    shown = [p["item_id"] for p in res.picks]
    assert "FAKE1" not in shown and "M020" not in shown
    assert len(res.picks) == 3
    assert any("invented" in r for r in res.rejected)
    assert core.safety_audit(res, MENU, prefs) == []


def test_combo_total_is_computed_by_pandas_and_within_budget():
    prefs = core.Preferences(max_budget=200)
    fr = core.filter_menu(MENU, prefs)
    combo = core.best_combo(fr.candidates, 200)
    assert combo is not None
    assert combo["total"] == combo["main"]["price"] + combo["side"]["price"]
    assert combo["total"] <= 200
