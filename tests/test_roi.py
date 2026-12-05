import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("roi", ROOT / "scripts" / "roi.py")
roi = importlib.util.module_from_spec(spec)
sys.modules["roi"] = roi  # dataclasses need the module registered before exec
spec.loader.exec_module(roi)


def inputs(**kw):
    base = dict(accounts_per_month=1000, unit_value=10, model_cost_per_account=0.5, rule_cost_per_account=1.0,
                build_hours=100, hourly_rate=100, upkeep_hours_per_month=10, hosting_per_month=0)
    base.update(kw)
    return roi.Inputs(**base)


def test_arithmetic_with_round_numbers():
    o = roi.compute(inputs())
    assert o["saving_per_account"] == 5.0
    assert o["monthly_saving"] == 5000.0
    assert o["running_cost_per_month"] == 1000.0
    assert o["net_benefit_per_month"] == 4000.0
    assert o["build_cost"] == 10000.0
    assert o["payback_months"] == 2.5
    assert o["breakeven_accounts_per_month"] == 200.0


def test_never_pays_when_volume_is_too_low():
    o = roi.compute(inputs(accounts_per_month=100))  # saves 500 a month, costs 1,000 to run
    assert o["net_benefit_per_month"] < 0 and o["payback_months"] is None


def test_never_pays_when_model_is_no_better():
    o = roi.compute(inputs(model_cost_per_account=1.0))
    assert o["breakeven_accounts_per_month"] is None and o["payback_months"] is None


def test_defaults_match_the_measured_results():
    m, r = roi.measured_defaults()
    d = roi.Inputs()
    assert abs(d.model_cost_per_account - m) < 0.0005 and abs(d.rule_cost_per_account - r) < 0.0005


def test_cli_json_and_negative_formatting():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "roi.py"), "--json", "--accounts-per-month", "100"], capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["outputs"]["payback_months"] is None
    assert roi.money(-12.5) == "-$12.50" and roi.money(1234.5) == "$1,234.50"
