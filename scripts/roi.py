"""ROI of using the model to triage credit-card accounts, versus a simple rule.   python scripts/roi.py [--flag value ...] [--json]

MEASURED (from results/reference_policies.json, validation set, hypothetical 10:1 cost ratio):
  cost per account of the model and of the best simple rule, in units of one wrongly flagged good customer.
HYPOTHETICAL (replace with the client's own numbers; nothing below is from the data):
  accounts per month, the money value of one cost unit, build hours, hourly rate, upkeep and hosting.
The baseline is a simple rule (flag any account late in any of the last six months). For a more conservative case pass
--rule-cost-per-account 0.779, the cost of flagging everybody, the cheapest of the reference policies at this ratio.
Default numbers were chosen for illustration on 5 Dec 2026; no live prices are used.
"""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

REF = Path(__file__).resolve().parent.parent / "results" / "reference_policies.json"


def measured_defaults() -> tuple[float, float]:
    pol = json.loads(REF.read_text())["policies"]
    rules = [v["cost_per_account"] for k, v in pol.items() if k.startswith("rule")]
    return pol["model at cost-optimal threshold"]["cost_per_account"], min(rules)


@dataclass
class Inputs:
    accounts_per_month: float = 5000           # hypothetical
    unit_value: float = 10.0                   # hypothetical: money value of one cost unit (a wrongly flagged good customer)
    model_cost_per_account: float = 0.672      # measured (validation, 10:1 ratio)
    rule_cost_per_account: float = 0.961       # measured: best simple rule (any of the last 6 months late)
    build_hours: float = 400                   # hypothetical: build, validation, integration, sign-off
    hourly_rate: float = 90.0                  # hypothetical
    upkeep_hours_per_month: float = 20         # hypothetical: monitoring, refits, reviews
    hosting_per_month: float = 20.0            # hypothetical


def compute(i: Inputs) -> dict:
    saving_per_account = (i.rule_cost_per_account - i.model_cost_per_account) * i.unit_value
    monthly_saving = saving_per_account * i.accounts_per_month
    running = i.upkeep_hours_per_month * i.hourly_rate + i.hosting_per_month
    net = monthly_saving - running
    build = i.build_hours * i.hourly_rate
    payback = build / net if net > 0 else None
    breakeven = running / saving_per_account if saving_per_account > 0 else None  # accounts a month at which saving covers running cost
    return {"saving_per_account": saving_per_account, "monthly_saving": monthly_saving, "running_cost_per_month": running,
            "net_benefit_per_month": net, "build_cost": build, "payback_months": payback, "breakeven_accounts_per_month": breakeven}


def money(x: float) -> str:
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def main() -> None:
    m, r = measured_defaults()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in asdict(Inputs(model_cost_per_account=m, rule_cost_per_account=r)).items():
        p.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    inputs = Inputs(**{k: getattr(args, k) for k in asdict(Inputs())})
    out = compute(inputs)
    if args.json:
        print(json.dumps({"inputs": asdict(inputs), "outputs": out}, indent=2))
        return
    pb = out["payback_months"]
    be = out["breakeven_accounts_per_month"]
    print(f"Saving per account vs the simple rule  {money(out['saving_per_account'])}")
    print(f"Monthly saving                         {money(out['monthly_saving'])}")
    print(f"Running cost per month                 {money(out['running_cost_per_month'])}")
    print(f"Net benefit per month                  {money(out['net_benefit_per_month'])}")
    print(f"One-off build cost                     {money(out['build_cost'])}")
    print(f"Payback                                {'never at these inputs' if pb is None else f'{pb:.1f} months'}")
    print(f"Break-even accounts a month            {'never' if be is None else f'{be:,.0f}'}")


if __name__ == "__main__":
    main()
