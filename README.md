# Does a neural network beat gradient boosting on credit-card default? A full model lifecycle, checked at every step

**Short answer, measured: no, it ties.** On 5,993 held-out accounts, a PyTorch network scored ROC-AUC 0.785 and gradient boosting 0.787. The gap (+0.003 for boosting, 95% interval −0.002 to +0.007) is inside the noise. Both beat logistic regression by 0.006 to 0.009. So the demo serves the simpler model and shows the network beside it. What this project is for is the process around that answer: an audit of the raw data, a split frozen before any modelling, equal tuning budgets, one look at the test set, calibrated scores, a cost-based decision rule, a group audit, a drift check, and a service you can call.

Give it six months of an account's repayment history and it returns a calibrated chance of default, a band (lower risk, refer to a person, higher risk), and the factors driving the score.

> **A method demonstration, not a lending tool.** The data is 2005 Taiwan, one card issuer. The costs behind the bands are hypothetical. Do not enter real customer data.

**Live demo:** https://credit-default-model-2ltq.onrender.com/ (a free server, so the first load after a quiet spell can take about a minute). Or run it locally (see [Run it](#run-it)). Three starter inputs are built into the form:
1. *A clear lower-risk account.* Scores about 2.6%.
2. *A borderline account.* Scores about 8.7% and is sent to a person.
3. *An invalid input (age 5, repayment status 99).* The service rejects it and names the fields.

![The scoring form with the borderline account scored: band, probability, the PyTorch model's number beside it, and what drives the score](docs/demo-form.png)

## How to judge this project in 60 seconds

| The question | What was done | Where to see it |
| --- | --- | --- |
| **Does it work?** | Raw data to a served model: audit, cleaning, features, three model families, calibration, decision rule, API and form. 30 tests, including train/serve parity. | [`src/creditrisk/`](src/creditrisk), [`app/`](app), [`tests/`](tests) |
| **Is it measured?** | Split frozen before modelling; same tuning budget for every family; five seeds for the network; test set scored once with bootstrap intervals; a guard test stops other code reading test labels. | [Results](#results), [`results/`](results), [`AGENTS.md`](AGENTS.md) |
| **Are the limits stated?** | 2005 Taiwan data, random split, hypothetical costs, group gaps reported but not fixed. | [Honest limits](#honest-limits), [`MODEL_CARD.md`](MODEL_CARD.md) |
| **Does it pay?** | A calculator with measured model cost against simple rules and hypothetical volumes, including where it never pays. | [ROI](#roi-what-this-would-be-worth), [`scripts/roi.py`](scripts/roi.py) |

## The problem it solves

A lender, card issuer or insurer deciding who to review, limit or contact has too few people for too many accounts. A model that ranks accounts well saves effort. A model nobody can check is a risk of its own: it can leak the answer, hide a bias, drift as customers change, or be chosen because it looks clever.

So the controls here are the point. The split and the tuning rules stop the model flattering itself. Calibration makes the number mean what it says. The cost rule turns a score into an action with its assumptions visible. The group audit and the drift check are what a model-risk reviewer asks for next.

## The result, in one sentence

We would know the neural network was worth building if its held-out ROC-AUC rose clearly above gradient boosting's 0.787 on 5,993 accounts. It reached 0.785, a tie, so the simpler model is the one served (single dataset, random split, single test scoring).

## Why a neural network, and when not to use one

| | Logistic regression | Gradient boosting | PyTorch MLP |
| --- | --- | --- | --- |
| Test ROC-AUC (95% interval) | 0.778 (0.763 to 0.792) | **0.787** (0.773 to 0.801) | 0.785 (0.771 to 0.798) |
| Validation ROC-AUC | 0.770 | 0.783 | 0.782 (five-seed mean 0.780) |
| Test calibration error | 0.014 | 0.011 | 0.010 |
| Moving parts to maintain | 1 pipeline | 1 pipeline | pipeline, embeddings, ONNX export |
| Tuning budget | 20 trials | 20 trials | 20 trials, then 5 seeds |

On tabular data of this size the network had no edge. Run to run it moves by about 0.002 AUC (five seeds, test sd 0.0021), which is as large as its gap to boosting. I would use the network only if the inputs were richer than a 23-column table, for example free text or long transaction sequences. Here, the boosted model is cheaper to explain, to serve and to keep.

![Left: test AUC with 95% intervals for the three models. Middle: calibration on the validation set. Right: cost per account of simple policies against the model at a hypothetical 10:1 cost ratio](docs/results.png)

## Results

### Accuracy on the held-out test set (scored once)

| | Logistic | Boosting | PyTorch MLP |
| --- | --- | --- | --- |
| ROC-AUC | 0.7784 | **0.7873** | 0.7847 |
| PR-AUC | 0.5565 | **0.5675** | 0.5568 |
| KS | 0.4349 | 0.4356 | **0.4402** |
| Brier score | 0.1339 | **0.1325** | 0.1332 |

- **Boosting vs PyTorch:** +0.0026 AUC, 95% interval −0.0018 to +0.0073. A tie.
- **Logistic vs the other two:** −0.0088 vs boosting (−0.0152 to −0.0023) and −0.0062 vs PyTorch (−0.0120 to −0.0002). Small, and the second interval only just excludes zero.
- **Protected attributes:** leaving SEX and MARRIAGE out of the model costs about 0.001 to 0.002 validation AUC (logistic +0.0017, boosting +0.0010 if they are added). They stay out and are used only for the group audit.

### Turning a score into an action

Costs are **hypothetical**: a missed default costs 10 times a wrongly flagged good customer, with 10% human-review capacity. The threshold (0.087) was chosen on the validation set. The theory for calibrated scores gives 1/(1+10) = 0.091.

| Policy (validation set) | Share flagged | Cost per account |
| --- | --- | --- |
| Flag nobody | 0% | 2.213 |
| Flag everybody | 100% | 0.779 |
| Rule: last payment 1+ months late | 23.5% | 1.186 |
| Rule: any of the last 6 months late | 34.7% | 0.961 |
| **Model at the cost-optimal threshold** | 74.4% | **0.672** |

- On the test set the model costs 0.698 per account, against 0.779 for flagging everybody.
- **The cost ratio decides a lot.** At 20:1 the model (0.786) no longer beats flagging everybody (0.779). With a 22% default rate and AUC near 0.79, a high ratio leaves little room. [`MODEL_CARD.md`](MODEL_CARD.md) has the full sensitivity table.
- **Bands on the test set:** lower risk is 21% of accounts with a 5.5% default rate; refer is 10% with 9.1%; higher risk is 68% with 29.2%.

### Fairness audit, drift check and serving

- **Group audit (test set):** predicted and observed default rates are close in every group of 100 or more accounts (largest gap 0.020). Flag rates differ by age and education, as do the observed default rates. The audit reports this; it does not claim to fix it. Groups under 100 accounts are marked as too small to read.
- **Drift check (synthetic):** a mild made-up shift moves one input to "moderate" (repayment status, PSI 0.127) while the score PSI stays stable at 0.05. A severe made-up shift gives score PSI 0.85 and a significant shift in four inputs. Input drift shows before score drift, which is why both are watched.
- **Serving:** the service needs no PyTorch (the network runs through ONNX; ONNX and PyTorch outputs agree to within 2×10⁻⁷). Peak memory was 217 MB over 40 requests on my machine, about 87 ms per score including the reasons, against a 512 MB free tier. A clean environment with only the serving requirements gave identical scores. The Docker image could not be built on my machine (Docker would not start); it was built by Render on deploy, and the live service returns the same scores as my local run for all four starter inputs.

## ROI: what this would be worth

The calculator (`python scripts/roi.py`) uses two measured inputs, the model's and the best simple rule's cost per account (0.672 and 0.961, validation set, 10:1), and **hypothetical** business inputs: 5,000 accounts a month, $10 as the money value of one cost unit, 400 build hours (build, validation, integration, sign-off), 20 upkeep hours a month, $90 an hour, $20 hosting.

| Output | Value |
| --- | --- |
| Saving per account vs the simple rule | $2.90 |
| Monthly saving | $14,475 |
| Running cost per month | $1,820 |
| Net benefit per month | $12,655 |
| One-off build cost | $36,000 |
| **Payback** | **2.8 months** |
| Break-even volume | 629 accounts a month |

- **Volume decides.** At 1,000 accounts a month payback is 33.5 months. At 500 it never pays: running cost exceeds the saving.
- **The baseline matters.** Against the harsher comparison, flagging everybody (cost 0.779), the saving falls to $1.07 per account, payback is 10.2 months and break-even is 1,698 accounts a month.
- **Upkeep dominates model cost.** Scoring an account costs fractions of a cent. The 20 hours a month of monitoring and refits are the real running cost.
- **In a real engagement** the first task is replacing the hypothetical figures: the loss on a real default, the cost of a wrong flag, and the current process's cost per account, measured on the client's own history.

## The four questions applied

| Question | Answer in this project |
| --- | --- |
| **Opportunity** | A ranking task with enough history, where a modest AUC gain has a money value. Tested against rules and a linear model, not assumed. |
| **Business case** | Measured cost against simple policies, hypothetical volumes and values, and the break-even volume. |
| **Governance** | Frozen split, equal budgets, one test scoring, calibration, group audit, drift check, model card, input validation and rate limits. |
| **Adoption** | Three bands rather than a yes/no, a "refer to a person" band sized by review capacity, and plain-language reasons per score. Not tested with real users. |

## How this was built

- **Audited the data before cleaning it.** 35 duplicate rows, undefined codes in EDUCATION (345 rows) and MARRIAGE (54), and PAY codes 0 and −2 on 49% and 9% of first-month statuses that the source never defines. Each cleaning rule came from a count, and the undefined PAY codes were left alone rather than guessed.
- **Froze the rules before modelling.** Split, tuning budget, and selection by validation AUC were fixed first. A test fails if any code outside `scripts/final_test.py` reads test labels, and that script refuses to run twice.
- **Reported the result that does not flatter the network.** It tied boosting.
- **Fixed a sloppy first ROI.** My first set of hypothetical inputs gave a payback of 0.1 months. That was not believable, so I rebuilt them around a realistic build effort and volume, and added a harsher baseline.
- **Labelled assumptions.** Costs, review capacity, volumes and the drift scenarios are marked hypothetical or synthetic wherever they appear.

## Honest limits

- **One dataset: a Taiwanese issuer, 2005.** Nothing here says how the model behaves on another population or today.
- **Random split.** The data has no dates, so I could not test how the model ages. A real project would validate out of time.
- **Single test scoring, intervals from resampling.** They reflect sampling noise, not the uncertainty of choosing a model.
- **Hypothetical costs.** The cost ratio, review capacity and money values are assumptions. The bands move with them: at 10:1 the optimal rule flags 74% of accounts.
- **The PyTorch seed was picked on validation.** The five-seed test results are in [`results/test_results.json`](results/test_results.json) so the chosen seed is not the only number shown.
- **Reason codes are indicative.** They come from replacing a group of inputs with typical values. They are not an adverse-action notice.
- **No mitigation for group gaps.** The audit reports them; it does not claim fairness.

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
python scripts/fetch_data.py                      # downloads the UCI file and checks its SHA-256
python -m creditrisk.audit                        # writes reports/data_audit.md
python -m creditrisk.train                        # tunes and fits all three families (about 80 seconds on a laptop)
python scripts/choose_decision.py                 # thresholds and refer band, on validation only
python scripts/final_test.py                      # the one test scoring; refuses to run twice
python scripts/export_serving.py                  # ONNX export and typical values for the service
PYTHONPATH=src uvicorn app.main:app --port 8000   # http://127.0.0.1:8000
python scripts/roi.py                             # payback calculator
python -m pytest                                  # 30 tests, no network needed once the data is downloaded
```

`python scripts/reference_policies.py`, `ablation.py`, `drift_demo.py`, `make_figures.py` and `make_model_card.py` regenerate the other results and figures.

## Data and credit

UCI Machine Learning Repository, "Default of Credit Card Clients", I-Cheng Yeh, DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H), licensed CC BY 4.0. Yeh, I-C. and Lien, C-H. (2009), *Expert Systems with Applications*. Unofficial and not affiliated with the dataset's authors or the UCI repository.

## Have a model you are weighing, or a decision you cannot yet defend?

Bring it to a 30-minute coffee chat: https://calendly.com/alimyataza/coffee-chat · https://amyataza.github.io
