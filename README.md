# Loan Approval Fairness Audit

I trained a mortgage approval model on public HMDA data and then audited it for bias against protected groups. Then I tried three standard ways of reducing that bias (one before training, one during, one after) and compared what each one costs in accuracy.

The short version: a model trained on lender decisions picks up the lenders' racial gap almost exactly, even though race is never an input. Location features are a big part of how it does that. Reweighing the training data shrank the gap the most for free, while the stronger fixes either hurt accuracy a lot or would be illegal for a real lender to use.

## Why fairness in lending matters

Mortgage decisions decide who gets to buy a home, which is one of the main ways families build wealth in the US. Lending discrimination has a long history (redlining being the obvious example), and the Equal Credit Opportunity Act (ECOA) and Fair Housing Act make it illegal to discriminate on race, ethnicity, sex, age, and other attributes. Models trained on past decisions can quietly repeat old patterns, so it's worth checking.

Following ECOA, **race, ethnicity, sex, and age are never used as model inputs** in this project. They're only used afterwards to measure how the model treats each group.

## Data

[HMDA](https://ffiec.cfpb.gov/data-browser/) (Home Mortgage Disclosure Act) data, downloaded from the FFIEC public API. I used **Maryland, 2023**:

- Started with 145,879 applications that got an approve/deny decision (withdrawn and incomplete ones are dropped).
- Kept home-purchase, first-lien, closed-end loans on single-family homes for personal use: **64,037 applications, 90.8% approved**.
- Outcome: approved (originated or approved but not accepted) vs. denied.
- Split 60/20/20 into train/validation/test, stratified on the outcome, seed 42. All plots and numbers below are on the test set unless they say otherwise.

Model features: loan amount, loan-to-value, property value, income, debt-to-income, loan term, loan type (conventional/FHA/VA/USDA), occupancy, number of units, conforming limit, application channel, credit score model type, whether there's a co-applicant, lender (top 50 + other), and location (county and census tract stats like tract minority %, tract income, and housing age).

I dropped columns that leak the outcome. Interest rate, loan costs, points, and lender credits are only filled in for approved loans, and a few others (purchaser type, HOEPA status, preapproval, AUS used) are set to "not applicable" for denials. Leaving them in makes the model look much better than it is.

## Setup and running

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

The first run downloads about 54 MB from the FFIEC API. The whole thing takes about 5 minutes on a laptop, mostly ExponentiatedGradient. Tables are written to `results/*.csv` and plots to `results/*.png`. No API key is needed. If you add one for something else, put it in a `.env` file (it's git-ignored).

Settings like the state, year, and feature lists are in `src/config.py`. The versions in `requirements.txt` are pinned to numpy 1.x because my Python was an Intel build; on a newer setup you can loosen them.

```
run_pipeline.py     runs every step in order
src/config.py       settings, feature lists, leaky columns
src/data.py         download, cleaning, train/val/test split
src/eda.py          exploratory analysis
src/models.py       logistic regression + gradient boosting, metrics
src/fairness.py     fairlearn metrics, proxy analysis
src/mitigation.py   reweighing, ExponentiatedGradient, ThresholdOptimizer
src/plots.py        all figures
```

## Results

### Baseline models

| Model | Accuracy | Balanced accuracy | AUC | Precision | Recall |
|---|---|---|---|---|---|
| Logistic regression | 0.892 | 0.674 | 0.794 | 0.940 | 0.941 |
| Gradient boosting | 0.905 | 0.728 | 0.835 | 0.950 | 0.945 |

Since 91% of applications are approved, accuracy isn't very informative (approving everyone gets 91%). I put more weight on AUC and balanced accuracy. Each model has a weight on the denied class, tuned so it approves about the same share of applicants as the lenders did (about 91%), which keeps the models comparable.

### Fairness audit

On the test set, lenders approved 93.9% of white applicants, 90.4% of Asian applicants, and 85.7% of Black applicants. The gradient boosting model approves 94.1%, 89.4%, and 83.8%, so it reproduces the gap and makes it slightly bigger.

![Baseline models by race](results/audit_baseline_by_race.png)

- **Demographic parity difference (race): 0.103.** That's a 10-point gap in approval rates between white and Black applicants.
- **Disparate impact ratio: 0.89**, so it technically passes the 80% rule. But when almost everyone is approved, the 80% rule barely means anything. Looking at denials instead, Black applicants are denied **2.75x as often** as white applicants (16.2% vs. 5.9%).
- **False negatives:** among applicants the lender approved, the model wrongly denies 8.9% of Black applicants vs. 3.7% of white applicants.
- **False positives:** among applicants the lender denied, the model approves 60% of white applicants but only 40% of Black applicants. So it gives white applicants more benefit of the doubt in both directions.
- Gaps by ethnicity, sex, and age (62+) are much smaller (demographic parity differences of 0.024 or less).

Groups with fewer than 300 test applicants (American Indian, Pacific Islander, and multi-race applicants, combined as "Other minority", n = 107) are left out of the gap metrics because their rates are too noisy. "Joint" and "not available" applications are also excluded from the comparisons.

### Proxy variables

![Proxy analysis](results/proxy_analysis.png)

Race isn't an input, but the features can still tell the model a lot about it. I trained a separate classifier to predict race (Black vs. white) from different groups of features:

- Tract minority % alone predicts race with an AUC of 0.81.
- All location features together: 0.83.
- All model features together: 0.88.

Dropping the location features entirely didn't hurt the model at all (AUC 0.835 both ways) but cut the race gap from 0.103 to 0.086, and the equalized odds difference from 0.199 to 0.160. So the location features add almost nothing to predicting approval, while acting partly as a stand-in for race. A real lender would want to justify using them. The other features (DTI, loan-to-value, FHA vs. conventional) also differ by race, which is why removing location only closes part of the gap.

### Mitigation

All three methods are built on the gradient boosting model, with race as the group being protected.

![Fairness vs accuracy tradeoff](results/tradeoff.png)

| Model | Stage | Approved | Balanced acc. | AUC | DP diff | DI ratio | Equal opp. diff | Equalized odds diff |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | Baseline | 90.9% | 0.674 | 0.794 | 0.107 | 0.886 | 0.072 | 0.159 |
| Gradient boosting | Baseline | 90.3% | 0.728 | 0.835 | 0.103 | 0.891 | 0.052 | 0.199 |
| Reweighing | Pre | 90.1% | 0.732 | 0.832 | 0.074 | 0.921 | 0.025 | 0.141 |
| ExpGrad (demographic parity) | In | 85.4% | 0.689 | 0.710 | 0.039 | 0.955 | 0.037 | 0.103 |
| ExpGrad (equalized odds) | In | 74.6% | 0.677 | 0.742 | 0.041 | 0.946 | 0.008 | 0.131 |
| ThresholdOpt (demographic parity) | Post | 76.1% | 0.741 | 0.835 | 0.034 | 0.956 | 0.055 | 0.083 |
| ThresholdOpt (equalized odds) | Post | 78.3% | 0.728 | 0.835 | 0.046 | 0.943 | 0.037 | 0.076 |

What I took from this:

- **Reweighing** was the clear winner for me. It cut the demographic parity gap by about 30% and halved the equal opportunity gap, with no loss in accuracy and no change in how many people get approved. It's also simple and only touches training.
- **ExponentiatedGradient** got the gaps down further, but AUC dropped from 0.835 to 0.71-0.74, and the equalized odds version approves only 75% of applicants. Much of the "fairness" comes from denying more people across the board, which isn't really what you want.
- **ThresholdOptimizer** got the lowest gaps while keeping balanced accuracy, but it uses a different approval cutoff for each race. That's explicit disparate treatment, which ECOA doesn't allow, so a real lender couldn't use it. It also approves only 76-78% of applicants, because I had it optimize balanced accuracy. Optimizing plain accuracy just approves almost everyone.
- **The metrics disagree with each other.** ThresholdOpt (demographic parity) has the best demographic parity, but its equal opportunity gap (0.055) is worse than reweighing's (0.025). ExpGrad (equalized odds) nearly closes the equal opportunity gap (0.008) but has a bigger demographic parity gap than ThresholdOpt. You can't make all of them zero at once when the groups' base rates differ, so you have to decide which kind of fairness matters for the situation.

## Limitations

- **No credit scores.** HMDA doesn't include credit scores, credit history, assets, or employment, which are some of the most important parts of real underwriting. Some of the gap that looks unexplained here could be explained by those, and some of it might not. This data can't tell.
- **The labels are the lenders' own decisions.** The model learns to copy what lenders did, so "accuracy" means agreeing with them, and if their decisions were biased, the model learns that bias. Metrics like false negative rate also use those decisions as the ground truth.
- **This is an audit of my own model, not of any real lender.** It doesn't show that any lender in Maryland discriminated. It shows that a model trained on their decisions ends up treating groups differently.
- **Fairness metrics conflict.** As the table shows, improving one can make another worse, and which one matters is a value judgment, not a technical one.
- **Different approval rates.** The fairlearn methods ended up approving fewer applicants than the baselines, so accuracy comparisons between them aren't fully apples to apples. That's why I focused on balanced accuracy and listed approval rates in the table.
- **Small groups.** Groups with fewer than 300 test applicants were left out of the gap metrics, so this says little about Native American, Pacific Islander, or multi-race applicants. About 16% of applications have race "not available" and aren't part of the comparisons either.
- **One state, one year, home purchases only.** Results could look different for refinances, other states, or other years.
- **Race only for mitigation.** I only mitigated by race. Fixing one attribute doesn't guarantee anything for the others.

---

This project was built with help from AI (Claude).
