# cwta

Python package for **Chauhan Weighted Trajectory Analysis (CWTA)**.

Diseases aren't binary: a patient's condition gets worse and better over the course of a
trial. Kaplan-Meier analysis, the standard way to compare trial arms, only looks at the time
to one event, such as progression or death. CWTA compares two trial arms on the whole course
of a graded outcome, such as CTCAE toxicity grade or RECIST 1.1 tumour response. You get one
plot that shows each arm's trajectory and one p-value that says whether the arms differ.

CWTA is developed by [CW Trial Analytics](https://www.linkedin.com/company/cw-trial-analytics),
which also runs a web version at [CWTrialAnalytics.com](https://cwtrialanalytics.com).

**Contents**

- [Background: Kaplan-Meier analysis](#background-kaplan-meier-analysis)
- [CWTA, step by step](#cwta-step-by-step): a worked example from raw data to p-value
- [Install](#install)
- [Analyze a trial](#analyze-a-trial)
- [Combine efficacy and toxicity](#combine-efficacy-and-toxicity)
- [Details](#details)
- [Citing CWTA](#citing-cwta)
- [Publications](#publications)

## Background: Kaplan-Meier analysis

Most clinical trials compare a **control arm** (for example, the standard treatment) with an
**experimental arm** (the new treatment). A common way to compare them is the
**Kaplan-Meier curve**. You pick one event, such as death or disease progression, and for each
arm the curve plots the **survival probability**: the estimated probability that a patient has
not yet had the event by each time. It starts at 1 (100%) at time zero and drops over time as
patients experience the event.

Not every patient is followed to the end. Some move away, withdraw, or are still doing well
when the trial stops. Kaplan-Meier handles this with **censoring**: a patient counts while
they are followed and is then removed without being counted as an event. A **log-rank test**
then gives a p-value for whether the two curves differ by more than chance.

### Where Kaplan-Meier falls short

Kaplan-Meier analysis was designed for terminal events such as death, which happen once and
can't be undone. Because it is so elegant and convenient, it has been adapted to outcomes
where patients follow far more complex courses: side effects that come and go, tumours that
shrink and then grow again. That adaptation is its key flaw. The original CWTA paper names the
three conditions that limit Kaplan-Meier analysis in these cases:

1. **Binary.** An event either happened or it didn't. A graded outcome has to be cut at an
   arbitrary point. Oral mucositis (mouth sores), for example, is graded from none to mild,
   moderate, severe, life-threatening and death. To use Kaplan-Meier, you have to pick a
   cut-off such as "moderate or worse", and every difference within those groups is lost.
2. **Descent.** The curve can only go down. A patient who gets worse and then recovers can't
   be shown, and many side effects and tumour responses do improve.
3. **Finality.** A patient leaves the analysis at their first event, so nothing that happens to
   them afterwards counts.

CWTA is truer to the complex diseases that trials actually study. It keeps what makes
Kaplan-Meier useful (a summary plot, censoring and a significance test) and overcomes these
three conditions: a patient's grade can rise and fall, every change counts in proportion to
its size, and patients stay in the analysis until they are no longer followed.

## CWTA, step by step

This section follows one small, made-up trial from raw data to p-value. It is far too small
for a real conclusion, but small enough to check every number by hand.

**The trial.** Eight patients receive either the standard treatment (S1 to S4) or a new drug
(N1 to N4). Each month, a doctor grades each patient's side effects (toxicity) on the CTCAE
scale, from grade 1 (mild or none) to grade 5 (death). CWTA needs a scale whose best value is
0, so, as in the original paper, the grades are shifted down by one to give health states 0
to 4:

| CWTA state | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| CTCAE grade | 1 | 2 | 3 | 4 | 5 |
| Meaning | Mild or none | Moderate | Severe | Life-threatening | Death |

### Step 1: Record each patient's health state over time

In CWTA, each patient is in a **health state** at each time: a whole number from 0 (best) to
a worst state, called `max_stage` in this package (here 4, death). Any ordinal scale works:
one whose levels are in order from best to worst. If your scale has higher numbers for better
health, reverse it.

An established grading system can also be turned into an ordinal scale for CWTA. For tumour
response in advanced cancer, for example, the CWTA authors map RECIST 1.1 categories, plus
death, onto states 0 to 4:

| CWTA state | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Meaning | Complete response | Partial response | Stable disease | Progressive disease | Death |

This mapping is a modelling choice, not part of RECIST itself: it is one example of building a
CWTA scale from the categories a trial already records.

These are the example trial's assessments, as (month, state). Each patient's last entry is the
last time they were seen.

| Patient | Arm | Assessments (month, state) |
|---|---|---|
| S1 | Standard | (0, 0) (1, 1) (2, 2) (3, 3) (4, 4) |
| S2 | Standard | (0, 0) (1, 2) (3, 3) (5, 2) (8, 2) |
| S3 | Standard | (0, 0) (2, 1) (4, 2) (6, 2) |
| S4 | Standard | (0, 0) (3, 1) (6, 2) (8, 2) |
| N1 | New drug | (0, 0) (1, 1) (3, 0) (8, 0) |
| N2 | New drug | (0, 0) (2, 2) (4, 1) (6, 0) (8, 0) |
| N3 | New drug | (0, 0) (3, 1) (5, 1) |
| N4 | New drug | (0, 0) (8, 0) |

A state holds until the next assessment that changes it. S2, for example, is in state 3 from
month 3 until month 5.

![Eight small step plots, one per patient, of toxicity state against month](https://raw.githubusercontent.com/CW-Trial-Analytics/cwta-python/main/docs/images/patients.png)

*Each patient's state over time, with worse states lower down. A red square marks a death
(S1, at month 4). A red cross marks the last time a patient was seen alive. S3 and N3 left the
trial early, at months 6 and 5.*

In CWTA, an **event** is any change in state, worse or better, by one step or several. S2 has
three events: worse by 2 at month 1, worse by 1 at month 3 and better by 1 at month 5. S2's
assessment at month 8 isn't an event: it only records that S2 was still followed then.

### Step 2: What Kaplan-Meier would see

To use Kaplan-Meier on this trial, you'd choose an event such as "first severe
toxicity" (state 2 or worse):

![Kaplan-Meier curves: the standard arm falls to 0 by month 6, the new drug arm stays at 0.75](https://raw.githubusercontent.com/CW-Trial-Analytics/cwta-python/main/docs/images/kaplan_meier.png)

*Time to first severe toxicity (state 2 or worse). Crosses mark censored patients.*

The curves differ, but look at what is lost:

- **N2** reached state 2 at month 2 and then **recovered completely** by month 6. Kaplan-Meier
  counts N2 exactly like **S1**, who reached state 2 at month 2 and then **died**.
- **S2**'s worsening to state 3, and **S1**'s death, change nothing on the curve: both had
  already had their event.
- **N1** and **N3**'s moderate toxicity (state 1) doesn't count at all, because it is below the
  cut-off.

### Step 3: Build the CWTA curve

CWTA draws one step curve per arm, called the **weighted health status**. It is 1 when every
patient in the arm is in state 0 and 0 when every patient is in the worst state, so **a higher
curve means a healthier arm**.

Each arm has a **weight**: the number of patients it started with times `max_stage`. Here,
that is 4 patients × 4 = 16, the most states the arm could possibly worsen by in total. Each
month:

1. Add up every patient's change in state since the previous month (worsening is positive,
   recovery negative).
2. Divide that total by the weight.
3. Subtract the result from the curve.

So a one-state worsening lowers the curve by 1/16 = 0.0625, and a one-state recovery raises it
by the same amount. A patient who leaves the trial stays at their last state, as in the
original paper, so the curve keeps dividing by the starting weight of 16.

| Month | Standard: total change | Standard: curve | New drug: total change | New drug: curve |
|---|---|---|---|---|
| 0 |  | 1 |  | 1 |
| 1 | +3 | 0.812 | +1 | 0.938 |
| 2 | +2 | 0.688 | +2 | 0.812 |
| 3 | +3 | 0.5 | 0 | 0.812 |
| 4 | +2 | 0.375 | -1 | 0.875 |
| 5 | -1 | 0.438 | 0 | 0.875 |
| 6 | +1 | 0.375 | -1 | 0.938 |
| 7 | 0 | 0.375 | 0 | 0.938 |
| 8 | 0 | 0.375 | 0 | 0.938 |

For example, at month 1 in the standard arm, S1 worsens by 1 and S2 by 2, a total of +3. The
curve drops from 1 to 1 − 3/16 = 0.8125. At month 5, S2 improves from state 3 to 2, a total of
−1, so the curve rises by 1/16 to 0.4375.

If patients start the trial already affected, the curve starts below 1. If every patient in
this example had started in state 2, both curves would start at 1 − (4 × 2)/16 = 0.5.

### Step 4: Read the CWTA plot

This is the plot the package makes for the example trial:

![CWTA plot: the new drug's curve stays near 0.9 while the standard arm falls to about 0.4; p = 0.045](https://raw.githubusercontent.com/CW-Trial-Analytics/cwta-python/main/docs/images/cwta.png)

How to read it:

- **Height** is the arm's overall health, from 1 (every patient in state 0) to 0 (every
  patient dead). The new drug's curve dips and then **rises again** as N1 and N2 recover,
  something a Kaplan-Meier curve can't do.
- **The gap** between the curves shows how much healthier one arm is, and when.
- **Crosses** mark censored patients: those last seen alive. S1's death isn't marked, because
  a death is an event (a drop to the worst state), not censoring.
- **The numbers under the plot** are how many patients each arm still follows at each time. As
  with Kaplan-Meier, once few patients are left, the end of the curve says less.
- **The p-value** in the corner comes from the test in the next step.

### Step 5: Test whether the arms differ

CWTA's significance test is a **weighted log-rank test**. The ordinary log-rank test asks: if
the treatment made no difference, how many of the events at each time would we expect in each
arm, given how many patients each arm has at that time? CWTA asks the same question about the
**total change in state**, counting each change by its size: worsening by 2 counts twice as
much as worsening by 1, and recovery counts as negative.

For each step from one month to the next:

1. Count the patients assessed in each arm at the start of the step.
2. Add up the change in state over the step across **both** arms.
3. If the treatment made no difference, the standard arm's share of that change would match
   its share of the patients. That is the **expected** change.
4. Compare it with the change the standard arm actually had: the **observed** change.

| Months | Patients assessed (Standard + New drug) | Total change | Expected Standard change | Observed Standard change |
|---|---|---|---|---|
| 0 to 1 | 4 + 4 | +4 | +2.00 | +3 |
| 1 to 2 | 4 + 4 | +4 | +2.00 | +2 |
| 2 to 3 | 4 + 4 | +3 | +1.50 | +3 |
| 3 to 4 | 4 + 4 | +1 | +0.50 | +2 |
| 4 to 5 | 4 + 4 | -1 | -0.50 | -1 |
| 5 to 6 | 3 + 4 | 0 | 0.00 | +1 |
| 6 to 7 | 3 + 3 | 0 | 0.00 | 0 |
| 7 to 8 | 2 + 3 | 0 | 0.00 | 0 |
| **Sum** | | | **+5.50** | **+10** |

The standard arm worsened by 10 states in total, against 5.5 expected if both arms were the
same. To decide whether a difference of 4.5 is more than chance, the test divides it by how
much it would vary by chance. That variance uses the same reasoning as the log-rank test,
extended to changes of different sizes:

$$
\chi^2 = \frac{\left(\sum_t O_t - \sum_t E_t\right)^2}{\sum_t V_t}
$$

where, for each step $t$, $O_t$ is the observed change in the control arm, $E_t$ the expected
change and $V_t$ its variance. If the arms are the same, $\chi^2$ follows a chi-square
distribution whose degrees of freedom are the number of arms minus one: here, with two arms,
one degree of freedom. Here $\chi^2 = 4.02$, which gives **p = 0.045**.

Two notes from the original paper:

- Like the log-rank test, the result relies on an approximation that improves with more
  patients and more time points. With small trials or short follow-up, the p-value tends to be
  **conservative**: larger than it should be, so real differences are harder to detect.
- The paper also describes a slower, simulation-based way to get the p-value for a finished
  trial. This package computes the analytical test shown here.

### What CWTA adds in real trials

The original paper also applies CWTA to two real data sets:

- **Melanoma immunotherapy.** Combination immunotherapy caused more liver toxicity early on
  than single-drug therapy, and Kaplan-Meier analysis of "any toxicity" showed a clear
  difference. But most of these toxicities were reversible. CWTA showed the combination arm
  recovering until the two curves nearly met, and found no significant difference over the
  whole period.
- **ROSE/TRIO-012 (breast cancer).** The trial's primary endpoint, progression-free survival,
  wasn't significant, while tumour response rates were. CWTA combines tumour response and
  death into one scale and one test, instead of separate endpoints that can disagree.

See the [publications](#publications) for these analyses and for simulation studies of how
CWTA compares with Kaplan-Meier.

## Install

Python 3.12 or newer is required.

```bash
pip install cwta
```

Or, with uv:

```bash
uv add cwta
```

To install the latest code from GitHub instead:

```bash
pip install git+https://github.com/CW-Trial-Analytics/cwta-python
```

## Analyze a trial

`analyze` takes a table with one row per assessment: patient, arm, time and state. This
reproduces the walkthrough above:

```python
import pandas as pd
import cwta

# Each patient's (month, state) assessments, from Step 1.
visits = {
    ("S1", "Standard"): [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],
    ("S2", "Standard"): [(0, 0), (1, 2), (3, 3), (5, 2), (8, 2)],
    ("S3", "Standard"): [(0, 0), (2, 1), (4, 2), (6, 2)],
    ("S4", "Standard"): [(0, 0), (3, 1), (6, 2), (8, 2)],
    ("N1", "New drug"): [(0, 0), (1, 1), (3, 0), (8, 0)],
    ("N2", "New drug"): [(0, 0), (2, 2), (4, 1), (6, 0), (8, 0)],
    ("N3", "New drug"): [(0, 0), (3, 1), (5, 1)],
    ("N4", "New drug"): [(0, 0), (8, 0)],
}
df = pd.DataFrame(
    [
        (patient, arm, month, state)
        for (patient, arm), assessments in visits.items()
        for month, state in assessments
    ],
    columns=["Patient ID", "Arm", "Serial Time", "State"],
)

result = cwta.analyze(
    df, control="Standard", experimental="New drug", max_stage=4, max_absorbing=True
)
print(result.p_value)  # 0.045
result.plot(x_title="Month").show()
```

- `max_stage` is the worst state (4 here).
- `max_absorbing=True` says the worst state is final, like death: a patient who reaches it
  leaves the analysis. Use `False` for a worst state patients can recover from.

What each patient needs:

- a row at time 0;
- a row whenever their state changes (rows in between can be left out);
- a row at the last time they were seen, even if nothing changed, so CWTA knows how long they
  were followed.

Times are whole numbers counting measurement intervals (0, 1, 2, ... in days, weeks or months),
so convert dates first. If your columns have other names, pass `patient_col`, `arm_col`,
`time_col` and `state_col`.

### From an Excel template

The CWTA Excel templates (generic efficacy, CTCAE toxicity and RECIST 1.1 advanced cancer) hold
the data and the settings. Filled-in examples are in [`tests/`](https://github.com/CW-Trial-Analytics/cwta-python/tree/main/tests). Fill one in with your
trial and run:

```python
result = cwta.analyze_template("trial.xlsx")
```

The arms, `max_stage`, labels, colors and font come from the template's `Configs` sheet.

### What you get back

| | |
|---|---|
| `result.p_value`, `result.statistic` | The test from Step 5 |
| `result.plot()` | The CWTA plot from Step 4 |
| `result.control_curve`, `result.experimental_curve` | The curves from Step 3, by time |
| `result.at_risk()` | Patients still followed in each arm over time |
| `result.state_counts()`, `result.plot_state_counts()` | Total time spent in each state, by arm |
| `result.time_in_state()` | Average time per patient in each state, by arm |
| `result.states_over_time(arm)`, `result.plot_states_over_time(arm)` | How many patients are in each state over time; `arm` is `"control"` or `"experimental"` |
| `result.last_states()` | Each patient's last observed state, counted by arm |
| `result.curve_points()` | The curves as numbers, to plot with another tool |

### Save a figure

Every plot is a Plotly figure. Save it as an image, or as an interactive web page:

```python
fig = result.plot()
fig.write_image("cwta.png", scale=3)  # also .svg, .pdf, .jpeg
fig.write_html("cwta.html")
```

`write_image` needs the `export` extra: install `cwta[export]` instead of `cwta` (for example
`pip install "cwta[export]"`). It also needs Google Chrome or Chromium. If you don't have
either, run `plotly_get_chrome` once to download a copy for Plotly to use.

## Combine efficacy and toxicity

A treatment's benefit and its harm are usually reported separately: tumour response for
efficacy, tables of adverse events for toxicity. Because CWTA works on any ordinal scale, the
CWTA risk-benefit paper combines the two into one scale, so that one curve and one p-value
reflect both.

The scale is defined by a **matrix**. Each row is a level of toxicity, each column a level of
efficacy, and each cell gives the CWTA state of a patient with that combination. Death, from
either the disease or the treatment, gets the single worst state.

The paper's simplest case has three levels of each:

| | Healthy | Sick | Dead from disease |
|---|---|---|---|
| **No toxicity** | 0 | 1 | 3 |
| **Some toxicity** | 1 | 2 | 3 |
| **Fatal toxicity** | 3 | 3 | 3 |

A healthy patient with no toxicity is in state 0. Being sick and having toxicity each add 1,
so a sick patient with toxicity is in state 2. Death from either cause is state 3, the worst.

For advanced cancer, the paper crosses RECIST 1.1 tumour response (columns) with CTCAE toxicity
grade (rows, from 0 for none to 5 for fatal), giving a 6 × 5 matrix:

| Toxicity grade | Complete response | Partial response | Stable disease | Progressive disease | Death |
|---|---|---|---|---|---|
| **0** | 0 | 2 | 4 | 6 | 11 |
| **1** | 1 | 3 | 5 | 7 | 11 |
| **2** | 2 | 4 | 6 | 8 | 11 |
| **3** | 3 | 5 | 7 | 9 | 11 |
| **4** | 4 | 6 | 8 | 10 | 11 |
| **5 (fatal)** | 11 | 11 | 11 | 11 | 11 |

It is built in three steps:

1. Give each response category a score 2 apart: complete response 0, partial response 2,
   stable disease 4, progressive disease 6.
2. Add the toxicity grade. A patient with stable disease and grade 3 toxicity is in state
   4 + 3 = 7.
3. Give any death, from cancer or from toxicity, the worst state: 11, one above the worst
   combination of living states (progressive disease with grade 4 toxicity, 10).

The spacing is a choice: here, one step in tumour response counts as much as two grades of
toxicity.

Once every assessment has been scored with the matrix, CWTA proceeds as normal. The scores
are the states you give `analyze`, with `max_stage` set to the death score (11 above) and
`max_absorbing=True`.

> **Use with caution.** Combining scores this way is less rigorous than directly mapping an
> established ordinal system, such as CTCAE toxicity grade on its own. The numbers in the
> matrix are choices: they decide, for example, how much a change in tumour response is worth
> against a change in toxicity, and different choices can change the result. If you use a
> matrix, fix it before analyzing the trial, and report it with the results.

## Details

- **Death.** With `max_absorbing=True`, a patient leaves the analysis when they first reach the
  worst state and is not marked as censored. Any rows after that are ignored with a warning,
  and a better state after it is an error.
- **Patients who have left.** The curve keeps dividing by the number of patients the arm
  started with, so a patient who has left holds the curve at their last state (Step 3). The
  test only counts patients still followed (Step 5).
- **Time in state.** `state_counts()` and `time_in_state()` count a state from the time it is
  recorded until the next time. The last assessment adds no time, so a patient followed from 0
  to 6 has 6 units in total.
- **Wide tables.** `analyze` also accepts one row per patient, with columns named 0, 1, 2 and so
  on for each time.
- **Arrays.** If you already have patient × time arrays of states (NaN after a patient leaves),
  `cwta.weighted_logrank_test(control, experimental)` runs the test alone.
- **Template settings that aren't used.** Figures are Plotly objects that you save yourself, so
  `figure_format` and `figure_dpi` are ignored, as is `time_interval` (the x-axis counts
  intervals). `time_unit` only names the x-axis when `x_axis_title` is blank. Setting a
  censoring symbol of "None" gives the default marker, because Excel reads it as blank.

## Citing CWTA

If you use CWTA in published work, please cite the first paper about CWTA:

> Chauhan U, Zhao K, Walker J, Mackey JR. Weighted trajectory analysis and application to
> clinical outcome assessment. *BioMedInformatics* 2023;3(4):829-852.
> [doi:10.3390/biomedinformatics3040052](https://doi.org/10.3390/biomedinformatics3040052)

```bibtex
@article{chauhan2023cwta,
  author  = {Chauhan, Utkarsh and Zhao, Kaiqiong and Walker, John and Mackey, John R.},
  title   = {Weighted Trajectory Analysis and Application to Clinical Outcome Assessment},
  journal = {BioMedInformatics},
  year    = {2023},
  volume  = {3},
  number  = {4},
  pages   = {829--852},
  doi     = {10.3390/biomedinformatics3040052}
}
```

## Publications

- Chauhan U, Zhao K, Walker J, Mackey JR. Weighted trajectory analysis and application to
  clinical outcome assessment. *BioMedInformatics* 2023;3(4):829-852.
  [doi:10.3390/biomedinformatics3040052](https://doi.org/10.3390/biomedinformatics3040052)
- Chauhan U, Mackey D, Mackey JR. Chauhan Weighted Trajectory Analysis reduces sample size
  requirements and expedites time-to-efficacy signals in advanced cancer clinical trials.
  *BioMedInformatics* 2024;4(3):1703-1712.
  [doi:10.3390/biomedinformatics4030092](https://doi.org/10.3390/biomedinformatics4030092)
- Chauhan U, Mackey D, Mackey JR. Chauhan Weighted Trajectory Analysis of combined efficacy
  and safety outcomes for risk-benefit analysis. *Pharmaceutical Statistics*
  2025;24(3):e70014. [doi:10.1002/pst.70014](https://doi.org/10.1002/pst.70014)

## Development

```bash
uv run pytest
uv run ruff check
```

## License

MIT. See [LICENSE](https://github.com/CW-Trial-Analytics/cwta-python/blob/main/LICENSE).
