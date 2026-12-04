# Location features: cross-validation comparison plan (written before running)

Baseline: commit `bb76268` (tag `baseline-v2`). This comparison uses **training participants
only** (168 participants, 1,345 examples) and the **existing 5 participant-grouped CV folds**
from `outputs/split_INS-W_2.json`. The 43 held-out Year 2 test participants are **not used**.
The code asserts that no test-partition row is loaded.

## Location feature timing (checked before choosing features)

| Location feature group | Decision | Evidence |
|---|---|---|
| Barnett (`hometime`, `siglocsvisited`, `siglocentropy`, `maxhomedist`, flights, ...) | **Excluded** | [Documented, RAPIDS 1.6] significant locations come from "k-means clustering over pauses found in the whole monitoring period" (future data). The imputation method is not documented. |
| Doryab place/home features (`timeathome`, `homelabel`, `numberofsignificantplaces`, `timeattop*location`, `*lengthstayatclusters`, `locationentropy`, `numberlocationtransitions`, `outlierstimepercent`) | **Excluded** | [Documented] clusters/home can be computed on "the entire participant's dataset". GLOBEM's RAPIDS settings are [Unknown], so we cannot rule it out. |
| Doryab `radiusgyration` | **Excluded** | Whether it depends on clusters is not settled by the docs. |
| `locmap` place labels (home/study/greens/...) | **Excluded** | Source not documented [Unknown]. |
| `_norm` / `_dis` versions | **Excluded** | [Inferred] `totaldistance_norm` matches whole-period per-participant scaling (0.987) vs past-only (0.017). |
| Doryab `totaldistance`, `loglocationvariance`, `movingtostaticratio` (daily `allday` values) | **Used** | Cluster-independent per the RAPIDS feature descriptions. [Documented] resampling only carries the last fix forward (max 12 h), never from the future. [Inferred] `totaldistance` 14dhist = exact sum of daily values over [t-13, t] (match 1.000); allday = sum of the four day parts (1.000). Daily missingness 22%; exact zeros <= 0.2%. |
| Doryab `avgspeed`, `varspeed` | Not used | Kept small; speed is noisy and partly redundant with distance. |

### New location inputs (computed from daily `allday` values over [survey-14, survey-1])
| Input | Definition |
|---|---|
| `loc_distance_km_daily_mean` | mean daily distance travelled (km) |
| `loc_logvariance_daily_mean` | mean daily log location variance |
| `loc_static_ratio_daily_mean` | mean daily moving-to-static ratio (RAPIDS definition) |
| `coverage_location` | fraction of the 14 days with location data |

These are added as new columns. The existing feature columns and the set of 1,688 examples
must stay identical; the code checks this against the baseline examples. The coverage rule
is unchanged (it still requires phone screen data), so all variants use the same examples.

## Variants (the complete list; nothing else will be tried)

| Variant | Features | Purpose |
|---|---|---|
| `A_sleep_activity` | sleep + steps features and their coverage (15) | **primary comparison**: base |
| `B_sleep_activity_location` | A + 4 location inputs (19) | **primary comparison**: + location |
| `C_v2_primary` | the baseline `v2_primary` set: sleep + steps + daily screen (21) | secondary: location on top of screen |
| `D_v2_primary_location` | C + 4 location inputs (25) | secondary |

Models and grids are unchanged: logistic regression (C in {0.01, 0.1, 1, 10} x class_weight
in {None, balanced}) and random forest (300 trees; max_depth in {5, 10, None} x
min_samples_leaf in {2, 5, 10} x class_weight in {None, balanced}). Each grid is tuned by
GridSearchCV refit on balanced accuracy, with all preprocessing inside the pipeline.

## Reported metrics
For the best configuration of each (variant, model): CV mean +- SD over the 5 folds of
balanced accuracy, average precision, precision and recall (threshold 0.5). The positive
class is the depression sub-scale (main label) only. We also report per-fold paired
differences B - A and D - C, since the folds are identical.

## Decision rules (fixed now)
1. **Does location help?** Judged by B vs A (and D vs C) for each model family: the mean
   paired fold difference in balanced accuracy and in average precision, plus how many of
   the 5 folds improved. With 5 folds this is descriptive; no significance test is claimed.
2. **Pipeline to freeze:** the (variant, model) with the highest mean CV balanced accuracy.
   If another combination is within 0.01 of it, prefer the one with fewer features, then
   logistic regression over random forest (simpler, more stable).
3. Choosing the best of 8 combinations makes the winner's CV score optimistic. It will be
   reported as such, and the frozen pipeline is then judged only on a later year (see
   `docs/cross_year_protocol.md`, written after selection and before any other year is loaded).
