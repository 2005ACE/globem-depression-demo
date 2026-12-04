# Feature definitions

Window: the 14 calendar days ending the day *before* the survey date ([survey-14, survey-1]). Raw values only; GLOBEM `_norm`/`_dis` versions are not used because they are computed from each participant's whole study period.

Units: durations in minutes, steps in steps, efficiency is Fitbit's score.

| Model input | Source | Definition | Feature sets |
|---|---|---|---|
| `sleep_asleep_min_per_night` | `f_slp:fitbit_sleep_summary_rapids_avgdurationasleepmain:14dhist` (provided, at cutoff date) | Mean minutes asleep per main sleep episode | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sleep_inbed_min_per_night` | `f_slp:fitbit_sleep_summary_rapids_avgdurationinbedmain:14dhist` (provided, at cutoff date) | Mean minutes in bed per main sleep episode | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sleep_efficiency` | `f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:14dhist` (provided, at cutoff date) | Mean Fitbit sleep efficiency score of main sleeps | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sleep_latency_min` | `f_slp:fitbit_sleep_summary_rapids_avgdurationtofallasleepmain:14dhist` (provided, at cutoff date) | Mean minutes to fall asleep per main sleep | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sleep_awake_min_per_night` | `f_slp:fitbit_sleep_summary_rapids_avgdurationawakemain:14dhist` (provided, at cutoff date) | Mean minutes awake during main sleep | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `steps_daily_mean` | `f_steps:fitbit_steps_summary_rapids_avgsumsteps:14dhist` (provided, at cutoff date) | Mean daily step count over observed days | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `steps_daily_std` | `f_steps:fitbit_steps_summary_rapids_stdsumsteps:14dhist` (provided, at cutoff date) | Std. dev. of daily step count (day-to-day variability) | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sedentary_bout_mean_min` | `f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:14dhist` (provided, at cutoff date) | Mean length (min) of sedentary bouts | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sedentary_bout_max_min` | `f_steps:fitbit_steps_intraday_rapids_maxdurationsedentarybout:14dhist` (provided, at cutoff date) | Longest sedentary bout (min) | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `active_bout_mean_min` | `f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:14dhist` (provided, at cutoff date) | Mean length (min) of active bouts | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `unlock_session_mean_min` | `f_screen:phone_screen_rapids_avgdurationunlock:14dhist` (provided, at cutoff date) | Mean length (min) of a phone-unlock session | v1_all_features (screen timing unverified) |
| `unlock_session_std_min` | `f_screen:phone_screen_rapids_stddurationunlock:14dhist` (provided, at cutoff date) | Std. dev. of unlock-session length (min) | v1_all_features (screen timing unverified) |
| `sleep_asleep_min_daily_std` | daily allday/night values (computed here) | Std. dev. of nightly minutes asleep (>=4 observed days) | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `sleep_asleep_min_trend` | daily allday/night values (computed here) | OLS slope of nightly minutes asleep per day (>=4 observed days) | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `steps_trend` | daily allday/night values (computed here) | OLS slope of daily steps per day (>=4 observed days) | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `screen_min_daily_mean` | daily allday/night values (computed here) | Mean daily minutes of unlocked screen time | v1_all_features, v2_primary, C_v2_primary, D_v2_primary_location |
| `screen_min_daily_std` | daily allday/night values (computed here) | Std. dev. of daily screen minutes (>=4 observed days) | v1_all_features, v2_primary, C_v2_primary, D_v2_primary_location |
| `screen_min_trend` | daily allday/night values (computed here) | OLS slope of daily screen minutes per day (>=4 observed days) | v1_all_features, v2_primary, C_v2_primary, D_v2_primary_location |
| `unlocks_daily_mean` | daily allday/night values (computed here) | Mean number of unlock episodes per day | v1_all_features, v2_primary, C_v2_primary, D_v2_primary_location |
| `screen_night_min_daily_mean` | daily allday/night values (computed here) | Mean daily screen minutes between 12am and 6am | v1_all_features, v2_primary, C_v2_primary, D_v2_primary_location |
| `coverage_sleep` | daily allday/night values (computed here) | Fraction of the 14 days with a main-sleep record | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `coverage_steps` | daily allday/night values (computed here) | Fraction of the 14 days with a daily step count | v1_all_features, v2_primary, A_sleep_activity, B_sleep_activity_location, C_v2_primary, D_v2_primary_location |
| `coverage_screen` | daily allday/night values (computed here) | Fraction of the 14 days with screen data | v1_all_features, v2_primary, C_v2_primary, D_v2_primary_location |
| `loc_distance_km_daily_mean` | daily allday/night values (computed here) | Mean daily distance travelled (km), Doryab totaldistance | B_sleep_activity_location, D_v2_primary_location |
| `loc_logvariance_daily_mean` | daily allday/night values (computed here) | Mean daily log location variance (Doryab) | B_sleep_activity_location, D_v2_primary_location |
| `loc_static_ratio_daily_mean` | daily allday/night values (computed here) | Mean daily moving-to-static ratio (Doryab, RAPIDS definition) | B_sleep_activity_location, D_v2_primary_location |
| `coverage_location` | daily allday/night values (computed here) | Fraction of the 14 days with location data | B_sleep_activity_location, D_v2_primary_location |

Missing-data fraction = 1 - coverage, so it is not added separately (it would be perfectly redundant). Missing sensor values are never filled with zero; they are imputed inside each training fold (median) with missingness indicators.

Feature-set sizes: `v1_all_features` 23, `v2_primary` 21, `A_sleep_activity` 15, `B_sleep_activity_location` 19, `C_v2_primary` 21, `D_v2_primary_location` 25. v2 and later sets keep all daily screen features and exclude only the two screen 14dhist session-length summaries, because their window-edge timing cannot be verified (docs/methods.md). Location inputs and their timing checks: docs/location_cv_plan.md.
