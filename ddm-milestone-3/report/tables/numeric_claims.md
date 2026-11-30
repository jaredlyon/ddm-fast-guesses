| claim | rendered | value | source_file | column_or_definition | row_or_operation |
| --- | --- | --- | --- | --- | --- |
| N001 | 1 | 1 | benchmark_initial/benchmark.sqlite3 | datasets.json.solver_settings.dt * milliseconds | constant across datasets |
| N002 | 16 | 16 | benchmark_initial/benchmark.sqlite3 | datasets.json.solver_settings.horizon | constant across datasets |
| N003 | 200 | 200 | ddm_project/benchmark.py | prepare/split_method: trim cutoff | method definition |
| N004 | 250 | 250 | ddm_project/benchmark.py | prepare/split_method: trim cutoff | method definition |
| N005 | 100 | 100 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.trial_counts[0] |  |
| N006 | 400 | 400 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.trial_counts[1] |  |
| N007 | 0 | 0 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.speed_rates[0] |  |
| N008 | 5 | 5 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.speed_rates[1] |  |
| N009 | 0 | 0 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.delta_t0_ms[0] |  |
| N010 | 40 | 40 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.delta_t0_ms[1] |  |
| N011 | 1.5 | 1.5 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.parameters.drift |  |
| N012 | 1 | 1 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.parameters.a_speed |  |
| N013 | 1.45 | 1.45 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.parameters.a_accuracy |  |
| N014 | 0.45 | 0.45 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.parameters.a_accuracy - a_speed |  |
| N015 | 300 | 300 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.parameters.t0_speed |  |
| N016 | 100 | 100 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.main_repetitions |  |
| N017 | 150 | 150 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.fast_window[0] |  |
| N018 | 250 | 250 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.fast_window[1] |  |
| N019 | 100 | 100 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.straddle_repetitions |  |
| N020 | 150 | 150 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.straddle_window[0] |  |
| N021 | 350 | 350 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.straddle_window[1] |  |
| N022 | 100 | 100 | benchmark_initial/benchmark.sqlite3 | manifest.json.config.calibration_repetitions |  |
| N023 | 95 | 95 | ddm_project/benchmark_report.py | calibration_threshold: quantile probability |  |
| N024 | 95 | 95 | ddm_project/benchmark_report.py | proportion: Wilson confidence level |  |
| N025 | 15,572 | 1.557e+04 | dutilh_results/participants.csv | sum(n_speed + n_accuracy) |  |
| N026 | 20 | 20 | dutilh_results/participants.csv | participant: unique count |  |
| N027 | 150 | 150 | ddm_project/dutilh.py | SIM_WINDOW[0] * milliseconds | method definition |
| N028 | 150 | 150 | ddm_project/dutilh.py | SIM_WINDOW[0] * milliseconds | method definition |
| N029 | 250 | 250 | ddm_project/dutilh.py | SIM_WINDOW[1] * milliseconds | method definition |
| N030 | 1 | 1 | ddm_project/dutilh.py | WIDE_WINDOW[0] * milliseconds | method definition |
| N031 | 300 | 300 | ddm_project/dutilh.py | WIDE_WINDOW[1] * milliseconds | method definition |
| N032 | 95 | 95 | ddm_project/dutilh.py | report: Student t confidence level | method definition |
| N033 | 10 | 10 | ddm_project/dutilh.py | QUANTILES[0] * percent | method definition |
| N034 | 30 | 30 | ddm_project/dutilh.py | QUANTILES[1] * percent | method definition |
| N035 | 50 | 50 | ddm_project/dutilh.py | QUANTILES[2] * percent | method definition |
| N036 | 70 | 70 | ddm_project/dutilh.py | QUANTILES[3] * percent | method definition |
| N037 | 90 | 90 | ddm_project/dutilh.py | QUANTILES[4] * percent | method definition |
| N038 | 10 | 10 | ddm_project/dutilh.py | MIN_QUANTILE_TRIALS | method definition |
| N039 | 10 | 10 | dutilh_null/null_summary.csv | simulations / participants | method=ez |
| N040 | 172.3 | 172.3 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=100; method=mle; delta_ms=0; speed_rate=0.05 |
| N041 | 175.1 | 175.1 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=mle; delta_ms=0; speed_rate=0.05 |
| N042 | 100% | 1 | benchmark_initial/summary.csv | detection_rate | study=main; n=100; method=mle; delta_ms=0; speed_rate=0.05 |
| N043 | 100% | 1 | benchmark_initial/summary.csv | detection_rate | study=main; n=400; method=mle; delta_ms=0; speed_rate=0.05 |
| N044 | -0.448 | -0.4477 | benchmark_initial/summary.csv | bias_a | study=main; n=100; method=mle; delta_ms=0; speed_rate=0.05 |
| N045 | -0.447 | -0.447 | benchmark_initial/summary.csv | bias_a | study=main; n=400; method=mle; delta_ms=0; speed_rate=0.05 |
| N046 | 1.6 | 1.601 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=100; method=em; delta_ms=0; speed_rate=0.05 |
| N047 | -0.7 | -0.7313 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=em; delta_ms=0; speed_rate=0.05 |
| N048 | 10% | 0.1 | benchmark_initial/summary.csv | detection_rate | study=main; n=100; method=em; delta_ms=0; speed_rate=0.05 |
| N049 | 5% | 0.05 | benchmark_initial/summary.csv | detection_rate | study=main; n=400; method=em; delta_ms=0; speed_rate=0.05 |
| N050 | -0.005 | -0.005368 | benchmark_initial/summary.csv | bias_a | study=main; n=100; method=em; delta_ms=0; speed_rate=0.05 |
| N051 | 0.005 | 0.004929 | benchmark_initial/summary.csv | bias_a | study=main; n=400; method=em; delta_ms=0; speed_rate=0.05 |
| N052 | 81% | 0.81 | benchmark_initial/summary.csv | detection_rate | study=main; n=100; method=em; delta_ms=40; speed_rate=0.05 |
| N053 | 100% | 1 | benchmark_initial/summary.csv | detection_rate | study=main; n=400; method=em; delta_ms=40; speed_rate=0.05 |
| N054 | 13.7 | 13.71 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=100; method=ez; delta_ms=0; speed_rate=0.05 |
| N055 | 15.4 | 15.44 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=ez; delta_ms=0; speed_rate=0.05 |
| N056 | 0.025 | 0.02482 | benchmark_initial/summary.csv | max(abs(bias_t0_ms_em - bias_t0_ms_mle_trim250)) | all main cells joined by n, rates, true contrast |
| N057 | 93% | 0.93 | benchmark_initial/summary.csv | detection_rate | study=main; n=100; method=mle_trim200; delta_ms=0; speed_rate=0.05 |
| N058 | 100% | 1 | benchmark_initial/summary.csv | detection_rate | study=main; n=400; method=mle_trim200; delta_ms=0; speed_rate=0.05 |
| N059 | 43.7 | 43.74 | benchmark_initial/summary.csv | bias_t0_ms | study=straddle; n=100; method=mle_trim250; delta_ms=0; speed_rate=0.05 |
| N060 | 55.2 | 55.18 | benchmark_initial/summary.csv | bias_t0_ms | study=straddle; n=400; method=mle_trim250; delta_ms=0; speed_rate=0.05 |
| N061 | 69% | 0.69 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=100; method=mle_trim250; delta_ms=0; speed_rate=0.05 |
| N062 | 100% | 1 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=400; method=mle_trim250; delta_ms=0; speed_rate=0.05 |
| N063 | 3.2 | 3.221 | benchmark_initial/summary.csv | bias_t0_ms | study=straddle; n=100; method=em; delta_ms=0; speed_rate=0.05 |
| N064 | 1.0 | 0.975 | benchmark_initial/summary.csv | bias_t0_ms | study=straddle; n=400; method=em; delta_ms=0; speed_rate=0.05 |
| N065 | 6% | 0.06 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=100; method=em; delta_ms=0; speed_rate=0.05 |
| N066 | 4% | 0.04 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=400; method=em; delta_ms=0; speed_rate=0.05 |
| N067 | 82% | 0.82 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=100; method=em; delta_ms=40; speed_rate=0.05 |
| N068 | 100% | 1 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=400; method=em; delta_ms=40; speed_rate=0.05 |
| N069 | 11% | 0.11 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=100; method=ez_trim250; delta_ms=40; speed_rate=0.05 |
| N070 | 59% | 0.59 | benchmark_initial/summary.csv | detection_rate | study=straddle; n=400; method=ez_trim250; delta_ms=40; speed_rate=0.05 |
| N071 | 1 | 1 | benchmark_initial/summary.csv | sum(failed) | study=straddle; method=em |
| N072 | 400 | 400 | benchmark_initial/summary.csv | sum(attempted) | study=straddle; method=em |
| N073 | 175.1 | 175.1 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=mle; delta_ms=0; speed_rate=0.05 |
| N074 | 174.0 | 174 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=mle_freev; delta_ms=0; speed_rate=0.05 |
| N075 | -0.73 | -0.7313 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=em; delta_ms=0; speed_rate=0.05 |
| N076 | -0.71 | -0.7058 | benchmark_initial/summary.csv | bias_t0_ms | study=main; n=400; method=em_freev; delta_ms=0; speed_rate=0.05 |
| N077 | 1400 | 1400 | benchmark_initial/benchmark.sqlite3 | fits.json.success: sum | method=em_freev; studies calibration,main,straddle |
| N078 | 1400 | 1400 | benchmark_initial/benchmark.sqlite3 | fits: count | method=em_freev; studies calibration,main,straddle |
| N079 | 200 | 200 | dutilh_results/estimates.csv | row count | method in EMPIRICAL |
| N080 | 0 | 0 | dutilh_results/estimates.csv | sum(at_bound) | method in EMPIRICAL |
| N081 | 12 | 12 | dutilh_results/participants.csv | count(speed_lt250 > zero) |  |
| N082 | 27.2 | 27.21 | dutilh_results/summary.csv | delta_t0_mean_ms | method=ez |
| N083 | 126.2 | 126.2 | dutilh_results/summary.csv | delta_t0_mean_ms | method=mle |
| N084 | 83.4 | 83.36 | dutilh_results/summary.csv | delta_t0_mean_ms | method=mle_trim250 |
| N085 | 88.1 | 88.11 | dutilh_results/summary.csv | delta_t0_mean_ms | method=em |
| N086 | 73.7 | 73.72 | dutilh_results/summary.csv | delta_t0_mean_ms | method=em_wide |
| N087 | 125.1 | 125.1 | dutilh_results/summary.csv | delta_t0_mean_ms | method=mle_freev |
| N088 | 72.3 | 72.33 | dutilh_results/summary.csv | delta_t0_mean_ms | method=em_wide_freev |
| N089 | 46.8 | 46.79 | dutilh_results/summary.csv | delta_t0_ci_lower_ms | method=em_wide |
| N090 | 100.7 | 100.7 | dutilh_results/summary.csv | delta_t0_ci_upper_ms | method=em_wide |
| N091 | -8.1 | -8.067 | dutilh_results/summary.csv | delta_t0_ci_lower_ms | method=ez |
| N092 | 62.5 | 62.49 | dutilh_results/summary.csv | delta_t0_ci_upper_ms | method=ez |
| N093 | 0.70 | 0.7008 | dutilh_results/participants.csv | Spearman(speed_lt250, mle_minus_em_wide_ms) |  |
| N094 | 0.0006 | 0.0005777 | dutilh_results/participants.csv | Spearman two-sided p-value |  |
| N095 | 3 | 3 | dutilh_results/participants.csv | participant | participant=3 |
| N096 | 69 | 69 | dutilh_results/participants.csv | speed_lt250 | participant=3 |
| N097 | 186.1 | 186.1 | dutilh_results/participants.csv | delta_t0_ms_mle | participant=3 |
| N098 | 23.8 | 23.78 | dutilh_results/participants.csv | delta_t0_ms_em_wide | participant=3 |
| N099 | -4.5 | -4.544 | dutilh_results/participants.csv | delta_t0_ms_mle_trim250 | participant=3 |
| N100 | 27.7 | 27.68 | dutilh_results/summary.csv | correct_quantile_mae_ms | method=ez |
| N101 | 72.4 | 72.42 | dutilh_results/summary.csv | correct_quantile_mae_ms | method=mle |
| N102 | 56.1 | 56.14 | dutilh_results/summary.csv | correct_quantile_mae_ms | method=em_wide |
| N103 | 53.7 | 53.71 | dutilh_results/summary.csv | correct_quantile_mae_ms | method=em_wide_freev |
| N104 | 79.5 | 79.52 | dutilh_results/summary.csv | error_quantile_mae_ms | method=ez |
| N105 | 72.5 | 72.47 | dutilh_results/summary.csv | error_quantile_mae_ms | method=em_wide |
| N106 | 176.9 | 176.9 | dutilh_null/null_summary.csv | null_delta_t0_mean_ms | method=mle |
| N107 | 24.0 | 24.04 | dutilh_null/null_summary.csv | null_delta_t0_mean_ms | method=mle_trim250 |
| N108 | 4.3 | 4.313 | dutilh_null/null_summary.csv | null_delta_t0_mean_ms | method=em_wide |
| N109 | 3.1 | 3.052 | dutilh_null/null_summary.csv | null_delta_t0_mean_ms | method=em_wide_freev |
| N110 | 73.7 | 73.72 | dutilh_null/null_summary.csv | real_delta_t0_mean_ms | method=em_wide |
| N111 | 72.3 | 72.33 | dutilh_null/null_summary.csv | real_delta_t0_mean_ms | method=em_wide_freev |
| N112 | 69.4 | 69.41 | dutilh_null/null_summary.csv | real_minus_null_ms | method=em_wide |
| N113 | 69.3 | 69.28 | dutilh_null/null_summary.csv | real_minus_null_ms | method=em_wide_freev |
| N114 | 3 | 3 | dutilh_null/null_summary.csv | sum(failed) |  |
| N115 | 2,000 | 2000 | dutilh_null/null_summary.csv | sum(simulations) |  |
