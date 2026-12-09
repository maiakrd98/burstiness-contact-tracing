test -e ssshtest || wget -q https://raw.githubusercontent.com/ryanlayer/ssshtest/master/ssshtest
. ssshtest


run test_plots_created python src/run_simulation.py \
    --N 20 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 1.5 \
    --psi_list 0.2 0.8 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 0
assert_equal figures/contact_network.gif $( ls figures/contact_network.gif )
assert_equal figures/infection_network_psi=0.2.gif $( ls figures/infection_network_psi=0.2.gif )
assert_equal figures/infection_network_psi=0.8.gif $( ls figures/infection_network_psi=0.8.gif )
assert_equal figures/b_vs_R_psi=0.2.png $( ls figures/b_vs_R_psi=0.2.png )
assert_equal figures/b_vs_R_psi=0.8.png $( ls figures/b_vs_R_psi=0.8.png )
assert_equal figures/infection_time_histogram_psi=0.2.png $( ls figures/infection_time_histogram_psi=0.2.png )
assert_equal figures/infection_time_histogram_psi=0.8.png $( ls figures/infection_time_histogram_psi=0.8.png )
assert_equal figures/inf_time_by_case_psi=0.2.png $( ls figures/inf_time_by_case_psi=0.2.png )
assert_equal figures/inf_time_by_case_psi=0.8.png $( ls figures/inf_time_by_case_psi=0.8.png )
assert_equal figures/pos_contacts_psi_posterior_dist_psi=0.2.png $( ls figures/pos_contacts_psi_posterior_dist_psi=0.2.png )
assert_equal figures/pos_contacts_psi_posterior_dist_psi=0.8.png $( ls figures/pos_contacts_psi_posterior_dist_psi=0.8.png )
assert_equal figures/all_contacts_psi_posterior_dist_psi=0.2.png $( ls figures/all_contacts_psi_posterior_dist_psi=0.2.png )
assert_equal figures/all_contacts_psi_posterior_dist_psi=0.8.png $( ls figures/all_contacts_psi_posterior_dist_psi=0.8.png )

run test_print_psi_estimate python src/run_simulation.py \
    --N 50 \
    --d 4 \
    --lam 2 \
    --t_max 10 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 0
assert_in_stdout "Psi estimate with positive contacts (for true psi = 0.2):"
assert_in_stdout "Psi estimate with all contacts (for true psi = 0.2):"

run test_prints_updates_if_print_prog_true python src/run_simulation.py \
    --N 50 \
    --d 4 \
    --lam 2 \
    --t_max 10 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10 \
    --print_prog True
assert_exit_code 0
assert_in_stdout "Running simulation for psi = 0.2"
assert_in_stdout "Calculating posterior distribution using only the positive contacts"
assert_in_stdout "Calculating posterior distribution using all contacts"
assert_in_stdout "2/5 likelihoods calculated, log likelihood ="
assert_in_stdout "Saved b vs R plot to figures/b_vs_R_psi=0.2.png"
assert_in_stdout "Saved infection network GIF to figures/infection_network_psi=0.2.gif"
assert_in_stdout "Saved infection time histogram to figures/infection_time_histogram_psi=0.2.png"
assert_in_stdout "Saved infection time by case plot to figures/inf_time_by_case_psi=0.2.png"

run test_does_not_print_updates_if_print_prog_false python src/run_simulation.py \
    --N 50 \
    --d 4 \
    --lam 2 \
    --t_max 10 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10 \
    --print_prog False
assert_exit_code 0
assert_not_in_stdout "Running simulation for psi = 0.2"
assert_not_in_stdout "Calculating posterior distribution using only the positive contacts"
assert_not_in_stdout "Calculating posterior distribution using all contacts"
assert_not_in_stdout "2/5 likelihoods calculated, log likelihood ="
assert_not_in_stdout "Saved b vs R plot to figures/b_vs_R_psi=0.2.png"
assert_not_in_stdout "Saved infection network GIF to figures/infection_network_psi=0.2.gif"
assert_not_in_stdout "Saved infection time histogram to figures/infection_time_histogram_psi=0.2.png"
assert_not_in_stdout "Saved infection time by case plot to figures/inf_time_by_case_psi=0.2.png"

run test_psi_greater_than_one python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 1.1 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: psi must be a number in the interval (0,1]."

run test_psi_negative python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list -0.1 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: psi must be a number in the interval (0,1]."

run test_alpha_negative python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha -0.1 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: alpha must be a positive number"

run test_beta_negative python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta -0.1 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: beta must be a positive number"

run test_N_negative python src/run_simulation.py \
    --N -5 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: N must be a positive integer"

run test_d_negative python src/run_simulation.py \
    --N 10 \
    --d -1 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: d must be a positive integer"

run test_lam_negative python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam -2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: lam must be a positive number"

run test_t_max_negative python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam 2 \
    --t_max -10 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: t_max must be a positive number"

run test_R_negative python src/run_simulation.py \
    --N 10 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R -2 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: R must be a positive number"

run test_n_psi_negative python src/run_simulation.py \
    --N 20 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 1.5 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi -5 \
    --max_b 5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: num_psi must be a positive integer"

run test_max_b_negative python src/run_simulation.py \
    --N 20 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 1.5 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b -5.5 \
    --num_b 10
assert_exit_code 1
assert_in_stderr "Invalid input: b must be a positive number"

run test_num_b_negative python src/run_simulation.py \
    --N 20 \
    --d 4 \
    --lam 2 \
    --t_max 20 \
    --alpha 2.39 \
    --beta 0.336 \
    --R 1.5 \
    --psi_list 0.2 \
    --seed 2 \
    --n_psi 5 \
    --max_b 5 \
    --num_b -10
assert_exit_code 1
assert_in_stderr "Number of samples, -10, must be non-negative"

rm figures/contact_network.gif \
    figures/infection_network_psi=0.2.gif \
    figures/infection_network_psi=0.8.gif \
    figures/b_vs_R_psi=0.2.png \
    figures/b_vs_R_psi=0.8.png \
    figures/infection_time_histogram_psi=0.2.png \
    figures/infection_time_histogram_psi=0.8.png \
    figures/inf_time_by_case_psi=0.2.png \
    figures/inf_time_by_case_psi=0.8.png \
    figures/pos_contacts_psi_posterior_dist_psi=0.2.png \
    figures/pos_contacts_psi_posterior_dist_psi=0.8.png \
    figures/all_contacts_psi_posterior_dist_psi=0.2.png \
    figures/all_contacts_psi_posterior_dist_psi=0.8.png