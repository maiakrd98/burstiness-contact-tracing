import argparse
import numpy as np
import contact_process as cp
import infection_process as ip
import infer_parameters as inf_par
import make_figures as mf


def main():
    parser = argparse.ArgumentParser(
                        prog='run_simulation',
                        description='Run one index case simulation with '
                                    'given parameters')

    parser.add_argument('--N',
                        type=int,
                        help='number of index cases to simulate',
                        required=True)

    parser.add_argument('--d',
                        type=int,
                        help='number of contacts of each index case',
                        required=True)

    parser.add_argument('--lam',
                        type=float,
                        help='turnover rate of index case contacts',
                        required=True)

    parser.add_argument('--t_max',
                        type=float,
                        help='time to run simulation until',
                        default=None)

    parser.add_argument('--alpha',
                        type=float,
                        help='shape parameter of overall generation '
                             'time distribution',
                        required=True)

    parser.add_argument('--beta',
                        type=float,
                        help='rate parameter of overall generation '
                             'time distribution',
                        required=True)

    parser.add_argument('--R',
                        type=float,
                        help='reproduction number',
                        required=True)

    parser.add_argument('--psi_list',
                        nargs='+',
                        type=float,
                        help='burstiness parameters to simulate',
                        required=True)

    parser.add_argument('--n_psi',
                        type=int,
                        help='number of psi values to use for posterior '
                             'distribution',
                        required=True)

    parser.add_argument('--max_b',
                        type=float,
                        help='max b value to use for b vs R plot',
                        required=True)

    parser.add_argument('--num_b',
                        type=int,
                        help='number of b values to use for b vs R plot',
                        required=True)

    parser.add_argument('--seed',
                        type=int,
                        help='random seed',
                        required=True)

    parser.add_argument('--print_prog',
                        type=bool,
                        help='whether or not to print progress updates as '
                             'the program runs',
                        default=False)

    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    to_print = args.print_prog

    if to_print:
        print('Creating contact network GIF')
    contacts = cp.contact_simulation(args.d, args.lam, args.t_max, rng=rng)
    mf.animate_contact_network(contacts,
                               filename='figures/contact_network.gif')
    if to_print:
        print('Saved contact network GIF to figures/contact_network_psi.gif')

    for psi in args.psi_list:
        if to_print:
            print('\nRunning simulation for psi = ' + str(psi))
            print('___________________________________________\n')
        b = ip.determine_b(args.N,
                           args.d,
                           args.lam,
                           args.alpha,
                           args.beta,
                           psi,
                           args.R,
                           t_max=args.t_max,
                           rng=rng)

        b_vals = np.linspace(0.01, args.max_b, args.num_b)
        R_vals = []
        for b_val in b_vals:
            R_vals.append(ip.calc_R(args.N,
                                    args.d,
                                    args.lam,
                                    args.alpha,
                                    args.beta,
                                    psi,
                                    b_val,
                                    t_max=args.t_max,
                                    rng=rng))
        mf.plot_b_vs_R(b_vals,
                       R_vals,
                       R=args.R,
                       b=b,
                       filename='figures/b_vs_R_psi='+str(psi)+'.png')
        if to_print:
            print('Saved b vs R plot to figures/b_vs_R_psi='+str(psi)+'.png')

        cases_one_index = ip.sim_one_index_case(contacts,
                                                args.alpha,
                                                args.beta,
                                                psi,
                                                b,
                                                rng=rng)
        mf.animate_infection_network(cases_one_index,
                                     filename='figures/infection_network_'
                                              'psi='+str(psi)+'.gif')
        if to_print:
            print('Saved infection network GIF to figures/infection_network'
                  '_psi='+str(psi)+'.gif')

        cases = ip.sim_N_index_cases(args.N,
                                     args.d,
                                     args.lam,
                                     args.alpha,
                                     args.beta,
                                     psi,
                                     b,
                                     t_max=args.t_max,
                                     rng=rng)
        mf.plot_inf_time_hist(cases,
                              alpha=args.alpha,
                              beta=args.beta,
                              filename='figures/infection_time_histogram'
                                       '_psi='+str(psi)+'.png')
        if to_print:
            print('Saved infection time histogram to figures/infection_time'
                  '_histogram_psi='+str(psi)+'.png')
        mf.plot_inf_time_by_case(cases,
                                 filename='figures/inf_time_by_case'
                                          '_psi='+str(psi)+'.png')
        if to_print:
            print('Saved infection time by case plot to figures/inf_time'
                  '_by_case_psi='+str(psi)+'.png')

        if to_print:
            print('\nCalculating posterior distribution using only the '
                  'positive contacts')
        test_psi, lls_pos = inf_par.calc_post_dist_pos_cases(cases,
                                                             args.alpha,
                                                             args.beta,
                                                             b,
                                                             args.n_psi,
                                                             to_print=to_print)
        mf.plot_posterior_dist(test_psi,
                               lls_pos,
                               true_psi=psi,
                               filename='figures/pos_contacts_psi_posterior'
                                        '_dist_psi='+str(psi)+'.png')
        if to_print:
            print('Saved posterior distribution plot to figures/pos_'
                  'contacts_psi_posterior_dist_psi='+str(psi)+'.png')
        psi_est_pos = inf_par.calc_psi_est(test_psi, lls_pos)
        print('\nPsi estimate with positive contacts (for true psi = ' +
              str(psi) + '): ' + str(psi_est_pos))

        if to_print:
            print('\nCalculating posterior distribution using all contacts')
        test_psi, lls_all = inf_par.calc_post_dist_all(cases,
                                                       args.alpha,
                                                       args.beta,
                                                       b,
                                                       args.n_psi,
                                                       to_print=to_print)
        mf.plot_posterior_dist(test_psi,
                               lls_all,
                               true_psi=psi,
                               filename='figures/all_contacts_psi_posterior'
                                        '_dist_psi='+str(psi)+'.png')
        if to_print:
            print('Saved posterior distribution plot to figures/all_contacts_'
                  'psi_posterior_dist_psi='+str(psi)+'.png')
        psi_est_all = inf_par.calc_psi_est(test_psi, lls_all)
        print('\nPsi estimate with all contacts (for true psi = ' +
              str(psi) + '): ' + str(psi_est_all))


if __name__ == "__main__":
    main()
