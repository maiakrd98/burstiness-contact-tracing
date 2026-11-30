import argparse
import numpy as np
import contact_process as cp
import infection_process as ip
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
                        required=True)
    # TODO: make t_max default to None?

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

    parser.add_argument('--seed',
                        type=int,
                        help='random seed',
                        required=True)

    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    print('Creating contact network GIF')
    contacts = cp.contact_simulation(args.d, args.lam, args.t_max, rng=rng)
    mf.animate_contact_network(contacts,
                               filename='figures/contact_network.gif')
    print('Saved contact network GIF to figures/contact_network_psi.gif')

    # TODO: figures of b vs R??

    for psi in args.psi_list:
        print('\nRunning simulation for psi = ' + str(psi))
        b = ip.determine_b(args.N,
                           args.d,
                           args.lam,
                           args.alpha,
                           args.beta,
                           psi,
                           args.R,
                           t_max=args.t_max,
                           rng=rng)

        cases_one_index = ip.sim_one_index_case(contacts,
                                                args.alpha,
                                                args.beta,
                                                psi,
                                                b,
                                                rng=rng)
        mf.animate_infection_network(cases_one_index,
                                     filename='figures/infection_network_'
                                              'psi='+str(psi)+'.gif')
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
        print('Saved infection time histogram to figures/infection_time'
              '_histogram_psi='+str(psi)+'.png')
        mf.plot_inf_time_by_case(cases,
                                 filename='figures/inf_time_by_case'
                                          '_psi='+str(psi)+'.png')
        print('Saved infection time by case plot to figures/inf_time'
              '_by_case_psi='+str(psi)+'.png')


'''
    df = cp.contact_simulation(args.d, args.lam, args.t_max, rng=rng)

    # make contact network GIF
    mf.animate_contact_network(
        df, filename='figures/contact_network.gif')
    print('Saved contact network GIF to figures/contact_network.gif')

    new_df = ip.sim_one_index_case(
        df, args.alpha, args.beta, args.psi, args.b, rng=rng)
    print(new_df)

    # make infection network GIF
    mf.animate_infection_network(
        new_df, filename='figures/infection_network.gif')
'''

if __name__ == "__main__":
    main()
