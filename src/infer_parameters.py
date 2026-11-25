from scipy import integrate
from scipy import stats
import numpy as np
import contact_process as cp
import infection_process as ip
import matplotlib.pyplot as plt

def likelihood_integrand(u, pos_cases, alpha, beta, psi):

    #print(pos_cases)

    eps_dist = stats.gamma(a=psi*alpha, scale=1/beta)
    l_dist = stats.gamma(a=(1-psi)*alpha, scale=1/beta)

    product = 1
    for j in range(len(pos_cases)):
        # print(j)
        integral = eps_dist.cdf(pos_cases['end_contact'][j]-u) - eps_dist.cdf(pos_cases['start_contact'][j]-u)
        product *= integral

        # print(integral)
        # t_vals = np.linspace(pos_cases['start_contact'][j], pos_cases['end_contact'][j], 10)
        # f_vals = eps_dist.pdf(t_vals-u)
        # plt.scatter(t_vals, f_vals)
        # plt.show()

    return l_dist.pdf(u)*product

def calc_likelihood(df, alpha, beta, psi):

    pos_cases = df[df['is_inf']].reset_index(drop=True)
    #print(pos_cases)

    likelihood = 1

    for i in range(len(set(pos_cases['index_case_id']))):
        pos_cases_one_index = pos_cases[pos_cases['index_case_id']==i].reset_index(drop=True)
        # TODO: what if there are no positive cases for an index case?
        likelihood *= integrate.quad(likelihood_integrand, 0, np.inf, args=(pos_cases_one_index, alpha, beta, psi))[0]

    return likelihood

def main():
    rng = np.random.default_rng(4497174349061141)
    # rng = np.random.default_rng(4497174349061141+904) with psi = 0.6 is weird...

    N = 5
    d = 4
    lam = 2
    alpha = 2.39
    beta = 0.336
    psi = 0.9
    b = 2

    cases = ip.sim_N_index_cases(N, d, lam, alpha, beta, psi, b, rng=rng)
    pos_cases = cases[cases['is_inf']].reset_index(drop=True)

    print(pos_cases)

    test_psi = np.linspace(0.01, 0.99, 20)
    print(test_psi)

    # likelihood_integrand(1, pos_cases, alpha, beta, test_psi)

    likelihoods = []
    for i in range(len(test_psi)):
        likelihoods.append(calc_likelihood(cases, alpha, beta, test_psi[i]))

    print(likelihoods)
    plt.scatter(test_psi, likelihoods)
    plt.show()


if __name__ == "__main__":
    main()