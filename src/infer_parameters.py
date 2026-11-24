from scipy import integrate
import numpy as np
import contact_process as cp
import infection_process as ip

def calc_likelihood(df, alpha, beta, psi):

    pass

def main():
    rng = np.random.default_rng(4497174349061141)

    N = 100
    d = 4
    lam = 2
    alpha = 2.39
    beta = 0.336
    psi = 0.1
    b = 2

    cases = ip.sim_N_index_cases(N, d, lam, alpha, beta, psi, b, rng=rng)

    test_psi = 0.2

    print(calc_likelihood(cases, alpha, beta, test_psi))


if __name__ == "__main__":
    main()