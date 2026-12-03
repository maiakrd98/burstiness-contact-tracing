import sys
import math
from scipy import integrate
from scipy import stats
from scipy import special
import numpy as np
import pandas as pd
import contact_process as cp
import infection_process as ip
import matplotlib.pyplot as plt
# TODO: clean up these


def likelihood_integrand(u, starts, ends, is_inf, alpha, beta, psi, b):
    '''
    Calculates the integrand of the likelihood function for psi, based on the \
    contact and infection data in starts, ends, and is_inf. If only positive \
    contacts are included, the integrand is equal to:

    f_l(u; psi) product_{j=1}^{chi^p_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt)).

    If all contacts are included, the integrand is equal to:

    f_l(u; psi) product_{j=1}^{chi^p_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt)) \
    product_{j=1}^{chi^n_i} \
    (exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt)).

    where f_l is the pdf for the lag distribution, f_epsilon is the pdf for \
    the infectiousness distribution, b is the infectiousness tuning \
    parameter, chi^p_i is the number of new infections caused by the ith \
    index case, chi^n_i is the number of negative contacts that the ith index \
    case has, start_ij is the start time of the contact between index case i \
    and contact j, and end_ij is the end time of that contact.

    Parameters
    ----------
    u : float
        The integration variable.

    starts : numpy array
        A one dimentional numpy array containing the start times of the \
        relevant contacts of index case i (either all contacts or only \
        positive contacts depending on which method you are using). Must be \
        nonempty, contain floats, and be the same length as ends and is_inf.

    ends : numpy array
        A one dimentional numpy array containing the end times of the \
        relevant contacts of index case i (either all contacts or only \
        positive contacts depending on which method you are using). Must be \
        nonempty, contain floats, and be the same length as starts and is_inf.

    is_inf : numpy array
        A one dimentional numpy array containing the infection status of the \
        relevant contacts of index case i (either all contacts or only \
        positive contacts depending on which method you are using). Must be \
        nonempty, contain booleans, and be the same length as starts and ends.

    alpha : float
        The shape parameter of the overall population generation interval \
        distribution (which is assumed to be gamma distributed). Must be \
        positive.

    beta : float
        The rate parameter of the overall population generation interval \
        distribution. Note that beta is equal to 1/scale in the scale \
        parameterization of the gamma distribution. Must be positive.

    psi : float
        The burstiness parameter to evaluate the likelihood integrand for. \
        Must be in the interval (0,1).

    b : float
        The infectiousness tuning parameter, which can be adjusted to achieve \
        the desired reproduction number. Must be positive.

    Returns
    -------
    integrand : float
        The integrand of the likelihood function for psi.
    '''

    # TODO: fix validation, check that arrays are 1d and same length!!!
    '''
    if isinstance(u, bool) or not isinstance(u, (int, float)):
        sys.exit("Invalid input: u must be a float.")
    if not isinstance(contacts, pd.DataFrame):
        sys.exit("Invalid input: contacts must be a data frame.")
    if "start_contact" not in contacts.columns.values.tolist():
        sys.exit("Invalid input: contacts must contain column "
                 "'start_contact'")
    if "end_contact" not in contacts.columns.values.tolist():
        sys.exit("Invalid input: contacts must contain column 'end_contact'")
    start_col_type = contacts['start_contact'].dtype
    if start_col_type != float and start_col_type != int:
        sys.exit("Invalid input: 'start_contact' column must contain floats "
                 "or ints")
    end_col_type = contacts['end_contact'].dtype
    if end_col_type != float and end_col_type != int:
        sys.exit("Invalid input: 'end_contact' column must contain floats or "
                 "ints")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        sys.exit("Invalid input: alpha must be a positive number.")
    if not np.isfinite(alpha) or alpha <= 0:
        sys.exit("Invalid input: alpha must be a positive number.")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        sys.exit("Invalid input: beta must be a positive number.")
    if not np.isfinite(beta) or beta <= 0:
        sys.exit("Invalid input: beta must be a positive number.")
    if isinstance(psi, bool) or not isinstance(psi, (int, float)):
        sys.exit("Invalid input: psi must be a number in the interval (0,1).")
    if psi <= 0 or psi >= 1:
        sys.exit("Invalid input: psi must be a number in the interval (0,1).")
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        sys.exit("Invalid input: b must be a positive number.")
    if not np.isfinite(b) or b <= 0:
        sys.exit("Invalid input: b must be a positive number.")
    '''

    start_values = special.gdtr(beta, psi*alpha, np.clip(starts-u, 0, None))
    end_values = special.gdtr(beta, psi*alpha, np.clip(ends-u, 0, None))
    forces = end_values - start_values
    with np.errstate(divide='ignore'):
        log_probs = np.where(is_inf, np.log(-np.expm1(-b*forces)), -b*forces)

    log_lag_prob = (-beta*u + ((1-psi)*alpha-1)*np.log(u) +
                    (1-psi)*alpha*np.log(beta)
                    - special.gammaln((1-psi)*alpha))

    integrand = np.exp(log_lag_prob + log_probs.sum())

    return integrand


def calc_log_likelihood(groups, alpha, beta, psi, b):
    '''
    Calculates the log of the likelihood function for psi, based on the \
    contact and infection data in groups. If only positive contacts are \
    included, this is equal to:

    product_{i=1}^N integral_0^infinity [f_l(u; psi) product_{j=1}^{chi_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt))] du.

    If all contacts are included, it is equal to:

    product_{i=1}^N integral_0^infinity
    [f_l(u; psi) product_{j=1}^{chi^p_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt)) \
    product_{j=1}^{chi^n_i} \
    (exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt))] du.

    where N is the number of index cases, f_l is the pdf for the lag \
    distribution, f_epsilon is the pdf for the infectiousness distribution, \
    b is the infectiousness tuning parameter, chi^p_i is the number of new \
    infections caused by the ith index case, chi^n_i is the number of \
    negative contacts that the ith index case has, start_ij is the start time \
    of the contact between index case i and contact j, and end_ij is the end \
    time of that contact.

    Parameters
    ----------
    groups : list
        A list containing tuples, each of which corresponds to an index case \
        i and contains three lists: one of the start times of i's relevant \
        contacts (either all contacts or just the positive ones, depending on \
        the method), one of the end times of i's relevant contacts, and one \
        with True of False depending on whether that contact was infected or \
        not. The start times and end times must be floats.

    alpha : float
        The shape parameter of the overall population generation interval \
        distribution (which is assumed to be gamma distributed). Must be \
        positive.

    beta : float
        The rate parameter of the overall population generation interval \
        distribution. Note that beta is equal to 1/scale in the scale \
        parameterization of the gamma distribution. Must be positive.

    psi : float
        The burstiness parameter to evaluate the likelihood for. Must be in \
        the interval (0,1).

    b : float
        The infectiousness tuning parameter, which can be adjusted to achieve \
        the desired reproduction number. Must be positive.

    Returns
    -------
    log_likelihood : float
        The log of the likelihood of psi, given the data in groups.
    '''

    # TODO: fix validation
    '''
    if not isinstance(df, pd.DataFrame):
        sys.exit("Invalid input: df must be a data frame.")
    if "index_case_id" not in df.columns.values.tolist():
        sys.exit("Invalid input: df must contain column 'index_case_id'")
    if "start_contact" not in df.columns.values.tolist():
        sys.exit("Invalid input: df must contain column 'start_contact'")
    if "end_contact" not in df.columns.values.tolist():
        sys.exit("Invalid input: df must contain column 'end_contact'")
    if "is_inf" not in df.columns.values.tolist():
        sys.exit("Invalid input: df must contain column 'is_inf'")
    if df['is_inf'].dtype != bool:
        sys.exit("Invalid input: 'is_inf' column must contain booleans")
    if df['start_contact'].dtype != float and df['start_contact'].dtype != int:
        sys.exit("Invalid input: 'start_contact' column must contain floats "
                 "or ints")
    if df['end_contact'].dtype != float and df['end_contact'].dtype != int:
        sys.exit("Invalid input: 'end_contact' column must contain floats or "
                 "ints")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        sys.exit("Invalid input: alpha must be a positive number.")
    if not np.isfinite(alpha) or alpha <= 0:
        sys.exit("Invalid input: alpha must be a positive number.")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        sys.exit("Invalid input: beta must be a positive number.")
    if not np.isfinite(beta) or beta <= 0:
        sys.exit("Invalid input: beta must be a positive number.")
    if isinstance(psi, bool) or not isinstance(psi, (int, float)):
        sys.exit("Invalid input: psi must be a number in the interval (0,1).")
    if psi <= 0 or psi >= 1:
        sys.exit("Invalid input: psi must be a number in the interval (0,1).")
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        sys.exit("Invalid input: b must be a positive number.")
    if not np.isfinite(b) or b <= 0:
        sys.exit("Invalid input: b must be a positive number.")
    # TODO: check that groups is nonempty

    '''
    log_likelihood = 0

    for starts, ends, is_inf in groups:
        if is_inf.any():
            upper = min(ends[is_inf])
        else:
            upper = max(ends)
        pts = np.unique(np.concatenate([starts, ends]))
        args = (starts, ends, is_inf, alpha, beta, psi, b)
        integral = integrate.quad(likelihood_integrand,
                                  0,
                                  upper,
                                  args=args,
                                  points=pts)
        int_val = integral[0]
        if not is_inf.any():
            int_val += stats.gamma.sf(upper, (1-psi)*alpha, scale=1/beta)
        log_likelihood += np.log(int_val)

    return log_likelihood


def calc_post_dist_pos_cases(df, alpha, beta, b, num_psi, to_print=False):
    '''
    Calculates the posterior distribution for psi given only the positive \
    contacts in df, assuming a flat prior. This is equal to the normalized \
    likelihood. It is evaluated on an evenly spaced grid between 0.01 and \
    0.99  with num_psi points.

    Parameters
    ----------
    df : Pandas Data Frame
        A data frame containing the simulated contacts and infections for N \
        index cases. Must include the columns "index_case_id", \
        "start_contact", "end_contact", and "is_inf". The columns \
        "start_contact" and "end_contact" must contain floats or ints. The \
        column "is_inf" must contain booleans indicating whether the contact \
        was infected or not. Must contain at least one positive case.

    alpha : float
        The shape parameter of the overall population generation interval \
        distribution (which is assumed to be gamma distributed). Must be \
        positive.

    beta : float
        The rate parameter of the overall population generation interval \
        distribution. Note that beta is equal to 1/scale in the scale \
        parameterization of the gamma distribution. Must be positive.

    b : float
        The infectiousness tuning parameter, which can be adjusted to achieve \
        the desired reproduction number. Must be positive.

    num_psi : int
        The number of psi values at which to evaluate the posterior \
        distribution. Must be positive.

    to_print : bool (optional)
        Whether or not to print updates on the likelihood calculation \
        progress. Defaults to False.

    Returns
    -------
    test_psi : numpy array
        A one dimensional array of the psi values that the posterior \
        distribution was evaluated at. This is an evenly spaced grid between \
        0.01 and 0.99 with num_psi points.

    posterior : numpy array
        A one dimensional array of the values of the posterior distribution \
        for psi, evaluated at the points in test_psi.
    '''
    # TODO: add input validation, including that df has pos cases
    df_pos = df[df['is_inf']]

    groups = [(g["start_contact"].to_numpy(float),
               g["end_contact"].to_numpy(float),
               g["is_inf"].to_numpy(bool))
              for _, g in df_pos.groupby('index_case_id')]

    test_psi = np.linspace(0.01, 0.99, num_psi)
    log_liks = []
    for i in range(len(test_psi)):
        log_liks.append(calc_log_likelihood(groups,
                                            alpha,
                                            beta,
                                            test_psi[i],
                                            b))
        if to_print:
            print(str(i+1) + "/" + str(len(test_psi)) +
                  " likelihoods calculated, log likelihood = " +
                  str(log_liks[i]))

    posterior = np.exp(log_liks-special.logsumexp(log_liks))

    breakpoint()

    return test_psi, posterior


def calc_post_dist_all(df, alpha, beta, b, num_psi, to_print=False):
    '''
    Calculates the posterior distribution for psi given all contacts in df, \
    assuming a flat prior. This is equal to the normalized likelihood. It is \
    evaluated on an evenly spaced grid between 0.01 and 0.99  with num_psi \
    points.

    Parameters
    ----------
    df : Pandas Data Frame
        A nonempty data frame containing the simulated contacts and \
        infections for N index cases. Must include the columns \
        "index_case_id", "start_contact", "end_contact", and "is_inf". The \
        columns "start_contact" and "end_contact" must contain floats or \
        ints. The column "is_inf" must contain booleans indicating whether \
        the contact was infected or not.

    alpha : float
        The shape parameter of the overall population generation interval \
        distribution (which is assumed to be gamma distributed). Must be \
        positive.

    beta : float
        The rate parameter of the overall population generation interval \
        distribution. Note that beta is equal to 1/scale in the scale \
        parameterization of the gamma distribution. Must be positive.

    b : float
        The infectiousness tuning parameter, which can be adjusted to achieve \
        the desired reproduction number. Must be positive.

    num_psi : int
        The number of psi values at which to evaluate the posterior \
        distribution. Must be positive.

    to_print : bool (optional)
        Whether or not to print updates on the likelihood calculation \
        progress. Defaults to False.

    Returns
    -------
    test_psi : numpy array
        A one dimensional array of the psi values that the posterior \
        distribution was evaluated at. This is an evenly spaced grid between \
        0.01 and 0.99 with num_psi points.

    posterior : numpy array
        A one dimensional array of the values of the posterior distribution \
        for psi, evaluated at the points in test_psi.
    '''
    # TODO: add input validation

    groups = [(g["start_contact"].to_numpy(float),
               g["end_contact"].to_numpy(float),
               g["is_inf"].to_numpy(bool))
              for _, g in df.groupby('index_case_id')]

    test_psi = np.linspace(0.01, 0.99, num_psi)
    log_liks = []
    for i in range(len(test_psi)):
        log_liks.append(calc_log_likelihood(groups,
                                            alpha,
                                            beta,
                                            test_psi[i],
                                            b))
        if to_print:
            print(str(i+1) + "/" + str(len(test_psi)) +
                  " likelihoods calculated, log likelihood = " +
                  str(log_liks[i]))

    posterior = np.exp(log_liks-special.logsumexp(log_liks))

    return test_psi, posterior


def calc_psi_est(test_psi, posterior):
    '''
    Calculates the mean of the posterior distribution for psi.

    Parameters
    ----------
    test_psi : numpy array
        A one dimensional array of the psi values at which the posterior \
        distribution was evaluated. Must contain floats or ints.

    posterior : numpy array
        A one dimensional array of the values of the posterior distribution \
        for psi, evaluated at the points in test_psi. Must contain floats or \
        ints.

    Returns
    -------
    psi_est : float
        An estimate of psi calculated by finding the mean of the posterior \
        distribution.
    '''
    # TODO: add input validation

    psi_est = sum(test_psi*posterior)

    return psi_est


def main():
    # TODO: edit this down
    rng = np.random.default_rng(4497174349061149)

    N = 5
    d = 5
    lam = 2
    alpha = 2.39
    beta = 0.336
    psi = 0.1
    b = 4

    cases = ip.sim_N_index_cases(N,
                                 d,
                                 lam,
                                 alpha,
                                 beta,
                                 psi,
                                 b,
                                 t_max=15,
                                 rng=rng)

    print(calc_post_dist_pos_cases(cases, alpha, beta, b, 3))

    # starts = np.array([[1, 2], [1, 2]])
    # print(starts)
    # ends = np.array([3, 3])
    # is_inf = np.array([True, True])
    # print(likelihood_integrand(1, starts, ends, is_inf, alpha, beta, psi, b))

    '''

    test_psi = np.linspace(0.01, 0.99, 20)

    likelihoods = []
    likelihoods_all = []
    for i in range(len(test_psi)):
        likelihoods.append(calc_likelihood_pos_cases(cases,
                                                     alpha,
                                                     beta,
                                                     test_psi[i],
                                                     b))
    for i in range(len(test_psi)):
        likelihoods_all.append(calc_likelihood_all(cases,
                                                   alpha,
                                                   beta,
                                                   test_psi[i],
                                                   b))

    likelihood_sum = sum(likelihoods)
    likelihood_all_sum = sum(likelihoods_all)

    for i in range(len(likelihoods)):
        likelihoods[i] = likelihoods[i]/likelihood_sum
    for i in range(len(likelihoods_all)):
        likelihoods_all[i] = likelihoods_all[i]/likelihood_all_sum

    psi_est_pos = sum(test_psi*likelihoods)
    psi_est_all = sum(test_psi*likelihoods_all)

    print("psi estimate with positive contacts:" + str(psi_est_pos))
    print("psi estimate with all contacts:" + str(psi_est_all))

    plt.scatter(test_psi, likelihoods)
    plt.scatter(test_psi, likelihoods_all)
    plt.show()
'''


if __name__ == "__main__":
    main()
