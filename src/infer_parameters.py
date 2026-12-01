import sys
from scipy import integrate
from scipy import stats
import numpy as np
import pandas as pd
import contact_process as cp
import infection_process as ip
import matplotlib.pyplot as plt


def likelihood_integrand_pos_cases(u, pos_cases, alpha, beta, psi, b):
    '''
    Calculates the integrand of the likelihood function for psi, using only \
    positive cases. This is equal to:

    f_l(u; psi) product_{j=1}^{chi_i} (1-exp(-b*integral_{start_ij}^{end_ij} \
    f_epsilon(t-u; psi) dt))

    where f_l is the pdf for the lag distribution, f_epsilon is the pdf for \
    the infectiousness distribution, b is the infectiousness tuning \
    parameter, chi_i is the number of new infections caused by the ith index \
    case, start_ij is the start time of the contact between index case i and \
    new infection j, and end_ij is the end time of that contact.

    Parameters
    ----------
    u : float
        The integration variable.

    pos_cases : Numpy data frame
        A data frame containing only the positive cases for index case i, \
        including the start and end times of their contacts. Must include the \
        columns "start_contact" and "end_contact", which must contain floats \
        or ints.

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
        The integrand of the likelihood function for psi, using only positive \
        cases.
    '''

    if isinstance(u, bool) or not isinstance(u, (int, float)):
        sys.exit("Invalid input: u must be a float.")
    if not isinstance(pos_cases, pd.DataFrame):
        sys.exit("Invalid input: pos_cases must be a data frame.")
    if "start_contact" not in pos_cases.columns.values.tolist():
        sys.exit("Invalid input: pos_cases must contain column "
                 "'start_contact'")
    if "end_contact" not in pos_cases.columns.values.tolist():
        sys.exit("Invalid input: pos_cases must contain column 'end_contact'")
    start_col_type = pos_cases['start_contact'].dtype
    if start_col_type != float and start_col_type != int:
        sys.exit("Invalid input: 'start_contact' column must contain floats "
                 "or ints")
    end_col_type = pos_cases['end_contact'].dtype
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

    eps_dist = stats.gamma(a=psi*alpha, scale=1/beta)
    l_dist = stats.gamma(a=(1-psi)*alpha, scale=1/beta)

    product = 1
    for j in range(len(pos_cases)):
        start_value = eps_dist.cdf(pos_cases['start_contact'][j]-u)
        end_value = eps_dist.cdf(pos_cases['end_contact'][j]-u)
        force = end_value - start_value
        prob_of_data = 1-np.exp(-b*force)
        product *= prob_of_data

    integrand = l_dist.pdf(u)*product

    return integrand


def calc_likelihood_pos_cases(df, alpha, beta, psi, b):
    '''
    Calculates the the likelihood function for psi, using only positive \
    cases. This is equal to:

    product_{i=1}^N integral_0^infinity [f_l(u; psi) product_{j=1}^{chi_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt))] du

    where N is the number of index cases, f_l is the pdf for the lag \
    distribution, f_epsilon is the pdf for the infectiousness distribution, \
    b is the infectiousness tuning parameter, chi_i is the number of new \
    infections caused by the ith index case, start_ij is the start time of \
    the contact between index case i and new infection j, and end_ij is the \
    end time of that contact.

    Parameters
    ----------

    df : Numpy data frame
        A data frame containing the simulated contacts and infections for N \
        index cases. Must include the columns "index_case_id", \
        "start_contact", "end_contact", and "is_inf". The columns \
        "start_contact" and "end_contact" must contain floats or ints. The \
        column "is_inf" must contain booleans indicating whether the contact \
        was infected or not. This data frame must contain at least one \
        positive case.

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
    likelihood : float
        The likelihood of psi, given only data about the positive contacts of \
        N index cases.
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
    if df['end_contact'].dtype != float and df['start_contact'].dtype != int:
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

    pos_cases = df[df['is_inf']].reset_index(drop=True)
    if (len(pos_cases) == 0):
        sys.exit("Cannot perform likelihood calculation because df contains "
                 "no positive cases.")

    likelihood = 1

    for i in range(len(set(pos_cases['index_case_id']))):
        cases_ind = pos_cases[pos_cases['index_case_id'] == i]
        cases_ind = cases_ind.reset_index(drop=True)
        integral_value = integrate.quad(likelihood_integrand_pos_cases,
                                        0,
                                        np.inf,
                                        args=(cases_ind, alpha, beta, psi, b))
        likelihood *= integral_value[0]

    return likelihood


def calc_post_dist_pos_cases(df, alpha, beta, b, num_psi, to_print=False):
    # TODO: add documentation
    # TODO: add input validation
    test_psi = np.linspace(0.01, 0.99, num_psi)
    likelihoods = []
    for i in range(len(test_psi)):
        likelihoods.append(calc_likelihood_pos_cases(df,
                                                     alpha,
                                                     beta,
                                                     test_psi[i],
                                                     b))
        if to_print:
            print(str(i+1) + "/" + str(len(test_psi)) +
                  " likelihoods calculated, likelihood = " +
                  str(likelihoods[i]))
    likelihood_sum = sum(likelihoods)

    for i in range(len(likelihoods)):
        likelihoods[i] = likelihoods[i]/likelihood_sum

    return test_psi, likelihoods


def likelihood_integrand_all(u, cases, alpha, beta, psi, b):
    '''
    Calculates the integrand of the likelihood function for psi, using all \
    contacts (both positive and negative). This is equal to:

    f_l(u; psi) product_{j=1}^{chi^p_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt)) \
    product_{j=1}^{chi^n_i} \
    (exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt))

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

    cases : Numpy data frame
        A data frame containing all contacts for index case i, \
        including the start and end times of their contacts and whether or \
        not they were infected. Must include the columns "start_contact" and \
        "end_contact", which must contain floats or ints, as well as the \
        column "is_inf", which must contain booleans.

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
        The integrand of the likelihood function for psi, using all contacts.
    '''

    if isinstance(u, bool) or not isinstance(u, (int, float)):
        sys.exit("Invalid input: u must be a float.")
    if not isinstance(cases, pd.DataFrame):
        sys.exit("Invalid input: cases must be a data frame.")
    if "start_contact" not in cases.columns.values.tolist():
        sys.exit("Invalid input: cases must contain column "
                 "'start_contact'")
    if "end_contact" not in cases.columns.values.tolist():
        sys.exit("Invalid input: cases must contain column 'end_contact'")
    if "is_inf" not in cases.columns.values.tolist():
        sys.exit("Invalid input: cases must contain column 'is_inf'")
    start_col_type = cases['start_contact'].dtype
    if start_col_type != float and start_col_type != int:
        sys.exit("Invalid input: 'start_contact' column must contain floats "
                 "or ints")
    end_col_type = cases['end_contact'].dtype
    if end_col_type != float and end_col_type != int:
        sys.exit("Invalid input: 'end_contact' column must contain floats or "
                 "ints")
    if cases['is_inf'].dtype != bool:
        sys.exit("Invalid input: 'is_inf' column must contain booleans")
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

    eps_dist = stats.gamma(a=psi*alpha, scale=1/beta)
    l_dist = stats.gamma(a=(1-psi)*alpha, scale=1/beta)

    pos_cases = cases[cases['is_inf']].reset_index(drop=True)
    neg_cases = cases[~cases['is_inf']].reset_index(drop=True)

    product = 1
    for j in range(len(pos_cases)):
        start_value = eps_dist.cdf(pos_cases['start_contact'][j]-u)
        end_value = eps_dist.cdf(pos_cases['end_contact'][j]-u)
        force = end_value - start_value
        prob_of_data = 1-np.exp(-b*force)
        product *= prob_of_data

    for j in range(len(neg_cases)):
        start_value = eps_dist.cdf(neg_cases['start_contact'][j]-u)
        end_value = eps_dist.cdf(neg_cases['end_contact'][j]-u)
        force = end_value - start_value
        prob_of_data = np.exp(-b*force)
        product *= prob_of_data

    integrand = l_dist.pdf(u)*product

    return integrand


def calc_likelihood_all(df, alpha, beta, psi, b):
    '''
    Calculates the the likelihood function for psi, using all contacts (both \
    positive and negative). This is equal to:

    product_{i=1}^N integral_0^infinity
    [f_l(u; psi) product_{j=1}^{chi^p_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt)) \
    product_{j=1}^{chi^n_i} \
    (exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt))] du

    where N is the number of index cases, f_l is the pdf for the lag \
    distribution, f_epsilon is the pdf for the infectiousness distribution, \
    b is the infectiousness tuning parameter, chi^p_i is the number of new \
    infections caused by the ith index case, chi^n_i is the number of \
    negative contacts that the ith index case has, start_ij is the start time \
    of the contact between index case i and contact j, and end_ij is the end \
    time of that contact.

    Parameters
    ----------

    df : Numpy data frame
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

    psi : float
        The burstiness parameter to evaluate the likelihood for. Must be in \
        the interval (0,1).

    b : float
        The infectiousness tuning parameter, which can be adjusted to achieve \
        the desired reproduction number. Must be positive.

    Returns
    -------
    likelihood : float
        The likelihood of psi, given only data about all the contacts of \
        N index cases.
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
    if df['end_contact'].dtype != float and df['start_contact'].dtype != int:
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

    if (len(df) == 0):
        sys.exit("Cannot perform likelihood calculation because df is empty.")

    likelihood = 1

    for i in range(len(set(df['index_case_id']))):
        cases_ind = df[df['index_case_id'] == i]
        cases_ind = cases_ind.reset_index(drop=True)
        integral_value = integrate.quad(likelihood_integrand_all,
                                        0,
                                        np.inf,
                                        args=(cases_ind, alpha, beta, psi, b))
        likelihood *= integral_value[0]

    return likelihood


def calc_post_dist_all(df, alpha, beta, b, num_psi, to_print=False):
    # TODO: add documentation
    # TODO: add input validation
    test_psi = np.linspace(0.01, 0.99, num_psi)
    likelihoods = []
    for i in range(len(test_psi)):
        likelihoods.append(calc_likelihood_all(df,
                                               alpha,
                                               beta,
                                               test_psi[i],
                                               b))
        if to_print:
            print(str(i+1) + "/" + str(len(test_psi)) +
                  " likelihoods calculated, likelihood = " +
                  str(likelihoods[i]))
    likelihood_sum = sum(likelihoods)

    for i in range(len(likelihoods)):
        likelihoods[i] = likelihoods[i]/likelihood_sum

    return test_psi, likelihoods


def calc_psi_est(test_psi, likelihoods):
    # TODO: add documentation
    # TODO: add input validation

    psi_est = sum(test_psi*likelihoods)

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
    print(cases)
    print(cases[cases['is_inf']])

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


if __name__ == "__main__":
    main()
