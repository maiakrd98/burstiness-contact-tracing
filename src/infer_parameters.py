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
        nonempty, contain floats, and be the same length as starts and \
        is_inf. Each element of ends must be greater than or equal to the \
        corresponding element of starts.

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

    if isinstance(u, bool) or not isinstance(u, (int, float)):
        sys.exit("Invalid input: u must be a float or an int.")
    if not isinstance(starts, np.ndarray):
        sys.exit("Invalid input: starts must be a numpy array.")
    if starts.ndim != 1:
        sys.exit("Invalid input: starts must be one dimensional.")
    if len(starts) == 0:
        sys.exit("Invalid input: starts must be nonempty.")
    if starts.dtype != float and starts.dtype != int:
        sys.exit("Invalid input: starts must contain floats (or ints).")
    if not isinstance(ends, np.ndarray):
        sys.exit("Invalid input: ends must be a numpy array.")
    if ends.ndim != 1:
        sys.exit("Invalid input: ends must be one dimensional.")
    if len(ends) == 0:
        sys.exit("Invalid input: ends must be nonempty.")
    if ends.dtype != float and ends.dtype != int:
        sys.exit("Invalid input: ends must contain floats (or ints).")
    if not isinstance(is_inf, np.ndarray):
        sys.exit("Invalid input: is_inf must be a numpy array.")
    if is_inf.ndim != 1:
        sys.exit("Invalid input: is_inf must be one dimensional.")
    if len(is_inf) == 0:
        sys.exit("Invalid input: is_inf must be nonempty.")
    if is_inf.dtype != bool:
        sys.exit("Invalid input: is_inf must contain booleans.")
    if not (len(starts) == len(ends) == len(is_inf)):
        sys.exit("Invalid input: starts, ends, and is_inf must all be the "
                 "same length.")
    if any(starts > ends):
        sys.exit("Invalid input: At least one element of ends is less than "
                 "the corresponding element of starts, which is not allowed.")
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
    included, the likelihood is equal to:

    product_{i=1}^N integral_0^infinity [f_l(u; psi) product_{j=1}^{chi_i} \
    (1-exp(-b*integral_{start_ij}^{end_ij} f_epsilon(t-u; psi) dt))] du.

    If all contacts are included, the likelihood is equal to:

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
        A nonempty list containing tuples, each of which corresponds to an \
        index case i and contains three lists: one of the start times of i's \
        relevant contacts (either all contacts or just the positive ones, \
        depending on the method), one of the end times of i's relevant \
        contacts, and one with True of False depending on whether that \
        contact was infected or not. The start times and end times must be \
        floats.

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

    if not isinstance(groups, list):
        sys.exit("Invalid input: groups must be a list.")
    if len(groups) == 0:
        sys.exit("Invalid input: groups must be nonempty.")
    if not all(isinstance(item, tuple) and len(item) == 3 for item in groups):
        sys.exit("Invalid input: each element in groups must be a tuple of "
                 "length three.")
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

    log_likelihood = 0

    for starts, ends, is_inf in groups:
        # call likelihood_integrand for input validation
        likelihood_integrand(1, starts, ends, is_inf, alpha, beta, psi, b)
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
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        sys.exit("Invalid input: b must be a positive number.")
    if not np.isfinite(b) or b <= 0:
        sys.exit("Invalid input: b must be a positive number.")
    if isinstance(num_psi, bool) or not isinstance(num_psi, int):
        sys.exit("Invalid input: num_psi must be a positive integer.")
    if num_psi <= 0:
        sys.exit("Invalid input: num_psi must be a positive integer.")
    if not isinstance(to_print, bool):
        sys.exit("Invalid input: to_print must be a boolean.")

    df_pos = df[df['is_inf']]
    if len(df_pos) == 0:
        sys.exit("Cannot calculate likelihood because df has no positive "
                 "cases.")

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

    if not isinstance(df, pd.DataFrame):
        sys.exit("Invalid input: df must be a data frame.")
    if len(df) == 0:
        sys.exit("Invalid input: df be nonempty.")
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
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        sys.exit("Invalid input: b must be a positive number.")
    if not np.isfinite(b) or b <= 0:
        sys.exit("Invalid input: b must be a positive number.")
    if isinstance(num_psi, bool) or not isinstance(num_psi, int):
        sys.exit("Invalid input: num_psi must be a positive integer.")
    if num_psi <= 0:
        sys.exit("Invalid input: num_psi must be a positive integer.")
    if not isinstance(to_print, bool):
        sys.exit("Invalid input: to_print must be a boolean.")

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
        distribution was evaluated. Must nonempty and contain floats or ints. \
        Must be the same length as posterior.

    posterior : numpy array
        A one dimensional array of the values of the posterior distribution \
        for psi, evaluated at the points in test_psi. Must be nonempty and \
        contain floats or ints. Must be the same length as test_psi.

    Returns
    -------
    psi_est : float
        An estimate of psi calculated by finding the mean of the posterior \
        distribution.
    '''

    if not isinstance(test_psi, np.ndarray):
        sys.exit("Invalid input: test_psi must be a numpy array.")
    if test_psi.ndim != 1:
        sys.exit("Invalid input: test_psi must be one dimensional.")
    if len(test_psi) == 0:
        sys.exit("Invalid input: test_psi must be nonempty.")
    if test_psi.dtype != float and test_psi.dtype != int:
        sys.exit("Invalid input: test_psi must contain floats or ints.")
    if not isinstance(posterior, np.ndarray):
        sys.exit("Invalid input: posterior must be a numpy array.")
    if posterior.ndim != 1:
        sys.exit("Invalid input: posterior must be one dimensional.")
    if len(posterior) == 0:
        sys.exit("Invalid input: posterior must be nonempty.")
    if posterior.dtype != float and posterior.dtype != int:
        sys.exit("Invalid input: posterior must contain floats or ints.")
    if len(test_psi) != len(posterior):
        sys.exit("Invalid input: test_psi and posterior must be the same "
                 "length.")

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

    starts = np.array([1, 2])
    ends = np.array([3, 1])
    is_inf = np.array([True, False])
    print(likelihood_integrand(1, starts, ends, is_inf, alpha, beta, psi, b))
    groups = [(g["start_contact"].to_numpy(float),
               g["end_contact"].to_numpy(float),
               g["is_inf"].to_numpy(bool))
              for _, g in cases.groupby('index_case_id')]

    # print(calc_log_likelihood(groups, alpha, beta, psi, b))


if __name__ == "__main__":
    main()
