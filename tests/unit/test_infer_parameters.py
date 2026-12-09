import sys
import unittest
import pandas as pd
import numpy as np
from scipy import stats
sys.path.append("src")  # noqa
import infer_parameters as ip


class TestLikelihoodIntegrand(unittest.TestCase):

    def test_correct_for_known_value_pos_only(self):
        starts = np.array([0, 1])
        ends = np.array([2, 3])
        is_inf = np.array([True, True])

        u = 1
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        integrand = ip.likelihood_integrand(u,
                                            starts,
                                            ends,
                                            is_inf,
                                            alpha,
                                            beta,
                                            psi,
                                            b)

        self.assertAlmostEqual(integrand, 0.109753755678)

    def test_correct_for_known_value_all(self):
        starts = np.array([0, 1, 2])
        ends = np.array([2, 3, 4])
        is_inf = np.array([True, True, False])

        u = 1.5
        alpha = 3
        beta = 4
        psi = 0.4
        b = 2

        integrand = ip.likelihood_integrand(u,
                                            starts,
                                            ends,
                                            is_inf,
                                            alpha,
                                            beta,
                                            psi,
                                            b)

        self.assertAlmostEqual(integrand, 0.0215564721779)

    def test_multiplication_correct(self):
        rng = np.random.default_rng(0)
        starts = np.array([0, 0, 0])
        ends = np.array([3, 3, 3])
        is_inf = np.array([True, True, True])

        for _ in range(10):
            u = rng.uniform(0, 3)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            one_case = ip.likelihood_integrand(u,
                                               starts[0:1],
                                               ends[0:1],
                                               is_inf[0:1],
                                               alpha,
                                               beta,
                                               psi,
                                               b)
            two_cases = ip.likelihood_integrand(u,
                                                starts[0:2],
                                                ends[0:2],
                                                is_inf[0:2],
                                                alpha,
                                                beta,
                                                psi,
                                                b)
            three_cases = ip.likelihood_integrand(u,
                                                  starts[0:3],
                                                  ends[0:3],
                                                  is_inf[0:3],
                                                  alpha,
                                                  beta,
                                                  psi,
                                                  b)

            self.assertAlmostEqual(three_cases/two_cases, two_cases/one_case)

    def test_multiplication_correct_neg_contacts(self):
        rng = np.random.default_rng(0)
        starts = np.array([0, 1, 1, 1])
        ends = np.array([2, 3, 3, 3])
        is_inf = np.array([True, False, False, False])

        for _ in range(10):
            u = rng.uniform(0, 2)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            one_case = ip.likelihood_integrand(u,
                                               starts[0:2],
                                               ends[0:2],
                                               is_inf[0:2],
                                               alpha,
                                               beta,
                                               psi,
                                               b)
            two_cases = ip.likelihood_integrand(u,
                                                starts[0:3],
                                                ends[0:3],
                                                is_inf[0:3],
                                                alpha,
                                                beta,
                                                psi,
                                                b)
            three_cases = ip.likelihood_integrand(u,
                                                  starts[0:4],
                                                  ends[0:4],
                                                  is_inf[0:4],
                                                  alpha,
                                                  beta,
                                                  psi,
                                                  b)

            self.assertAlmostEqual(three_cases/two_cases, two_cases/one_case)

    def test_smaller_for_later_pos_contacts(self):
        rng = np.random.default_rng(0)

        for _ in range(100):
            early_starts = np.array(rng.uniform(0, 1, 10))
            early_ends = np.array(early_starts + rng.uniform(1, 2, 10))
            late_starts = np.array(rng.uniform(5, 10, 10))
            late_ends = np.array(late_starts + rng.uniform(1, 2, 10))
            is_inf = np.array(10*[True])

            u = rng.uniform(0, 1)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            early_integrand = ip.likelihood_integrand(u,
                                                      early_starts,
                                                      early_ends,
                                                      is_inf,
                                                      alpha,
                                                      beta,
                                                      psi,
                                                      b)
            late_integrand = ip.likelihood_integrand(u,
                                                     late_starts,
                                                     late_ends,
                                                     is_inf,
                                                     alpha,
                                                     beta,
                                                     psi,
                                                     b)

            self.assertTrue(late_integrand <= early_integrand)

    def test_greater_for_later_neg_contacts(self):
        rng = np.random.default_rng(0)

        for _ in range(100):
            early_starts = np.array(rng.uniform(0, 1, 10))
            early_ends = np.array(early_starts + rng.uniform(1, 2, 10))
            late_starts = np.array(rng.uniform(5, 10, 10))
            late_ends = np.array(late_starts + rng.uniform(1, 2, 10))
            is_inf = np.array(10*[False])

            u = rng.uniform(0, 1)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            early_integrand = ip.likelihood_integrand(u,
                                                      early_starts,
                                                      early_ends,
                                                      is_inf,
                                                      alpha,
                                                      beta,
                                                      psi,
                                                      b)
            late_integrand = ip.likelihood_integrand(u,
                                                     late_starts,
                                                     late_ends,
                                                     is_inf,
                                                     alpha,
                                                     beta,
                                                     psi,
                                                     b)

            self.assertTrue(late_integrand >= early_integrand)

    def test_zero_if_u_after_pos_contacts(self):
        rng = np.random.default_rng(0)
        starts = np.array([0, 2.1, 1.2, 3.2])
        ends = np.array([1.3, 3.3, 1.3, 4.2])
        is_inf = np.array(4*[True])

        for _ in range(10):
            u = rng.uniform(1.3, 10)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            integrand = ip.likelihood_integrand(u,
                                                starts,
                                                ends,
                                                is_inf,
                                                alpha,
                                                beta,
                                                psi,
                                                b)

            self.assertEqual(integrand, 0)

    def test_f_l_if_u_after_all_neg_contacts(self):
        rng = np.random.default_rng(0)
        starts = np.array([0.9, 2.4, 1.6, 2.2])
        ends = np.array([1.5, 3.6, 1.9, 4.2])
        is_inf = np.array(4*[False])

        for _ in range(10):
            u = rng.uniform(4.2, 10)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            integrand = ip.likelihood_integrand(u,
                                                starts,
                                                ends,
                                                is_inf,
                                                alpha,
                                                beta,
                                                psi,
                                                b)

            f_l = stats.gamma.pdf(u, a=(1-psi)*alpha, scale=1/beta)

            self.assertAlmostEqual(integrand, f_l)

    def test_smaller_with_all_contacts(self):
        rng = np.random.default_rng(0)

        df = pd.DataFrame([[0, 2.3, True],
                           [0, 1.2, False],
                           [1.2, 4.7, True],
                           [3.1, 4.8, False]],
                          columns=['start_contact', 'end_contact', 'is_inf'])
        starts = np.array(df['start_contact'])
        ends = np.array(df['end_contact'])
        is_inf = np.array(df['is_inf'])

        pos_df = df[df['is_inf']]
        pos_starts = np.array(pos_df['start_contact'])
        pos_ends = np.array(pos_df['end_contact'])
        pos_is_inf = np.array(pos_df['is_inf'])

        for _ in range(10):
            u = rng.uniform(0, 5)
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            integrand = ip.likelihood_integrand(u,
                                                starts,
                                                ends,
                                                is_inf,
                                                alpha,
                                                beta,
                                                psi,
                                                b)

            integrand_pos = ip.likelihood_integrand(u,
                                                    pos_starts,
                                                    pos_ends,
                                                    pos_is_inf,
                                                    alpha,
                                                    beta,
                                                    psi,
                                                    b)

            self.assertTrue(integrand <= integrand_pos)

    def test_bad_u(self):
        starts = np.array([0, 2.1, 1.2, 3.2])
        ends = np.array([1.3, 3.3, 1.3, 4.2])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2
        for bad_u in [[1, 2, 3], False, "hi"]:
            with self.subTest(u=bad_u):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand(bad_u,
                                            starts,
                                            ends,
                                            is_inf,
                                            alpha,
                                            beta,
                                            psi,
                                            b)
                self.assertEqual("Invalid input: u must be a float or an int.",
                                 str(cm.exception))

    def test_bad_starts(self):
        u = 1
        ends = np.array([1.3, 3.3, 1.3, 4.2])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        starts_not_array = [1, 2, 3]
        with self.subTest(starts=starts_not_array):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts_not_array,
                                        ends,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts must be a numpy array.",
                             str(cm.exception))

        starts_not_1d = np.array([[1, 2], [3, 4]])
        with self.subTest(starts=starts_not_1d):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts_not_1d,
                                        ends,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts must be one dimensional.",
                             str(cm.exception))

        starts_empty = np.array([])
        with self.subTest(starts=starts_empty):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts_empty,
                                        ends,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts must be nonempty.",
                             str(cm.exception))

        starts_wrong_type = np.array(["hi", "bye"])
        with self.subTest(starts=starts_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts_wrong_type,
                                        ends,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts must contain floats "
                             "(or ints).",
                             str(cm.exception))

    def test_bad_ends(self):
        u = 1
        starts = np.array([0, 2.1, 1.3, 2.2])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        ends_not_array = [1, 2, 3]
        with self.subTest(ends=ends_not_array):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends_not_array,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: ends must be a numpy array.",
                             str(cm.exception))

        ends_not_1d = np.array([[1, 2], [3, 4]])
        with self.subTest(ends=ends_not_1d):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends_not_1d,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: ends must be one dimensional.",
                             str(cm.exception))

        ends_empty = np.array([])
        with self.subTest(ends=ends_empty):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends_empty,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: ends must be nonempty.",
                             str(cm.exception))

        ends_wrong_type = np.array(["hi", "bye"])
        with self.subTest(ends=ends_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends_wrong_type,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: ends must contain floats "
                             "(or ints).",
                             str(cm.exception))

    def test_bad_is_inf(self):
        u = 1
        starts = np.array([0, 2.1, 1.3, 2.2])
        ends = np.array([1.1, 3, 2, 4])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        is_inf_not_array = [1, 2, 3]
        with self.subTest(is_inf=is_inf_not_array):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends,
                                        is_inf_not_array,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: is_inf must be a numpy array.",
                             str(cm.exception))

        is_inf_not_1d = np.array([[1, 2], [3, 4]])
        with self.subTest(is_inf=is_inf_not_1d):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends,
                                        is_inf_not_1d,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: is_inf must be one dimensional.",
                             str(cm.exception))

        is_inf_empty = np.array([])
        with self.subTest(is_inf=is_inf_empty):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends,
                                        is_inf_empty,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: is_inf must be nonempty.",
                             str(cm.exception))

        is_inf_wrong_type = np.array([1, 2])
        with self.subTest(is_inf=is_inf_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends,
                                        is_inf_wrong_type,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: is_inf must contain booleans.",
                             str(cm.exception))

    def test_starts_greater_than_ends(self):
        u = 1
        starts = np.array([1.2, 2.1, 1.3, 2.2])
        ends = np.array([1.1, 3, 2, 4])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        with self.assertRaises(SystemExit) as cm:
            ip.likelihood_integrand(u,
                                    starts,
                                    ends,
                                    is_inf,
                                    alpha,
                                    beta,
                                    psi,
                                    b)
        self.assertEqual("Invalid input: At least one element of ends is less "
                         "than the corresponding element of starts, which is "
                         "not allowed.",
                         str(cm.exception))

    def test_starts_ends_is_inf_wrong_length(self):
        u = 1
        starts = np.array([1.2, 2.1, 1.3, 2.2])
        ends = np.array([1.4, 3, 2, 4])
        is_inf = np.array([True, True, False, True])
        starts_long = np.array([1.2, 2.1, 1.3, 2.2, 1.6])
        ends_long = np.array([1.4, 3, 2, 4, 4.6])
        is_inf_long = np.array([True, True, False, True, False])
        ends_short = np.array([1.4, 3, 2])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        with self.subTest("starts too long"):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts_long,
                                        ends,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts, ends, and is_inf must "
                             "all be the same length.",
                             str(cm.exception))

        with self.subTest("ends too long"):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends_long,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts, ends, and is_inf must "
                             "all be the same length.",
                             str(cm.exception))

        with self.subTest("is_inf too long"):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts,
                                        ends,
                                        is_inf_long,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts, ends, and is_inf must "
                             "all be the same length.",
                             str(cm.exception))

        with self.subTest("all different"):
            with self.assertRaises(SystemExit) as cm:
                ip.likelihood_integrand(u,
                                        starts_long,
                                        ends_short,
                                        is_inf,
                                        alpha,
                                        beta,
                                        psi,
                                        b)
            self.assertEqual("Invalid input: starts, ends, and is_inf must "
                             "all be the same length.",
                             str(cm.exception))

    def test_bad_alpha(self):
        u = 1
        starts = np.array([1.2, 2.1, 1.3, 2.2])
        ends = np.array([1.4, 3, 2, 4])
        is_inf = np.array([True, True, False, True])
        beta = 3
        psi = 0.5
        b = 2
        for bad_alpha in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand(u,
                                            starts,
                                            ends,
                                            is_inf,
                                            bad_alpha,
                                            beta,
                                            psi,
                                            b)
                self.assertEqual("Invalid input: alpha must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_beta(self):
        u = 1
        starts = np.array([1.2, 2.1, 1.3, 2.2])
        ends = np.array([1.4, 3, 2, 4])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        psi = 0.5
        b = 2
        for bad_beta in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(beta=bad_beta):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand(u,
                                            starts,
                                            ends,
                                            is_inf,
                                            alpha,
                                            bad_beta,
                                            psi,
                                            b)
                self.assertEqual("Invalid input: beta must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_psi(self):
        u = 1
        starts = np.array([1.2, 2.1, 1.3, 2.2])
        ends = np.array([1.4, 3, 2, 4])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        beta = 3
        b = 2
        for bad_psi in [[1, 2, 3], False, "hi", -0.5, 0, 1, 4]:
            with self.subTest(psi=bad_psi):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand(u,
                                            starts,
                                            ends,
                                            is_inf,
                                            alpha,
                                            beta,
                                            bad_psi,
                                            b)
                self.assertEqual("Invalid input: psi must be a number in the "
                                 "interval (0,1).",
                                 str(cm.exception))

    def test_bad_b(self):
        u = 1
        starts = np.array([1.2, 2.1, 1.3, 2.2])
        ends = np.array([1.4, 3, 2, 4])
        is_inf = np.array([True, True, False, True])
        alpha = 2
        beta = 3
        psi = 0.5
        for bad_b in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(b=bad_b):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand(u,
                                            starts,
                                            ends,
                                            is_inf,
                                            alpha,
                                            beta,
                                            psi,
                                            bad_b)
                self.assertEqual("Invalid input: b must be a positive "
                                 "number.",
                                 str(cm.exception))


class TestCalcLogLikelihood(unittest.TestCase):

    def test_correct_for_known_case_pos_only(self):
        cases_list = [[0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups = [(g["start_contact"].to_numpy(float),
                   g["end_contact"].to_numpy(float),
                   g["is_inf"].to_numpy(bool))
                  for _, g in df.groupby('index_case_id')]

        alpha = 4
        beta = 2
        psi = 0.7
        b = 2

        log_lik = ip.calc_log_likelihood(groups,
                                         alpha,
                                         beta,
                                         psi,
                                         b)

        self.assertAlmostEqual(log_lik, -3.49779105789)

    def test_correct_for_known_case_all(self):
        cases_list = [[0, 0, 1.3, False],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, False]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups = [(g["start_contact"].to_numpy(float),
                   g["end_contact"].to_numpy(float),
                   g["is_inf"].to_numpy(bool))
                  for _, g in df.groupby('index_case_id')]

        alpha = 3
        beta = 2
        psi = 0.4
        b = 2

        log_lik = ip.calc_log_likelihood(groups,
                                         alpha,
                                         beta,
                                         psi,
                                         b)

        self.assertAlmostEqual(log_lik, -5.67301245468)

    def test_addition_correct(self):
        rng = np.random.default_rng(0)
        cases_list = [[0, 0, 1.2, True],
                      [0, 1, 3.2, False],
                      [0, 3, 5.4, True],
                      [1, 0, 1.2, True],
                      [1, 1, 3.2, False],
                      [1, 3, 5.4, True],
                      [2, 0, 1.2, True],
                      [2, 1, 3.2, False],
                      [2, 3, 5.4, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups_one = [(g["start_contact"].to_numpy(float),
                       g["end_contact"].to_numpy(float),
                       g["is_inf"].to_numpy(bool))
                      for _, g in df.iloc[0:3].groupby('index_case_id')]
        groups_two = [(g["start_contact"].to_numpy(float),
                       g["end_contact"].to_numpy(float),
                       g["is_inf"].to_numpy(bool))
                      for _, g in df.iloc[0:6].groupby('index_case_id')]
        groups_three = [(g["start_contact"].to_numpy(float),
                         g["end_contact"].to_numpy(float),
                         g["is_inf"].to_numpy(bool))
                        for _, g in df.iloc[0:9].groupby('index_case_id')]

        for _ in range(10):
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            one_case = ip.calc_log_likelihood(groups_one,
                                              alpha,
                                              beta,
                                              psi,
                                              b)
            two_cases = ip.calc_log_likelihood(groups_two,
                                               alpha,
                                               beta,
                                               psi,
                                               b)
            three_cases = ip.calc_log_likelihood(groups_three,
                                                 alpha,
                                                 beta,
                                                 psi,
                                                 b)

            self.assertAlmostEqual(three_cases-two_cases, two_cases-one_case)

    def test_early_pos_cases_larger_concentrated_distribution(self):
        rng = np.random.default_rng(0)
        ids = [0, 0, 1, 1, 1, 2, 2, 2]
        is_inf = 8*[True]
        alpha_conc = 1
        beta_conc = 4
        alpha_wide = 7
        beta_wide = 0.5
        psi = 0.4
        b = 2

        for _ in range(5):
            early_starts = rng.uniform(0, 1, 8)
            early_ends = early_starts + 1
            early_contacts = [ids, early_starts, early_ends, is_inf]
            early_df = pd.DataFrame(list(zip(*(early_contacts))),
                                    columns=['index_case_id',
                                             'start_contact',
                                             'end_contact',
                                             'is_inf'])
            early_groups = [(g["start_contact"].to_numpy(float),
                             g["end_contact"].to_numpy(float),
                             g["is_inf"].to_numpy(bool))
                            for _, g in early_df.groupby('index_case_id')]

            log_lik_conc = ip.calc_log_likelihood(early_groups,
                                                  alpha_conc,
                                                  beta_conc,
                                                  psi,
                                                  b)
            log_lik_wide = ip.calc_log_likelihood(early_groups,
                                                  alpha_wide,
                                                  beta_wide,
                                                  psi,
                                                  b)

            self.assertTrue(log_lik_conc > log_lik_wide)

    def test_early_neg_cases_smaller_concentrated_distribution(self):
        rng = np.random.default_rng(0)
        ids = [0, 0, 1, 1, 1, 2, 2, 2]
        is_inf = 8*[False]
        alpha_conc = 1
        beta_conc = 4
        alpha_wide = 7
        beta_wide = 0.5
        psi = 0.6
        b = 2

        for _ in range(5):
            early_starts = rng.uniform(0, 1, 8)
            early_ends = early_starts + 1
            early_contacts = [ids, early_starts, early_ends, is_inf]
            early_df = pd.DataFrame(list(zip(*(early_contacts))),
                                    columns=['index_case_id',
                                             'start_contact',
                                             'end_contact',
                                             'is_inf'])
            early_groups = [(g["start_contact"].to_numpy(float),
                             g["end_contact"].to_numpy(float),
                             g["is_inf"].to_numpy(bool))
                            for _, g in early_df.groupby('index_case_id')]

            log_lik_conc = ip.calc_log_likelihood(early_groups,
                                                  alpha_conc,
                                                  beta_conc,
                                                  psi,
                                                  b)
            log_lik_wide = ip.calc_log_likelihood(early_groups,
                                                  alpha_wide,
                                                  beta_wide,
                                                  psi,
                                                  b)

            self.assertTrue(log_lik_conc < log_lik_wide)

    def test_late_pos_cases_larger_wide_distribution(self):
        rng = np.random.default_rng(0)
        ids = [0, 0, 1, 1, 1, 2, 2, 2]
        is_inf = 8*[True]
        alpha_conc = 1
        beta_conc = 4
        alpha_wide = 7
        beta_wide = 0.5
        psi = 0.4
        b = 2

        for _ in range(5):
            late_starts = rng.uniform(7, 15, 10)
            late_ends = late_starts + 5
            late_contacts = [ids, late_starts, late_ends, is_inf]
            late_df = pd.DataFrame(list(zip(*(late_contacts))),
                                   columns=['index_case_id',
                                            'start_contact',
                                            'end_contact',
                                            'is_inf'])
            late_groups = [(g["start_contact"].to_numpy(float),
                            g["end_contact"].to_numpy(float),
                            g["is_inf"].to_numpy(bool))
                           for _, g in late_df.groupby('index_case_id')]

            log_lik_conc = ip.calc_log_likelihood(late_groups,
                                                  alpha_conc,
                                                  beta_conc,
                                                  psi,
                                                  b)
            log_like_wide = ip.calc_log_likelihood(late_groups,
                                                   alpha_wide,
                                                   beta_wide,
                                                   psi,
                                                   b)

            self.assertTrue(log_lik_conc < log_like_wide)

    def test_late_neg_cases_smaller_wide_distribution(self):
        rng = np.random.default_rng(0)
        ids = [0, 0, 1, 1, 1, 2, 2, 2]
        is_inf = 8*[False]
        alpha_conc = 1
        beta_conc = 4
        alpha_wide = 7
        beta_wide = 0.5
        psi = 0.4
        b = 2

        for _ in range(5):
            late_starts = rng.uniform(7, 15, 10)
            late_ends = late_starts + 5
            late_contacts = [ids, late_starts, late_ends, is_inf]
            late_df = pd.DataFrame(list(zip(*(late_contacts))),
                                   columns=['index_case_id',
                                            'start_contact',
                                            'end_contact',
                                            'is_inf'])
            late_groups = [(g["start_contact"].to_numpy(float),
                            g["end_contact"].to_numpy(float),
                            g["is_inf"].to_numpy(bool))
                           for _, g in late_df.groupby('index_case_id')]

            log_lik_conc = ip.calc_log_likelihood(late_groups,
                                                  alpha_conc,
                                                  beta_conc,
                                                  psi,
                                                  b)
            log_like_wide = ip.calc_log_likelihood(late_groups,
                                                   alpha_wide,
                                                   beta_wide,
                                                   psi,
                                                   b)

            self.assertTrue(log_lik_conc > log_like_wide)

    def test_bad_groups(self):

        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        groups_not_list = 7.9
        with self.subTest(groups=groups_not_list):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_log_likelihood(groups_not_list,
                                       alpha,
                                       beta,
                                       psi,
                                       b)
            self.assertEqual("Invalid input: groups must be a list.",
                             str(cm.exception))

        groups_empty = []
        with self.subTest(groups=groups_empty):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_log_likelihood(groups_empty,
                                       alpha,
                                       beta,
                                       psi,
                                       b)
            self.assertEqual("Invalid input: groups must be nonempty.",
                             str(cm.exception))

        groups_not_tuples = [2, "hi", True]
        with self.subTest(groups=groups_not_tuples):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_log_likelihood(groups_not_tuples,
                                       alpha,
                                       beta,
                                       psi,
                                       b)
            self.assertEqual("Invalid input: each element in groups must be "
                             "a tuple of length three.",
                             str(cm.exception))

        groups_tuples_wrong_length = [(1, 2), (1, 3, 4)]
        with self.subTest(groups=groups_tuples_wrong_length):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_log_likelihood(groups_tuples_wrong_length,
                                       alpha,
                                       beta,
                                       psi,
                                       b)
            self.assertEqual("Invalid input: each element in groups must be "
                             "a tuple of length three.",
                             str(cm.exception))

        groups_tuples_wrong_type = [([1, 2], [2, 3], [True, False])]
        with self.subTest(groups=groups_tuples_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_log_likelihood(groups_tuples_wrong_type,
                                       alpha,
                                       beta,
                                       psi,
                                       b)
            self.assertEqual("Invalid input: starts must be a numpy array.",
                             str(cm.exception))

    def test_bad_alpha(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [0, 1.2, 1.3, True],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups = [(g["start_contact"].to_numpy(float),
                   g["end_contact"].to_numpy(float),
                   g["is_inf"].to_numpy(bool))
                  for _, g in df.groupby('index_case_id')]
        beta = 3
        psi = 0.5
        b = 2
        for bad_alpha in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_log_likelihood(groups,
                                           bad_alpha,
                                           beta,
                                           psi,
                                           b)
                self.assertEqual("Invalid input: alpha must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_beta(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [0, 1.2, 1.3, True],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups = [(g["start_contact"].to_numpy(float),
                   g["end_contact"].to_numpy(float),
                   g["is_inf"].to_numpy(bool))
                  for _, g in df.groupby('index_case_id')]
        alpha = 2
        psi = 0.5
        b = 2
        for bad_beta in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(beta=bad_beta):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_log_likelihood(groups,
                                           alpha,
                                           bad_beta,
                                           psi,
                                           b)
                self.assertEqual("Invalid input: beta must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_psi(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [0, 1.2, 1.3, True],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups = [(g["start_contact"].to_numpy(float),
                   g["end_contact"].to_numpy(float),
                   g["is_inf"].to_numpy(bool))
                  for _, g in df.groupby('index_case_id')]
        alpha = 2
        beta = 3
        b = 2
        for bad_psi in [[1, 2, 3], False, "hi", -0.5, 0, 1, 4]:
            with self.subTest(psi=bad_psi):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_log_likelihood(groups,
                                           alpha,
                                           beta,
                                           bad_psi,
                                           b)
                self.assertEqual("Invalid input: psi must be a number in the "
                                 "interval (0,1).",
                                 str(cm.exception))

    def test_bad_b(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [0, 1.2, 1.3, True],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        groups = [(g["start_contact"].to_numpy(float),
                   g["end_contact"].to_numpy(float),
                   g["is_inf"].to_numpy(bool))
                  for _, g in df.groupby('index_case_id')]
        alpha = 2
        beta = 3
        psi = 0.5
        for bad_b in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(b=bad_b):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_log_likelihood(groups,
                                           alpha,
                                           beta,
                                           psi,
                                           bad_b)
                self.assertEqual("Invalid input: b must be a positive "
                                 "number.",
                                 str(cm.exception))


class TestCalcPostDistPosCases(unittest.TestCase):

    def test_sum_is_one(self):
        rng = np.random.default_rng(0)
        cases_list = [[0, 0, 1.3, False],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, False]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        for _ in range(20):
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            b = rng.uniform(0.5, 3)
            n_psi = int(rng.integers(2, 20))

            _, post = ip.calc_post_dist_pos_cases(df, alpha, beta, b, n_psi)

            self.assertAlmostEqual(sum(post), 1)

    def test_correct_number_of_psi(self):
        rng = np.random.default_rng(0)
        cases_list = [[0, 0, 1.3, False],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, False]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        for _ in range(20):
            alph = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            b = rng.uniform(0.5, 3)
            n_psi = int(rng.integers(2, 20))

            t_psi, post = ip.calc_post_dist_pos_cases(df, alph, beta, b, n_psi)

            self.assertEqual(len(t_psi), n_psi)
            self.assertEqual(len(post), n_psi)

    def test_no_pos_contacts_one_index(self):
        rng = np.random.default_rng(0)
        cases_list_no_pos = [[0, 1.2, 1.3, False],
                             [0, 3.2, 4.2, False],
                             [1, 3.1, 5.2, True],
                             [1, 3.2, 3.9, False],
                             [1, 4.1, 5.7, True]]
        df_no_pos = pd.DataFrame(cases_list_no_pos,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact",
                                          "is_inf"])
        cases_list = [[1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        for _ in range(10):
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            b = rng.uniform(0.5, 3)
            n_psi = int(rng.integers(2, 20))
            _, post_no_pos = ip.calc_post_dist_pos_cases(df_no_pos,
                                                         alpha,
                                                         beta,
                                                         b,
                                                         n_psi)
            _, post = ip.calc_post_dist_pos_cases(df,
                                                  alpha,
                                                  beta,
                                                  b,
                                                  n_psi)
            self.assertTrue(np.array_equal(post_no_pos, post))

    def test_same_for_diff_neg_contacts(self):
        rng = np.random.default_rng(0)
        cases_list_1 = [[0, 1.2, 1.3, False],
                        [0, 3.2, 4.2, False],
                        [1, 3.1, 5.2, True],
                        [1, 3.2, 3.9, False],
                        [1, 4.1, 5.7, True]]
        df_1 = pd.DataFrame(cases_list_1,
                            columns=["index_case_id",
                                     "start_contact",
                                     "end_contact",
                                     "is_inf"])
        cases_list_2 = [[0, 1.7, 1.9, False],
                        [0, 0.8, 4.1, False],
                        [1, 3.1, 5.2, True],
                        [1, 2.1, 3.7, False],
                        [1, 4.1, 5.7, True]]
        df_2 = pd.DataFrame(cases_list_2,
                            columns=["index_case_id",
                                     "start_contact",
                                     "end_contact",
                                     "is_inf"])

        for _ in range(10):
            alph = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            b = rng.uniform(0.5, 3)
            n_psi = int(rng.integers(2, 20))
            _, post_1 = ip.calc_post_dist_pos_cases(df_1, alph, beta, b, n_psi)
            _, post_2 = ip.calc_post_dist_pos_cases(df_2, alph, beta, b, n_psi)

            self.assertTrue(np.array_equal(post_1, post_2))

    def test_smaller_when_narrower_contacts(self):
        rng = np.random.default_rng(0)
        n_psi = 8
        narrow_cases_list = [[0, 0.22, 0.27, True],
                             [0, 0.21, 0.31, True],
                             [1, 0.52, 0.61, True],
                             [1, 0.57, 0.63, True],
                             [2, 1.59, 1.62, True],
                             [2, 1.58, 1.61, True]]
        narrow_df = pd.DataFrame(narrow_cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact",
                                          "is_inf"])
        wide_cases_list = [[0, 0, 2, True],
                           [0, 0, 3, True],
                           [1, 0, 3, True],
                           [1, 0, 4, True],
                           [2, 0, 4, True],
                           [2, 0, 5, True]]
        wide_df = pd.DataFrame(wide_cases_list,
                               columns=["index_case_id",
                                        "start_contact",
                                        "end_contact",
                                        "is_inf"])

        for _ in range(20):
            alpha = rng.uniform(0.5, 1.5)
            beta = rng.uniform(1.5, 2.5)
            b = rng.uniform(0.5, 3)

            _, narrow_post = ip.calc_post_dist_pos_cases(narrow_df,
                                                         alpha,
                                                         beta,
                                                         b,
                                                         n_psi)
            _, wide_post = ip.calc_post_dist_pos_cases(wide_df,
                                                       alpha,
                                                       beta,
                                                       b,
                                                       n_psi)

            narrow_max_index = np.argmax(narrow_post)
            wide_max_index = np.argmax(wide_post)

            if narrow_max_index == wide_max_index:
                self.assertTrue(np.max(narrow_post) >= np.max(wide_post))
            else:
                self.assertTrue(narrow_max_index < wide_max_index)

    def test_bad_df(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]

        alpha = 2
        beta = 3
        b = 2
        n_psi = 5

        with self.subTest("not data frame"):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases([1, 2, 3],
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: df must be a data frame.",
                             str(cm.exception))

        with self.subTest("no id column"):
            df_no_id = pd.DataFrame(cases_list,
                                    columns=["hi",
                                             "start_contact",
                                             "end_contact",
                                             "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_no_id,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'index_case_id'",
                             str(cm.exception))

        with self.subTest("no start column"):
            df_no_start = pd.DataFrame(cases_list,
                                       columns=["index_case_id",
                                                "hi",
                                                "end_contact",
                                                "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_no_start,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'start_contact'",
                             str(cm.exception))

        with self.subTest("no end column"):
            df_no_end = pd.DataFrame(cases_list,
                                     columns=["index_case_id",
                                              "start_contact",
                                              "hi",
                                              "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_no_end,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'end_contact'",
                             str(cm.exception))

        with self.subTest("no is_inf column"):
            df_no_inf = pd.DataFrame(cases_list,
                                     columns=["index_case_id",
                                              "start_contact",
                                              "end_contact",
                                              "hi"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_no_inf,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'is_inf'",
                             str(cm.exception))

        with self.subTest("bad is_inf column"):
            cases_list = [[0, 0, 1.3, "hi"]]
            df_bad_inf = pd.DataFrame(cases_list,
                                      columns=["index_case_id",
                                               "start_contact",
                                               "end_contact",
                                               "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_bad_inf,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: 'is_inf' column must contain "
                             "booleans",
                             str(cm.exception))

        with self.subTest("bad start column"):
            cases_list = [[0, "hi", 1.3, True]]
            df_bad_start = pd.DataFrame(cases_list,
                                        columns=["index_case_id",
                                                 "start_contact",
                                                 "end_contact",
                                                 "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_bad_start,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: 'start_contact' column must "
                             "contain floats or ints",
                             str(cm.exception))

        with self.subTest("bad end column"):
            cases_list = [[0, 0, "hi", True]]
            df_bad_end = pd.DataFrame(cases_list,
                                      columns=["index_case_id",
                                               "start_contact",
                                               "end_contact",
                                               "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_bad_end,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Invalid input: 'end_contact' column must "
                             "contain floats or ints",
                             str(cm.exception))

        with self.subTest("no pos cases"):
            cases_list = [[0, 0, 3, False],
                          [1, 1.1, 4, False],
                          [1, 2, 3, False]]
            df_no_pos = pd.DataFrame(cases_list,
                                     columns=["index_case_id",
                                              "start_contact",
                                              "end_contact",
                                              "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_pos_cases(df_no_pos,
                                            alpha,
                                            beta,
                                            b,
                                            n_psi)
            self.assertEqual("Cannot calculate likelihood because df has no "
                             "positive cases.",
                             str(cm.exception))

    def test_bad_alpha(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        beta = 3
        b = 2
        n_psi = 5
        for bad_alpha in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_pos_cases(df, bad_alpha, beta, b, n_psi)
                self.assertEqual("Invalid input: alpha must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_beta(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        b = 2
        n_psi = 5
        for bad_beta in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(beta=bad_beta):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_pos_cases(df, alpha, bad_beta, b, n_psi)
                self.assertEqual("Invalid input: beta must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_b(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        beta = 3
        n_psi = 5
        for bad_b in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(b=bad_b):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_pos_cases(df, alpha, beta, bad_b, n_psi)
                self.assertEqual("Invalid input: b must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_num_psi(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        beta = 3
        b = 2
        for bad_n_psi in [[1, 2, 3], False, 2.5, "hi", -0.5, 0]:
            with self.subTest(n_psi=bad_n_psi):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_pos_cases(df, alpha, beta, b, bad_n_psi)
                self.assertEqual("Invalid input: num_psi must be a positive "
                                 "integer.",
                                 str(cm.exception))

    def test_bad_to_print(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        beta = 3
        b = 2
        n_psi = 5
        for bad_to_print in [[1, 2, 3], 3, 2.5, "hi", -0.5, 0]:
            with self.subTest(to_print=bad_to_print):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_pos_cases(df,
                                                alpha,
                                                beta,
                                                b,
                                                n_psi,
                                                to_print=bad_to_print)
                self.assertEqual("Invalid input: to_print must be a boolean.",
                                 str(cm.exception))


class TestCalcPostDistAll(unittest.TestCase):

    def test_sum_is_one(self):
        rng = np.random.default_rng(0)
        cases_list = [[0, 0, 1.3, False],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, False]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        for _ in range(20):
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            b = rng.uniform(0.5, 3)
            n_psi = int(rng.integers(2, 20))

            _, post = ip.calc_post_dist_all(df, alpha, beta, b, n_psi)

            self.assertAlmostEqual(sum(post), 1)

    def test_correct_number_of_psi(self):
        rng = np.random.default_rng(0)
        cases_list = [[0, 0, 1.3, False],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, False]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        for _ in range(20):
            alph = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            b = rng.uniform(0.5, 3)
            n_psi = int(rng.integers(2, 20))

            t_psi, post = ip.calc_post_dist_all(df, alph, beta, b, n_psi)

            self.assertEqual(len(t_psi), n_psi)
            self.assertEqual(len(post), n_psi)

    def test_smaller_when_narrower_contacts(self):
        rng = np.random.default_rng(0)
        n_psi = 8
        narrow_cases_list = [[0, 0.24, 0.27, True],
                             [0, 0.3, 0.9, False],
                             [0, 0.9, 1.9, False],
                             [0, 1.7, 2.9, False],
                             [1, 0, 0.5, False],
                             [1, 0.57, 0.61, True],
                             [1, 0.8, 1.6, False],
                             [1, 1.2, 2.4, False],
                             [2, 0, 0.9, False],
                             [2, 0.5, 1.4, False],
                             [2, 0.8, 1.5, False],
                             [2, 1.58, 1.61, True]]
        narrow_df = pd.DataFrame(narrow_cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact",
                                          "is_inf"])
        wide_cases_list = [[0, 0, 5, True],
                           [0, 0, 4, True],
                           [0, 4, 7, False],
                           [0, 5, 8, False],
                           [1, 0, 3, True],
                           [1, 0, 5, True],
                           [1, 4, 8, False],
                           [1, 5, 9, False],
                           [2, 0, 5, True],
                           [2, 0, 4, False],
                           [2, 5, 9, False],
                           [2, 4, 5, False]]
        wide_df = pd.DataFrame(wide_cases_list,
                               columns=["index_case_id",
                                        "start_contact",
                                        "end_contact",
                                        "is_inf"])

        for _ in range(10):
            alpha = rng.uniform(0.7, 1.3)
            beta = rng.uniform(1.7, 2.3)
            b = rng.uniform(4, 5)

            _, narrow_post = ip.calc_post_dist_all(narrow_df,
                                                   alpha,
                                                   beta,
                                                   b,
                                                   n_psi)
            _, wide_post = ip.calc_post_dist_all(wide_df,
                                                 alpha,
                                                 beta,
                                                 b,
                                                 n_psi)

            narrow_max_index = np.argmax(narrow_post)
            wide_max_index = np.argmax(wide_post)

            if narrow_max_index == wide_max_index:
                self.assertTrue(np.max(narrow_post) >= np.max(wide_post))
            else:
                self.assertTrue(narrow_max_index < wide_max_index)

    def test_bad_df(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]

        alpha = 2
        beta = 3
        b = 2
        n_psi = 5

        with self.subTest("not data frame"):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all([1, 2, 3],
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: df must be a data frame.",
                             str(cm.exception))

        with self.subTest("no id column"):
            df_no_id = pd.DataFrame(cases_list,
                                    columns=["hi",
                                             "start_contact",
                                             "end_contact",
                                             "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_no_id,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'index_case_id'",
                             str(cm.exception))

        with self.subTest("no start column"):
            df_no_start = pd.DataFrame(cases_list,
                                       columns=["index_case_id",
                                                "hi",
                                                "end_contact",
                                                "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_no_start,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'start_contact'",
                             str(cm.exception))

        with self.subTest("no end column"):
            df_no_end = pd.DataFrame(cases_list,
                                     columns=["index_case_id",
                                              "start_contact",
                                              "hi",
                                              "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_no_end,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'end_contact'",
                             str(cm.exception))

        with self.subTest("no is_inf column"):
            df_no_inf = pd.DataFrame(cases_list,
                                     columns=["index_case_id",
                                              "start_contact",
                                              "end_contact",
                                              "hi"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_no_inf,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: df must contain column "
                             "'is_inf'",
                             str(cm.exception))

        with self.subTest("bad is_inf column"):
            cases_list = [[0, 0, 1.3, "hi"]]
            df_bad_inf = pd.DataFrame(cases_list,
                                      columns=["index_case_id",
                                               "start_contact",
                                               "end_contact",
                                               "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_bad_inf,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: 'is_inf' column must contain "
                             "booleans",
                             str(cm.exception))

        with self.subTest("bad start column"):
            cases_list = [[0, "hi", 1.3, True]]
            df_bad_start = pd.DataFrame(cases_list,
                                        columns=["index_case_id",
                                                 "start_contact",
                                                 "end_contact",
                                                 "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_bad_start,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: 'start_contact' column must "
                             "contain floats or ints",
                             str(cm.exception))

        with self.subTest("bad end column"):
            cases_list = [[0, 0, "hi", True]]
            df_bad_end = pd.DataFrame(cases_list,
                                      columns=["index_case_id",
                                               "start_contact",
                                               "end_contact",
                                               "is_inf"])
            with self.assertRaises(SystemExit) as cm:
                ip.calc_post_dist_all(df_bad_end,
                                      alpha,
                                      beta,
                                      b,
                                      n_psi)
            self.assertEqual("Invalid input: 'end_contact' column must "
                             "contain floats or ints",
                             str(cm.exception))

    def test_bad_alpha(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        beta = 3
        b = 2
        n_psi = 5
        for bad_alpha in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_all(df, bad_alpha, beta, b, n_psi)
                self.assertEqual("Invalid input: alpha must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_beta(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        b = 2
        n_psi = 5
        for bad_beta in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(beta=bad_beta):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_all(df, alpha, bad_beta, b, n_psi)
                self.assertEqual("Invalid input: beta must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_b(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        beta = 3
        n_psi = 5
        for bad_b in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(b=bad_b):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_all(df, alpha, beta, bad_b, n_psi)
                self.assertEqual("Invalid input: b must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_num_psi(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        beta = 3
        b = 2
        for bad_n_psi in [[1, 2, 3], False, 2.5, "hi", -0.5, 0]:
            with self.subTest(n_psi=bad_n_psi):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_all(df, alpha, beta, b, bad_n_psi)
                self.assertEqual("Invalid input: num_psi must be a positive "
                                 "integer.",
                                 str(cm.exception))

    def test_bad_to_print(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [1, 3.1, 5.2, True],
                      [1, 4.1, 5.7, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])
        alpha = 2
        beta = 3
        b = 2
        n_psi = 5
        for bad_to_print in [[1, 2, 3], 3, 2.5, "hi", -0.5, 0]:
            with self.subTest(to_print=bad_to_print):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_post_dist_all(df,
                                          alpha,
                                          beta,
                                          b,
                                          n_psi,
                                          to_print=bad_to_print)
                self.assertEqual("Invalid input: to_print must be a boolean.",
                                 str(cm.exception))


class TestCalcPsiEst(unittest.TestCase):

    def test_correct_for_simple_case(self):
        test_psi = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        post = np.array([0, 0.04, 0.05, 0.15, 0.16, 0.2, 0.2, 0.15, 0.05])

        expected = 0.588
        psi_est = ip.calc_psi_est(test_psi, post)

        self.assertAlmostEqual(expected, psi_est)

    def test_result_is_in_correct_range(self):
        rng = np.random.default_rng(0)

        for _ in range(50):
            n = rng.integers(5, 20)
            test_psi = np.linspace(0.01, 0.99, n)
            post = rng.random(n)
            post = post/sum(post)
            psi_est = ip.calc_psi_est(test_psi, post)
            self.assertTrue(0 <= psi_est)
            self.assertTrue(1 >= psi_est)

    def test_bad_test_psi(self):
        post = np.array([0, 0.04, 0.05, 0.15, 0.16, 0.2, 0.2, 0.15, 0.05])

        psi_not_array = [1, 2, 3]
        with self.subTest(test_psi=psi_not_array):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(psi_not_array, post)
            self.assertEqual("Invalid input: test_psi must be a numpy array.",
                             str(cm.exception))

        psi_not_1d = np.array([[1, 2], [3, 4]])
        with self.subTest(test_psi=psi_not_1d):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(psi_not_1d, post)
            self.assertEqual("Invalid input: test_psi must be one "
                             "dimensional.",
                             str(cm.exception))

        psi_empty = np.array([])
        with self.subTest(test_psi=psi_empty):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(psi_empty, post)
            self.assertEqual("Invalid input: test_psi must be nonempty.",
                             str(cm.exception))

        psi_wrong_type = np.array(["hi", "bye"])
        with self.subTest(test_psi=psi_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(psi_wrong_type, post)
            self.assertEqual("Invalid input: test_psi must contain floats "
                             "or ints.",
                             str(cm.exception))

    def test_bad_posterior(self):
        test_psi = np.array([0.1, 0.5, 0.9])

        post_not_array = [1, 2, 3]
        with self.subTest(post=post_not_array):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(test_psi, post_not_array)
            self.assertEqual("Invalid input: posterior must be a numpy array.",
                             str(cm.exception))

        post_not_1d = np.array([[1, 2], [3, 4]])
        with self.subTest(post=post_not_1d):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(test_psi, post_not_1d)
            self.assertEqual("Invalid input: posterior must be one "
                             "dimensional.",
                             str(cm.exception))

        post_empty = np.array([])
        with self.subTest(post=post_empty):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(test_psi, post_empty)
            self.assertEqual("Invalid input: posterior must be nonempty.",
                             str(cm.exception))

        post_wrong_type = np.array(["hi", "bye"])
        with self.subTest(post=post_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_psi_est(test_psi, post_wrong_type)
            self.assertEqual("Invalid input: posterior must contain floats "
                             "or ints.",
                             str(cm.exception))

    def test_different_lengths(self):
        test_psi = np.array([0.1, 0.5, 0.9])
        post = np.array([0, 0.04, 0.05, 0.15, 0.16, 0.2, 0.2, 0.15, 0.05])
        with self.assertRaises(SystemExit) as cm:
            ip.calc_psi_est(test_psi, post)
        self.assertEqual("Invalid input: test_psi and posterior must be the "
                         "same length.",
                         str(cm.exception))


if __name__ == "__main__":
    unittest.main()
