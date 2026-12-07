import sys
import unittest
import pandas as pd
import numpy as np
from scipy import stats
sys.path.append("src")  # noqa
import infer_parameters as ip

# TODO: add test for no positive contacts


class TestLikelihoodIntegrand(unittest.TestCase):
    # TODO: add tests for neg contacts too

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
        # TODO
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

# TODO: fix inputs for remaining tests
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


class TestCalcLikelihoodPosCases(unittest.TestCase):

    def test_equal_when_diff_false_cases(self):
        rng = np.random.default_rng(0)
        cases_list_1 = [[0, 0, 1.3, True],
                        [0, 2.1, 3.3, False],
                        [0, 1.2, 1.3, True],
                        [0, 3.2, 4.2, True],
                        [1, 3.1, 5.2, True],
                        [1, 3.2, 3.9, False],
                        [1, 4.1, 5.7, True]]
        cases_list_2 = [[0, 0, 1.3, True],
                        [0, 2.5, 3.9, False],
                        [0, 1.2, 1.3, True],
                        [0, 3.2, 4.2, True],
                        [1, 3.1, 5.2, True],
                        [1, 1.1, 40, False],
                        [1, 4.1, 5.7, True]]
        df_1 = pd.DataFrame(cases_list_1,
                            columns=["index_case_id",
                                     "start_contact",
                                     "end_contact",
                                     "is_inf"])
        df_2 = pd.DataFrame(cases_list_2,
                            columns=["index_case_id",
                                     "start_contact",
                                     "end_contact",
                                     "is_inf"])

        for _ in range(10):
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            likelihood_1 = ip.calc_likelihood_pos_cases(df_1,
                                                        alpha,
                                                        beta,
                                                        psi,
                                                        b)
            likelihood_2 = ip.calc_likelihood_pos_cases(df_2,
                                                        alpha,
                                                        beta,
                                                        psi,
                                                        b)
            self.assertAlmostEqual(likelihood_1, likelihood_2)

    def test_no_pos_cases_one_index(self):
        rng = np.random.default_rng(0)
        cases_list_no_pos_cases = [[0, 1.2, 1.3, False],
                                   [0, 3.2, 4.2, False],
                                   [1, 3.1, 5.2, True],
                                   [1, 3.2, 3.9, False],
                                   [1, 4.1, 5.7, True]]
        df_no_pos_cases = pd.DataFrame(cases_list_no_pos_cases,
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
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)
            likelihood_no_pos = ip.calc_likelihood_pos_cases(df_no_pos_cases,
                                                             alpha,
                                                             beta,
                                                             psi,
                                                             b)
            likelihood = ip.calc_likelihood_pos_cases(df,
                                                      alpha,
                                                      beta,
                                                      psi,
                                                      b)
            self.assertAlmostEqual(likelihood_no_pos, likelihood)

    def test_no_pos_cases(self):
        cases_list_all_false = [[0, 1.2, 1.3, False],
                                [0, 3.2, 4.2, False],
                                [1, 3.1, 5.2, False],
                                [1, 3.2, 3.9, False],
                                [1, 4.1, 5.7, False]]
        df_all_false = pd.DataFrame(cases_list_all_false,
                                    columns=["index_case_id",
                                             "start_contact",
                                             "end_contact",
                                             "is_inf"])
        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        with self.assertRaises(SystemExit) as cm:
            ip.calc_likelihood_pos_cases(df_all_false,
                                         alpha,
                                         beta,
                                         psi,
                                         b)
        self.assertEqual("Cannot perform likelihood calculation because df "
                         "contains no positive cases.",
                         str(cm.exception))

    def test_correct_for_known_case(self):
        cases_list = [[0, 0, 1.3, False],
                      [0, 1.2, 1.3, False],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, False]]

        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        alpha = 4
        beta = 2
        psi = 0.7
        b = 2

        likelihood = ip.calc_likelihood_pos_cases(df,
                                                  alpha,
                                                  beta,
                                                  psi,
                                                  b)

        self.assertAlmostEqual(likelihood, 0.0302641614214)

    def test_multiplication_correct(self):
        rng = np.random.default_rng(0)
        cases_list = [[0, 0, 1.2, True],
                      [0, 1, 3.2, False],
                      [0, 3, 5.4, True],
                      [1, 0, 1.2, True],
                      [1, 2, 3.1, False],
                      [1, 3, 5.4, True],
                      [2, 0, 1.2, True],
                      [2, 0, 3.2, False],
                      [2, 3, 5.4, True]]
        df = pd.DataFrame(cases_list,
                          columns=["index_case_id",
                                   "start_contact",
                                   "end_contact",
                                   "is_inf"])

        for _ in range(10):
            alpha = rng.uniform(1, 5)
            beta = rng.uniform(1, 5)
            psi = rng.uniform(0.01, 0.99)
            b = rng.uniform(0.5, 3)

            one_case = ip.calc_likelihood_pos_cases(df.iloc[0:3],
                                                    alpha,
                                                    beta,
                                                    psi,
                                                    b)
            two_cases = ip.calc_likelihood_pos_cases(df.iloc[0:6],
                                                     alpha,
                                                     beta,
                                                     psi,
                                                     b)
            three_cases = ip.calc_likelihood_pos_cases(df.iloc[0:9],
                                                       alpha,
                                                       beta,
                                                       psi,
                                                       b)

            self.assertAlmostEqual(three_cases/two_cases, two_cases/one_case)

    def test_early_cases_larger_concentrated_distribution(self):
        rng = np.random.default_rng(0)
        ids = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
        is_inf = [True, False, True, True, True, False, True, True, True, True]
        alpha_conc = 1
        beta_conc = 4
        alpha_wide = 7
        beta_wide = 0.5
        psi = 0.4
        b = 2

        for _ in range(5):
            early_starts = rng.uniform(0, 1, 10)
            early_ends = early_starts + 1
            early_contacts = [ids, early_starts, early_ends, is_inf]
            early_df = pd.DataFrame(list(zip(*(early_contacts))),
                                    columns=['index_case_id',
                                             'start_contact',
                                             'end_contact',
                                             'is_inf'])

            likelihood_conc = ip.calc_likelihood_pos_cases(early_df,
                                                           alpha_conc,
                                                           beta_conc,
                                                           psi,
                                                           b)
            likelihood_wide = ip.calc_likelihood_pos_cases(early_df,
                                                           alpha_wide,
                                                           beta_wide,
                                                           psi,
                                                           b)

            self.assertTrue(likelihood_conc > likelihood_wide)

    def test_late_cases_larger_wide_distribution(self):
        rng = np.random.default_rng(0)
        ids = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
        is_inf = [True, False, True, True, True, False, True, True, True, True]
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

            likelihood_conc = ip.calc_likelihood_pos_cases(late_df,
                                                           alpha_conc,
                                                           beta_conc,
                                                           psi,
                                                           b)
            likelihood_wide = ip.calc_likelihood_pos_cases(late_df,
                                                           alpha_wide,
                                                           beta_wide,
                                                           psi,
                                                           b)

            self.assertTrue(likelihood_conc < likelihood_wide)

    def test_bad_df(self):
        cases_list = [[0, 0, 1.3, True],
                      [0, 2.1, 3.3, False],
                      [0, 1.2, 1.3, True],
                      [0, 3.2, 4.2, True],
                      [1, 3.1, 5.2, True],
                      [1, 3.2, 3.9, False],
                      [1, 4.1, 5.7, True]]
        df_no_id = pd.DataFrame(cases_list,
                                columns=["hi",
                                         "start_contact",
                                         "end_contact",
                                         "is_inf"])
        df_no_start = pd.DataFrame(cases_list,
                                   columns=["index_case_id",
                                            "hi",
                                            "end_contact",
                                            "is_inf"])
        df_no_end = pd.DataFrame(cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "hi",
                                          "is_inf"])
        df_no_inf = pd.DataFrame(cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact",
                                          "hi"])
        df_inf_wrong_type = pd.DataFrame(cases_list,
                                         columns=["index_case_id",
                                                  "start_contact",
                                                  "is_inf",
                                                  "end_contact"])

        cases_list_start_wrong_type = [[0, [0, 1], 1.3, True],
                                       [0, 2.1, 3.3, False]]
        df_start_wrong_type = pd.DataFrame(cases_list_start_wrong_type,
                                           columns=["index_case_id",
                                                    "start_contact",
                                                    "end_contact",
                                                    "is_inf"])
        cases_list_end_wrong_type = [[0, 0, 1.3, True],
                                     [0, 2.1, [0, 1], False]]
        df_end_wrong_type = pd.DataFrame(cases_list_end_wrong_type,
                                         columns=["index_case_id",
                                                  "start_contact",
                                                  "end_contact",
                                                  "is_inf"])

        alpha = 2
        beta = 3
        psi = 0.5
        b = 2

        with self.subTest(df=[1, 2, 3]):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases([1, 2, 3],
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: df must be a data frame.",
                             str(cm.exception))

        with self.subTest(df=df_no_id):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_no_id,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: df must contain column "
                             "'index_case_id'",
                             str(cm.exception))

        with self.subTest(df=df_no_start):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_no_start,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: df must contain column "
                             "'start_contact'",
                             str(cm.exception))

        with self.subTest(df=df_no_end):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_no_end,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: df must contain column "
                             "'end_contact'",
                             str(cm.exception))

        with self.subTest(df=df_no_inf):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_no_inf,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: df must contain column 'is_inf'",
                             str(cm.exception))

        with self.subTest(df=df_inf_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_inf_wrong_type,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: 'is_inf' column must contain "
                             "booleans",
                             str(cm.exception))

        with self.subTest(df=df_start_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_start_wrong_type,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: 'start_contact' column must "
                             "contain floats or ints",
                             str(cm.exception))

        with self.subTest(df=df_end_wrong_type):
            with self.assertRaises(SystemExit) as cm:
                ip.calc_likelihood_pos_cases(df_end_wrong_type,
                                             alpha,
                                             beta,
                                             psi,
                                             b)
            self.assertEqual("Invalid input: 'end_contact' column must "
                             "contain floats or ints",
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
        beta = 3
        psi = 0.5
        b = 2
        for bad_alpha in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_likelihood_pos_cases(df,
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
        alpha = 2
        psi = 0.5
        b = 2
        for bad_beta in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(beta=bad_beta):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_likelihood_pos_cases(df,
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
        alpha = 2
        beta = 3
        b = 2
        for bad_psi in [[1, 2, 3], False, "hi", -0.5, 0, 1, 4]:
            with self.subTest(psi=bad_psi):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_likelihood_pos_cases(df,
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
        alpha = 2
        beta = 3
        psi = 0.5
        for bad_b in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(b=bad_b):
                with self.assertRaises(SystemExit) as cm:
                    ip.calc_likelihood_pos_cases(df,
                                                 alpha,
                                                 beta,
                                                 psi,
                                                 bad_b)
                self.assertEqual("Invalid input: b must be a positive "
                                 "number.",
                                 str(cm.exception))

# TODO: test likelihood_integrand_all
# TODO: test calc_likelihood_all
# TODO: test calc_posterior_dist_pos_cases
# TODO: test calc_posterior_dist_all
# TODO: test calc_psi_est


if __name__ == "__main__":
    unittest.main()
