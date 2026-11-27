import sys
import unittest
import pandas as pd
sys.path.append("src")  # noqa
import infer_parameters as ip


class TestLikelihoodIntegrandPosCases(unittest.TestCase):

    def test_bad_u(self):
        pos_cases_list = [[0, 0, 1.3],
                          [0, 2.1, 3.3],
                          [1, 1.2, 1.3],
                          [1, 3.2, 4.2]]
        pos_cases = pd.DataFrame(pos_cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact"])
        alpha = 2
        beta = 3
        psi = 0.5
        for bad_u in [[1, 2, 3], False, "hi"]:
            with self.subTest(u=bad_u):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand_pos_cases(bad_u,
                                                      pos_cases,
                                                      alpha,
                                                      beta,
                                                      psi)
                self.assertEqual("Invalid input: u must be a float.",
                                 str(cm.exception))

    def test_bad_pos_cases(self):
        pos_cases_list = [[0, 0, 1.3],
                          [0, 2.1, 3.3],
                          [1, 1.2, 1.3],
                          [1, 3.2, 4.2]]
        pos_cases_no_start = pd.DataFrame(pos_cases_list,
                                          columns=["index_case_id",
                                                   "hi",
                                                   "end_contact"])
        pos_cases_no_end = pd.DataFrame(pos_cases_list,
                                        columns=["index_case_id",
                                                 "start_contact",
                                                 "hi"])

        u = 1
        alpha = 2
        beta = 3
        psi = 0.5

        with self.assertRaises(SystemExit) as cm:
            ip.likelihood_integrand_pos_cases(u,
                                              [1, 2, 3],
                                              alpha,
                                              beta,
                                              psi)
        self.assertEqual("Invalid input: pos_cases must be a data frame.",
                         str(cm.exception))
        
        with self.assertRaises(SystemExit) as cm:
            ip.likelihood_integrand_pos_cases(u,
                                              pos_cases_no_start,
                                              alpha,
                                              beta,
                                              psi)
        self.assertEqual("Invalid input: pos_cases must contain column "
                         "'start_contact'",
                         str(cm.exception))

        with self.assertRaises(SystemExit) as cm:
            ip.likelihood_integrand_pos_cases(u,
                                              pos_cases_no_end,
                                              alpha,
                                              beta,
                                              psi)
        self.assertEqual("Invalid input: pos_cases must contain column "
                         "'end_contact'",
                         str(cm.exception))


    def test_bad_alpha(self):
        pos_cases_list = [[0, 0, 1.3],
                          [0, 2.1, 3.3],
                          [1, 1.2, 1.3],
                          [1, 3.2, 4.2]]
        pos_cases = pd.DataFrame(pos_cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact"])
        u = 1
        beta = 3
        psi = 0.5
        for bad_alpha in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand_pos_cases(u,
                                                      pos_cases,
                                                      bad_alpha,
                                                      beta,
                                                      psi)
                self.assertEqual("Invalid input: alpha must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_beta(self):
        pos_cases_list = [[0, 0, 1.3],
                          [0, 2.1, 3.3],
                          [1, 1.2, 1.3],
                          [1, 3.2, 4.2]]
        pos_cases = pd.DataFrame(pos_cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact"])
        u = 1
        alpha = 2
        psi = 0.5
        for bad_beta in [[1, 2, 3], False, "hi", -0.5, 0]:
            with self.subTest(beta=bad_beta):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand_pos_cases(u,
                                                      pos_cases,
                                                      alpha,
                                                      bad_beta,
                                                      psi)
                self.assertEqual("Invalid input: beta must be a positive "
                                 "number.",
                                 str(cm.exception))

    def test_bad_psi(self):
        pos_cases_list = [[0, 0, 1.3],
                          [0, 2.1, 3.3],
                          [1, 1.2, 1.3],
                          [1, 3.2, 4.2]]
        pos_cases = pd.DataFrame(pos_cases_list,
                                 columns=["index_case_id",
                                          "start_contact",
                                          "end_contact"])
        u = 1
        alpha = 2
        beta = 3
        for bad_psi in [[1, 2, 3], False, "hi", -0.5, 0, 1, 4]:
            with self.subTest(psi=bad_psi):
                with self.assertRaises(SystemExit) as cm:
                    ip.likelihood_integrand_pos_cases(u,
                                                      pos_cases,
                                                      alpha,
                                                      beta,
                                                      bad_psi)
                self.assertEqual("Invalid input: psi must be a number in the "
                                 "interval (0,1).",
                                 str(cm.exception))


if __name__ == "__main__":
    unittest.main()
