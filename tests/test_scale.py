import unittest

from modelarena.metrics import paired_bootstrap_ci, paired_randomization_pvalue


class ScaleTests(unittest.TestCase):
    def test_small_units_do_not_turn_all_draws_into_ties(self):
        for clusters in (None, list("aabbccddeeff")):
            def prob(size):
                return paired_randomization_pvalue(
                    [size] * 12, [0] * 12, cluster_ids=clusters, seed=27
                )

            reference = prob(1)
            self.assertLess(reference, 0.05)
            for size in (1e-15, 1e-26, -1e-18):
                self.assertEqual(prob(size), reference)

    def test_cancelled_pairs(self):
        self.assertEqual(paired_randomization_pvalue([1e-18, -1e-18], [0, 0]), 1)

    def test_invalid_resamples_are_never_an_interval_or_p_value(self):
        for fn in (paired_bootstrap_ci, paired_randomization_pvalue):
            for n in (0, -1, 1.5, True):
                with self.subTest(fn=fn.__name__, n=n), self.assertRaises(ValueError):
                    fn([0], [0], n_resamples=n)

    def test_invalid_alpha(self):
        for alpha in (0, 1, float("nan"), -0.05):
            with self.assertRaises(ValueError):
                paired_bootstrap_ci([1], [0], alpha=alpha)
