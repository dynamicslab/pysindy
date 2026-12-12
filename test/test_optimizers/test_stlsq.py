import numpy as np
import pytest

from pysindy.optimizers import STLSQ


@pytest.mark.parametrize(
    ("normalize_columns", "sparse_ind"),
    [(False, None), (True, None), (False, [1])],
)
def test_unbiased_coefficients_in_history(normalize_columns, sparse_ind):
    x = np.array([[2.0, 0.0], [0.0, 4.0]])
    y = 2.0 * x[:, 0] + 3.0 * x[:, 1]
    options = dict(
        alpha=1.0, normalize_columns=normalize_columns, sparse_ind=sparse_ind
    )
    biased = STLSQ(unbias=False, **options).fit(x, y)
    unbiased = STLSQ(unbias=True, **options).fit(x, y)

    np.testing.assert_allclose(unbiased.history_[-1], [[2.0, 3.0]])
    np.testing.assert_allclose(unbiased.history_[:-1], biased.history_)
