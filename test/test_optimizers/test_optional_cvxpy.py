"""ConstrainedSR3 supports equality constraints without the optional CVXPY extra."""
import subprocess
import sys
from textwrap import dedent


def test_constrained_sr3_without_cvxpy():
    # A fresh interpreter prevents installed CVXPY from masking import failures.
    code = dedent(
        """
        import sys

        import numpy as np
        import pytest

        sys.modules["cvxpy"] = None
        import pysindy as ps

        constraints = dict(
            constraint_lhs=np.ones((1, 1)),
            constraint_rhs=np.array([2.0]),
            constraint_order="feature",
        )
        x = np.arange(1.0, 6.0)[:, None]
        optimizer = ps.ConstrainedSR3(
            **constraints, equality_constraints=True, reg_weight_lam=0.0
        )
        model = ps.SINDy(feature_library=ps.IdentityLibrary(), optimizer=optimizer)
        model.fit(x, t=1.0, x_dot=3 * x)
        np.testing.assert_allclose(model.coefficients(), [[2.0]])

        with pytest.raises(ValueError, match="without cvxpy"):
            ps.ConstrainedSR3(**constraints, inequality_constraints=True)
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)
