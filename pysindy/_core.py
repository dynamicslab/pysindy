import warnings
from abc import ABC
from abc import abstractmethod
from itertools import product
from types import NoneType
from typing import cast
from typing import Optional
from typing import Sequence
from typing import Union

import numpy as np
from scipy.integrate import odeint
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from sklearn.base import BaseEstimator
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_is_fitted
from typing_extensions import Self

from ._typing import TrajectoryType
from .differentiation import BaseDifferentiation
from .differentiation import FiniteDifference
from .feature_library import PolynomialLibrary
from .feature_library.base import BaseFeatureLibrary

try:  # Waiting on PEP 690 to lazy import CVXPY
    from .optimizers import SINDyPI

    sindy_pi_flag = True
except ImportError:
    sindy_pi_flag = False
from .optimizers import STLSQ
from .optimizers import EvidenceGreedy
from .optimizers.base import _BaseOptimizer
from .optimizers.base import BaseOptimizer
from .utils import AxesArray
from .utils import comprehend_axes
from .utils import concat_sample_axis
from .utils import drop_nan_samples
from .utils import validate_control_variables
from .utils import validate_no_reshape
from .utils.bindy import TemporalNoisePropagation


class SimulationError(ValueError):
    """The ODE solver produced a non-finite state during simulation."""


class _BaseSINDy(BaseEstimator, ABC):
    feature_library: BaseFeatureLibrary
    optimizer: _BaseOptimizer
    n_control_features_: int = 0

    def __init__(
        self,
        feature_library: Optional[BaseFeatureLibrary],
        optimizer: Optional[BaseOptimizer],
    ):
        if optimizer is None:
            optimizer = STLSQ()
        self.optimizer = optimizer
        if feature_library is None:
            feature_library = PolynomialLibrary()
        self.feature_library = feature_library

    @abstractmethod
    def fit(self, x: TrajectoryType, t: TrajectoryType, *args, **kwargs) -> Self:
        ...

    def _fit_shape(self):
        """Assign shape attributes for the system that are used post-fit"""
        self.n_features_in_ = self.feature_library.n_features_in_
        self.n_output_features_ = self.feature_library.n_output_features_
        if self.feature_names_ is None:
            feature_names = []
            for i in range(self.n_features_in_ - self.n_control_features_):
                feature_names.append("x" + str(i))
            for i in range(self.n_control_features_):
                feature_names.append("u" + str(i))
            self.feature_names_ = feature_names

    def predict(self, x, u=None):
        """
        Predict the right hand side of the dynamical system

        Parameters
        ----------
        x: array-like or list of array-like, shape (n_samples, n_input_features)
            Samples.

        u: array-like or list of array-like, shape(n_samples, n_control_features), \
                (default None)
            Control variables. If ``multiple_trajectories==True`` then u
            must be a list of control variable data from each trajectory. If the
            model was fit with control variables then u is not optional.

        Returns
        -------
        result: array-like or list of array-like, shape (n_samples, n_input_features)
            Predicted right hand side of the dynamical system
        """
        if not _check_multiple_trajectories(x, None, None, u):
            x = cast(np.ndarray, x)
            u = cast(Optional[np.ndarray], u)
            x, _, _, u, _ = _adapt_to_multiple_trajectories(x, None, None, u)
            multiple_trajectories = False
        else:
            multiple_trajectories = True
        x = [standardize_shape(xi) for xi in x]
        if u is not None:
            u = [standardize_shape(ui) for ui in u]
        _validate_inputs(x, None, None, u)

        check_is_fitted(self)
        if self.n_control_features_ > 0 and u is None:
            raise TypeError("Model was fit using control variables, so u is required")
        if self.n_control_features_ == 0 and u is not None:
            warnings.warn(
                "Control variables u were ignored because control variables were"
                " not used when the model was fit"
            )
            u = None
        input_shapes = [xi.shape for xi in x]
        if u is not None:
            u = validate_control_variables(x, u)
            x = [np.concatenate((xi, ui), axis=xi.ax_coord) for xi, ui in zip(x, u)]

        x_feat = self.feature_library.transform(x)
        x_feat = [concat_sample_axis([xi]) for xi in x_feat]

        result = [self.optimizer.predict(xi) for xi in x_feat]
        result = [np.reshape(pred, shp) for pred, shp in zip(result, input_shapes)]

        # Kept for backwards compatibility.
        if not multiple_trajectories:
            return result[0]
        return result

    def coefficients(self):
        """
        Get an array of the coefficients learned by SINDy model.

        Returns
        -------
        coef: np.ndarray, shape (n_input_features, n_output_features)
            Learned coefficients of the SINDy model.
            Equivalent to :math:`\\Xi^\\top` in the literature.
        """
        check_is_fitted(self)
        return self.optimizer.coef_

    def equations(self, precision: int = 3) -> list[str]:
        """
        Get the right hand sides of the SINDy model equations.

        Parameters
        ----------
        precision: int, optional (default 3)
            Number of decimal points to include for each coefficient in the
            equation.

        Returns
        -------
        equations: list of strings
            List of strings representing the SINDy model equations for each
            input feature.
        """
        check_is_fitted(self)
        feat_names = self.get_feature_names()

        def term(c, name):
            rounded_coef = np.round(c, precision)
            if rounded_coef == 0:
                return ""
            else:
                return f"{c: .{precision}f} {name}"

        equations = []
        for coef_row in self.optimizer.coef_:
            components = [term(c, i) for c, i in zip(coef_row, feat_names)]
            eq = " + ".join(filter(bool, components))
            if not eq:
                eq = f"{0: .{precision}f}"
            equations.append(eq)

        return equations

    def print(self, precision: int = 3, **kwargs) -> None:
        """Print the SINDy model equations.

        Parameters
        ----------
        lhs: list of strings, optional (default None)
            List of variables to print on the left-hand sides of the learned equations.
            By default :code:`self.input_features` are used.

        precision: int, optional (default 3)
            Precision to be used when printing out model coefficients.

        **kwargs: Additional keyword arguments passed to the builtin print function
        """
        eqns = self.equations(precision)
        for name, eqn in zip(self.feature_names_, eqns, strict=True):
            lhs = f"({name})'"
            print(f"{lhs} = {eqn}", **kwargs)

    def get_feature_names(self) -> list[str]:
        """
        Get a list of names of features used by SINDy model.

        Returns
        -------
        feats: list
            A list of strings giving the names of the features in the feature
            library, :code:`self.feature_library`.
        """
        check_is_fitted(self)
        return self.feature_library.get_feature_names(
            input_features=self.feature_names_
        )


class SINDy(_BaseSINDy):
    """
    Sparse Identification of Nonlinear Dynamical Systems (SINDy).
    Uses sparse regression to learn a dynamical systems model from measurement data.

    Parameters
    ----------
    optimizer
        Optimization method used to fit the SINDy model. This must be a class
        extending :class:`pysindy.optimizers.BaseOptimizer`.
        The default is :class:`pysindy.optimizers.STLSQ`.

    feature_library
        Feature library object used to specify candidate right-hand side features.
        This must be a class extending
        :class:`pysindy.feature_library.base.BaseFeatureLibrary`.
        The default option is :class:`pysindy.feature_library.PolynomialLibrary`.

    differentiation_method
        Method for differentiating the data. This must be a class extending
        :class:`pysindy.differentiation.base.BaseDifferentiation` class.
        The default option is centered difference.

    Attributes
    ----------
    model : ``sklearn.multioutput.MultiOutputRegressor``
        The fitted SINDy model.

    n_input_features_ : int
        The total number of input features.

    n_output_features_ : int
        The total number of output features. This number is a function of
        ``self.n_input_features`` and the feature library being used.

    n_control_features_ : int
        The total number of control input features.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.integrate import solve_ivp
    >>> from pysindy import SINDy
    >>> lorenz = lambda z,t : [10*(z[1] - z[0]),
    >>>                        z[0]*(28 - z[2]) - z[1],
    >>>                        z[0]*z[1] - 8/3*z[2]]
    >>> t = np.arange(0,2,.002)
    >>> x = solve_ivp(lorenz, [-8,8,27], t)
    >>> model = SINDy()
    >>> model.fit(x, t=t[1]-t[0])
    >>> model.print()
    x0' = -10.000 1 + 10.000 x0
    x1' = 27.993 1 + -0.999 x0 + -1.000 1 x1
    x2' = -2.666 x1 + 1.000 1 x0
    >>> model.coefficients()
    array([[ 0.        ,  0.        ,  0.        ],
           [-9.99969193, 27.99344519,  0.        ],
           [ 9.99961547, -0.99905338,  0.        ],
           [ 0.        ,  0.        , -2.66645651],
           [ 0.        ,  0.        ,  0.        ],
           [ 0.        ,  0.        ,  0.99990257],
           [ 0.        , -0.99980268,  0.        ],
           [ 0.        ,  0.        ,  0.        ],
           [ 0.        ,  0.        ,  0.        ],
           [ 0.        ,  0.        ,  0.        ]])
    >>> model.score(x, t=t[1]-t[0])
    0.999999985520653

    >>> import numpy as np
    >>> from scipy.integrate import solve_ivp
    >>> from pysindy import SINDy
    >>> u = lambda t : np.sin(2 * t)
    >>> lorenz_c = lambda z,t : [
                10 * (z[1] - z[0]) + u(t) ** 2,
                z[0] * (28 - z[2]) - z[1],
                z[0] * z[1] - 8 / 3 * z[2],
        ]
    >>> t = np.arange(0,2,0.002)
    >>> x = solve_ivp(lorenz_c, [-8,8,27], t)
    >>> u_eval = u(t)
    >>> model = SINDy()
    >>> model.fit(x, u_eval, t=t[1]-t[0])
    >>> model.print()
    x0' = -10.000 x0 + 10.000 x1 + 1.001 u0^2
    x1' = 27.994 x0 + -0.999 x1 + -1.000 x0 x2
    x2' = -2.666 x2 + 1.000 x0 x1
    >>> model.coefficients()
    array([[ 0.        , -9.99969851,  9.99958359,  0.        ,  0.        ,
             0.        ,  0.        ,  0.        ,  0.        ,  0.        ,
             0.        ,  0.        ,  0.        ,  0.        ,  1.00120331],
           [ 0.        , 27.9935177 , -0.99906375,  0.        ,  0.        ,
             0.        ,  0.        , -0.99980455,  0.        ,  0.        ,
             0.        ,  0.        ,  0.        ,  0.        ,  0.        ],
           [ 0.        ,  0.        ,  0.        , -2.666437  ,  0.        ,
             0.        ,  0.99990137,  0.        ,  0.        ,  0.        ,
             0.        ,  0.        ,  0.        ,  0.        ,  0.        ]])
    >>> model.score(x, u_eval, t=t[1]-t[0])
    0.9999999855414495
    """

    def __init__(
        self,
        optimizer: Optional[BaseOptimizer] = None,
        feature_library: Optional[BaseFeatureLibrary] = None,
        differentiation_method: Optional[BaseDifferentiation] = None,
    ):
        super().__init__(feature_library, optimizer)
        if differentiation_method is None:
            differentiation_method = FiniteDifference(axis=-2)
        self.differentiation_method = differentiation_method

    def fit(
        self,
        x,
        t: float | np.ndarray | Sequence[np.ndarray],
        x_dot=None,
        u=None,
        feature_names: Optional[list[str]] = None,
        sample_weight: Optional[TrajectoryType] = None,
    ):
        """
        Fit a SINDy model.

        Parameters
        ----------
        x: array-like or list of array-like, shape (n_samples, n_input_features)
            Training data. If training data contains multiple trajectories,
            x should be a list containing data for each trajectory. Individual
            trajectories may contain different numbers of samples.

        t: float, numpy array of shape (n_samples,), or list of numpy arrays
            If t is a float, it specifies the timestep between each sample.
            If array-like, it specifies the time at which each sample was
            collected.
            In this case the values in t must be strictly increasing.
            In the case of multi-trajectory training data, t may also be a list
            of arrays containing the collection times for each individual
            trajectory.

        x_dot: array-like or list of array-like, shape (n_samples, n_input_features), \
                optional (default None)
            Optional pre-computed derivatives of the training data. If not
            provided, the time derivatives of the training data will be
            computed using the specified differentiation method. If x_dot is
            provided, it must match the shape of the training data and these
            values will be used as the time derivatives.

        u: array-like or list of array-like, shape (n_samples, n_control_features), \
                optional (default None)
            Control variables/inputs. Include this variable to use sparse
            identification for nonlinear dynamical systems for control (SINDYc).
            If training data contains multiple trajectories (i.e. if x is a list of
            array-like), then u should be a list containing control variable data
            for each trajectory. Individual trajectories may contain different
            numbers of samples.

        feature_names : list of string, length n_input_features, optional
            Names for the input features (e.g. :code:`['x', 'y', 'z']`).
            If None, will use :code:`['x0', 'x1', ...]`.

        sample_weight : list of array-like
            Each entry must match the spatial/time shape of the corresponding
            trajectory (i.e., have the same axes as ``x`` with the coordinate
            axis collapsed to length 1). Automatic broadcasting is not applied.
            Weights to give to the samples to give more importance
            to less noisy or more informative samples.

        Returns
        -------
        self: a fitted :class:`SINDy` instance
        """

        if not _check_multiple_trajectories(x, x_dot, u, sample_weight):
            x, t, x_dot, u, sample_weight = _adapt_to_multiple_trajectories(
                x, t, x_dot, u, sample_weight
            )
        x = [standardize_shape(xi) for xi in x]
        t = [standardize_shape(ti) for ti in t]
        if x_dot is not None:
            x_dot = [standardize_shape(xdoti) for xdoti in x_dot]
        if u is not None:
            u = [standardize_shape(ui) for ui in u]
        if sample_weight is not None:
            sample_weight = [standardize_shape(wi) for wi in sample_weight]
        _validate_inputs(x, t, x_dot, u)

        if x_dot is None:
            x_smooth, x_dot = self._process_trajectories(x, t, x_dot)
        else:
            x_smooth = x

        if u is None:
            self.n_control_features_ = 0
        else:
            u = validate_control_variables(x_smooth, u)
            self.n_control_features_ = cast(int, u[0].n_coord)

            x_smooth = [
                np.concatenate((xi, ui), axis=xi.ax_coord)
                for xi, ui in zip(x_smooth, u)
            ]

        self.feature_names_ = feature_names

        f_of_x = self.feature_library.fit_transform(x_smooth)
        features = concat_sample_axis(f_of_x)
        x_dot = concat_sample_axis(x_dot)
        w_concat = concat_sample_axis(sample_weight)
        features, x_dot, w_concat = drop_nan_samples(features, x_dot, w=w_concat)
        w_concat = w_concat.reshape(-1) if w_concat is not None else None
        self.optimizer.fit(features, x_dot, sample_weight=w_concat)
        self._fit_shape()

        return self

    def print(self, lhs=None, precision=3, **kwargs):
        """Print the SINDy model equations.

        Parameters
        ----------
        lhs: list of strings, optional (default None)
            List of variables to print on the left-hand sides of the learned equations.
            By default :code:`self.input_features` are used.

        precision: int, optional (default 3)
            Precision to be used when printing out model coefficients.

        **kwargs: Additional keyword arguments passed to the builtin print function
        """
        eqns = self.equations(precision)
        if sindy_pi_flag and isinstance(self.optimizer, SINDyPI):
            feature_names = self.get_feature_names()
        else:
            feature_names = self.feature_names_
        for i, eqn in enumerate(eqns):
            if lhs is None:
                if not sindy_pi_flag or not isinstance(self.optimizer, SINDyPI):
                    names = f"({feature_names[i]})'"
                else:
                    names = f"({feature_names[i]})"
            else:
                names = f"{lhs[i]}"
            print(f"{names} = {eqn}", **kwargs)

    def score(
        self,
        x,
        t,
        x_dot=None,
        u=None,
        metric=r2_score,
        sample_weight: Optional[TrajectoryType] = None,
        **metric_kws,
    ):
        """
        Returns a score for the time derivative prediction produced by the model.

        Parameters
        ----------
        x: array-like or list of array-like, shape (n_samples, n_input_features)
            Samples from which to make predictions.

        t: float, numpy array of shape (n_samples,), or list of numpy arrays
            Time step between samples or array of collection times. Optional,
            used to compute the time derivatives of the samples if x_dot is not
            provided.

        x_dot: array-like or list of array-like, shape (n_samples, n_input_features), \
                optional (default None)
            Optional pre-computed derivatives of the samples. If provided,
            these values will be used to compute the score. If not provided,
            the time derivatives of the training data will be computed using
            the specified differentiation method.

        u: array-like or list of array-like, shape(n_samples, n_control_features), \
                optional (default None)
            Control variables. If ``multiple_trajectories==True`` then u
            must be a list of control variable data from each trajectory.
            If the model was fit with control variables then u is not optional.

        metric: callable, optional
            Metric function with which to score the prediction. Default is the
            R^2 coefficient of determination.
            See `Scikit-learn \
            <https://scikit-learn.org/stable/modules/model_evaluation.html>`_
            for more options.

        sample_weight : list of array-like
            Each entry must match the spatial/time shape of the corresponding
            trajectory (same axes as ``x`` with the coordinate axis collapsed
            to length 1). Automatic broadcasting is not applied.
            Weights to give to the samples to give more importance
            to less noisy or more informative samples.

        metric_kws: dict, optional
            Optional keyword arguments to pass to the metric function.


        Returns
        -------
        score: float
            Metric function value for the model prediction of x_dot.
        """

        if not _check_multiple_trajectories(x, t, x_dot, u, sample_weight):
            x, t, x_dot, u, sample_weight = _adapt_to_multiple_trajectories(
                x, t, x_dot, u, sample_weight
            )
        x = [standardize_shape(xi) for xi in x]
        t = [standardize_shape(ti) for ti in t]
        if x_dot is not None:
            x_dot = [standardize_shape(xdoti) for xdoti in x_dot]
        if u is not None:
            u = [standardize_shape(ui) for ui in u]
        if sample_weight is not None:
            sample_weight = [standardize_shape(wi) for wi in sample_weight]

        _validate_inputs(x, t, x_dot, u)

        x_dot_predict = self.predict(x, u)

        x_dot_predict = [
            AxesArray(arr, axes=xi.axes) for arr, xi in zip(x_dot_predict, x)
        ]

        if x_dot is None:
            x, x_dot = self._process_trajectories(x, t, x_dot)

        x_dot = concat_sample_axis(x_dot)
        x_dot_predict = concat_sample_axis(x_dot_predict)
        w_concat = concat_sample_axis(sample_weight)
        x_dot, x_dot_predict, w_concat = drop_nan_samples(
            x_dot, x_dot_predict, w=w_concat
        )
        if w_concat is not None:
            metric_kws["sample_weight"] = w_concat.reshape(-1)

        return metric(x_dot, x_dot_predict, **metric_kws)

    # Once WeakPDEibrary removed, this can be inlined to just call differentiation
    def _process_trajectories(
        self, x: list[AxesArray], t: list[AxesArray], x_dot: Optional[list[AxesArray]]
    ) -> tuple[list[AxesArray], list[AxesArray]]:
        """
        Calculate derivatives of input data, iterating through trajectories.

        Parameters
        ----------
        x: list of np.ndarray
            List of measurements, with each entry corresponding to a different
            trajectory.

        t: list of np.ndarray or int
            List of time points for different trajectories.  If a list of ints
            is passed, each entry is assumed to be the timestep for the
            corresponding trajectory in x.  If np.ndarray is passed, it is
            used for each trajectory.

        x_dot: list of np.ndarray
            List of derivative measurements, with each entry corresponding to a
            different trajectory. If None, the derivatives will be approximated
            from x.

        Returns
        -------
        x_out: np.ndarray or list
            Validated version of x.

        x_dot_out: np.ndarray or list
            Validated derivative measurements
        """
        x, x_dot = zip(
            *[
                self.feature_library.calc_trajectory(
                    self.differentiation_method, xi, ti
                )
                for xi, ti in _zip_like_sequence(x, t)
            ]
        )
        return x, x_dot  # type: ignore  (It's cause zip loses types)

    def simulate(
        self,
        x0,
        t,
        u=None,
        integrator="solve_ivp",
        interpolator=None,
        integrator_kws={"method": "LSODA", "rtol": 1e-12, "atol": 1e-12},
        interpolator_kws={},
    ):
        """
        Simulate the SINDy model forward in time.

        Parameters
        ----------
        x0: numpy array, size [n_features]
            Initial condition from which to simulate.

        t: numpy array of size [n_samples]
            Array of time points at which to simulate.

        u: function from R^1 to R^{n_control_features} or list/array, optional \
            (default None)
            Control inputs.
            ``u`` can be a function that would take time as input and output
            the values of each of the n_control_features control features as
            a list or numpy array. Alternatively, ``u`` can also be an array
            of control inputs at each time step. In this case, the array is fit
            with the interpolator specified by ``interpolator``.

        integrator: string, optional (default ``solve_ivp``)
            Function to use to integrate the system.
            Default is ``scipy.integrate.solve_ivp``. The only options
            currently supported are solve_ivp and odeint.

        interpolator: callable, optional (default ``interp1d``)
            Function used to interpolate control inputs if ``u`` is an array.
            Default is ``scipy.interpolate.interp1d``.

        integrator_kws: dict, optional (default {})
            Optional keyword arguments to pass to the integrator

        interpolator_kws: dict, optional (default {})
            Optional keyword arguments to pass to the control input interpolator

        Returns
        -------
        x: numpy array, shape (n_samples, n_features)
            Simulation results

        Raises
        ------
        SimulationError
            If the model cannot evaluate a non-finite state from ``solve_ivp``.
        """
        check_is_fitted(self)
        if u is None and self.n_control_features_ > 0:
            raise TypeError("Model was fit using control variables, so u is required")

        if np.isscalar(t):
            raise ValueError(
                "For continuous time model, t must be an array of time"
                " points at which to simulate"
            )

        if u is None or self.n_control_features_ == 0:
            if u is not None:
                warnings.warn(
                    "Control variables u were ignored because control "
                    "variables were not used when the model was fit"
                )

            def rhs(t, x):
                return self.predict(x[np.newaxis, :])[0]

        else:
            if not callable(u):
                if interpolator is None:
                    u_fun = interp1d(
                        t, u, axis=0, kind="cubic", fill_value="extrapolate"
                    )
                else:
                    u_fun = interpolator(t, u, **interpolator_kws)

                t = t[:-1]
                warnings.warn(
                    "Last time point dropped in simulation because "
                    "interpolation of control input was used. To avoid "
                    "this, pass in a callable for u."
                )
            else:
                u_fun = u

            if u_fun(t[0]).ndim == 1:

                def rhs(t, x):
                    return self.predict(x[np.newaxis, :], u_fun(t).reshape(1, -1))[0]

            else:

                def rhs(t, x):
                    return self.predict(x[np.newaxis, :], u_fun(t))[0]

        # Need to hard-code below, because odeint and solve_ivp
        # have different syntax and integration options.
        if integrator == "solve_ivp":

            def solver_rhs(time, state):
                try:
                    return rhs(time, state)
                except ValueError as error:
                    if np.isfinite(state).all():
                        raise
                    raise SimulationError(
                        "The ODE solver produced a non-finite state."
                    ) from error

            return solve_ivp(
                solver_rhs, (t[0], t[-1]), x0, t_eval=t, **integrator_kws
            ).y.T
        elif integrator == "odeint":
            if integrator_kws.get("method") == "LSODA":
                integrator_kws = {}
            return odeint(rhs, x0, t, tfirst=True, **integrator_kws)
        else:
            raise ValueError("Integrator not supported, exiting")

    @property
    def complexity(self):
        """
        Complexity of the model measured as the number of nonzero parameters.
        """
        return self.optimizer.complexity


class DiscreteSINDy(_BaseSINDy):
    """
    Sparse Identification of Nonlinear Dynamical Systems (SINDy) for discrete
    time systems.

    Parameters
    ----------
    optimizer : optimizer object, optional
        Optimization method used to fit the SINDy model. This must be a class
        extending :class:`pysindy.optimizers.BaseOptimizer`.
        The default is :class:`STLSQ`.

    feature_library : feature library object, optional
        Feature library object used to specify candidate right-hand side features.
        This must be a class extending
        :class:`pysindy.feature_library.base.BaseFeatureLibrary`.
        The default option is :class:`PolynomialLibrary`.

    Attributes
    ----------
    model : ``sklearn.multioutput.MultiOutputRegressor`` object
        The fitted SINDy model.

    n_input_features_ : int
        The total number of input features.

    n_output_features_ : int
        The total number of output features. This number is a function of
        ``self.n_input_features`` and the feature library being used.

    n_control_features_ : int
        The total number of control input features.

    Examples
    --------
    >>> import numpy as np
    >>> import pysindy as ps
    >>> import matplotlib.pyplot as plt
    >>> def f(x):
    >>>     return 3.6 * x * (1 - x)
    >>> n_steps = 20
    >>> eps = 0.001
    >>> x_map = np.zeros((n_steps))
    >>> x_map[0] = 0.5
    >>> for i in range(1, n_steps):
    >>>     x_map[i] = f(x_map[i - 1]) + eps * np.random.randn()
    >>> x_train_map = x_map[:16]
    >>> x_test_map = x_map[16:]
    >>> model = ps.DiscreteSINDy()
    >>> model.fit(x_train_map, t=1)
    >>> model.print()
    (x0)[k+1] = 0.006 1 + 3.581 x0[k] + -3.586 x0[k]^2
    >>> model.coefficients()
    >>> model.predict(x_test_map)
    AxesArray([[0.8268863 ],
            [0.51884209],
            [0.89919392],
            [0.33532148]])
    >>> model.score(x_test_map, t=1)
    0.9998547755296847
    >>> model.simulate(x0=0.5, t=20)
    array([[0.5       ],
       [0.90037072],
       [0.32376537],
       [0.78980964],
       [0.59788467],
       [0.86556721],
       [0.41950949],
       [0.877508  ],
       [0.38763939],
       [0.85561537],
       [0.44528986],
       [0.88988815],
       [0.35351698],
       [0.8241012 ],
       [0.52224203],
       [0.89849516],
       [0.32914646],
       [0.79648209],
       [0.58382694],
       [0.87479097]])

    .. plot::
        :include-source: True

        num = 1000
        N = 1000
        N_drop = 500
        r0 = 3.5
        rs = r0 + np.arange(num) / num * (4 - r0)
        xss = []
        for r in rs:
            xs = []
            x = 0.5
            for n in range(N + N_drop):
                if n >= N_drop:
                    xs = xs + [x]
                x = r * x * (1 - x)
            xss = xss + [xs]
        plt.figure(figsize=(4, 4), dpi=100)
        for ind in range(num):
            plt.plot(
            np.ones(N) * rs[ind], xss[ind], ",", alpha=0.1, c="black", rasterized=True
            )
        plt.xlabel("$r$")
        plt.ylabel("$x_n$")
        plt.show()

    >>> rs_train = [3.6, 3.7, 3.8, 3.9]
    >>> xs_train = [np.array(xss[np.where(np.array(rs) == r)[0][0]]) for r in rs_train]
    >>> feature_lib = ps.PolynomialLibrary(degree=3, include_bias=True)
    >>> parameter_lib = ps.PolynomialLibrary(degree=1, include_bias=True)
    >>> lib = ps.ParameterizedLibrary(
    >>>     feature_library=feature_lib,
    >>>     parameter_library=parameter_lib,
    >>>     num_features=1,
    >>>     num_parameters=1,
    >>> )
    >>> opt = ps.STLSQ(threshold=1e-1, normalize_columns=False)
    >>> model = ps.DiscreteSINDy(feature_library=lib, optimizer=opt)
    >>> model.fit(xs_train, u=rs_train, t=1, feature_names=["x", "r"])
    >>> model.print()
    (x)[k+1] = 1.000 r[k] x[k] + -1.000 r[k] x[k]^2
    """

    def __init__(
        self,
        optimizer: Optional[BaseOptimizer] = None,
        feature_library: Optional[BaseFeatureLibrary] = None,
    ):
        if optimizer is None:
            optimizer = STLSQ()
        self.optimizer = optimizer
        if feature_library is None:
            feature_library = PolynomialLibrary()
        self.feature_library = feature_library

    def fit(
        self,
        x,
        x_next=None,
        u=None,
        feature_names: Optional[list[str]] = None,
        sample_weight: Optional = None,
    ):
        """
        Fit a DiscreteSINDy model.

        Parameters
        ----------
        x: array-like or list of array-like, shape (n_samples, n_input_features)
            Training data of the current state of the system. If training data
            contains multiple trajectories, x should be a list containing data for
            each trajectory. Individual trajectories may contain different numbers
            of samples.

        x_next: array-like or list of array-like, shape (n_samples, n_input_features), \
                optional (default None)
            Optional data of the system forwarded by one time step. If not provided, the
            next will be computed by taking the training data by one time step.
            If x_next is provided, it must match the shape of the training data and
            these values will be used as the next state.

        u: array-like or list of array-like, shape (n_samples, n_control_features), \
                optional (default None)
            Control variables/inputs. Include this variable to use sparse
            identification for nonlinear dynamical systems for control (SINDYc).
            If training data contains multiple trajectories (i.e. if x is a list of
            array-like), then u should be a list containing control variable data
            for each trajectory. Individual trajectories may contain different
            numbers of samples.

        feature_names : list of string, length n_input_features, optional
            Names for the input features (e.g. :code:`['x', 'y', 'z']`).
            If None, will use :code:`['x0', 'x1', ...]`.

        sample_weight : list of array-like
            Each entry must match the spatial/time shape of the corresponding
            trajectory (same axes as ``x`` with the coordinate axis collapsed
            to length 1). Automatic broadcasting is not applied.
            Weights to give to the samples to give more importance
            to less noisy or more informative samples.

        Returns
        -------
        self: a fitted :class:`DiscreteSINDy` instance
        """

        if not _check_multiple_trajectories(x, None, x_next, u, sample_weight):
            x, _, x_next, u, sample_weight = _adapt_to_multiple_trajectories(
                x, None, x_next, u, sample_weight
            )
        x = [standardize_shape(xi) for xi in x]
        if x_next is not None:
            x_next = [standardize_shape(xnext_i) for xnext_i in x_next]
        if u is not None:
            u = [standardize_shape(ui) for ui in u]
        if sample_weight is not None:
            sample_weight = [standardize_shape(wi) for wi in sample_weight]
        _validate_inputs(x, None, x_next, u)

        if x_next is None:
            x_next = [xi[1:] for xi in x]
            x = [xi[:-1] for xi in x]
            if u is not None:
                u = [ui[:-1] for ui in u]

        # Append control variables
        if u is None:
            self.n_control_features_ = 0
        else:
            u = validate_control_variables(x, u)
            self.n_control_features_ = u[0].n_coord

            x = [np.concatenate((xi, ui), axis=xi.ax_coord) for xi, ui in zip(x, u)]

        self.feature_names_ = feature_names

        f_of_x = self.feature_library.fit_transform(x)
        features = concat_sample_axis(f_of_x)
        x_next = concat_sample_axis(x_next)
        w_concat = concat_sample_axis(sample_weight)
        features, x_next, w_concat = drop_nan_samples(features, x_next, w=w_concat)
        w_concat = w_concat.reshape(-1) if w_concat is not None else None

        self.optimizer.fit(features, x_next, sample_weight=w_concat)
        self._fit_shape()

        return self

    def equations(self, precision: int = 3) -> list[str]:
        """
        Get the right hand sides of the DiscreteSINDy model equations.

        Parameters
        ----------
        precision: int, optional (default 3)
            Number of decimal points to include for each coefficient in the
            equation.

        Returns
        -------
        equations: list of strings
            List of strings representing the DiscreteSINDy model equations for each
            input feature.
        """
        check_is_fitted(self)
        sys_coord_names = [name + "[k]" for name in self.feature_names_]
        feat_names = self.feature_library.get_feature_names(sys_coord_names)

        def term(c, name):
            rounded_coef = np.round(c, precision)
            if rounded_coef == 0:
                return ""
            else:
                return f"{c: .{precision}f} {name}"

        equations = []
        for coef_row in self.optimizer.coef_:
            components = [term(c, i) for c, i in zip(coef_row, feat_names)]
            eq = " + ".join(filter(bool, components))
            if not eq:
                eq = f"{0: .{precision}f}"
            equations.append(eq)

        return equations

    def print(self, precision=3, **kwargs):
        """Print the DiscreteSINDy model equations.

        Parameters
        ----------
        precision: int, optional (default 3)
            Precision to be used when printing out model coefficients.

        **kwargs: Additional keyword arguments passed to the builtin print function
        """
        eqns = self.equations(precision)
        feature_names = self.feature_names_
        for i, eqn in enumerate(eqns):
            names = f"({feature_names[i]})[k+1]"
            print(f"{names} = {eqn}", **kwargs)

    def score(
        self,
        x,
        u=None,
        x_next=None,
        metric=r2_score,
        sample_weight: Optional[TrajectoryType] = None,
        **metric_kws,
    ):
        """
        Returns a score for the next state prediction produced by the model.

        Parameters
        ----------
        x: array-like or list of array-like, shape (n_samples, n_input_features)
            Samples from which to make predictions.

        u: array-like or list of array-like, shape(n_samples, n_control_features), \
                optional (default None)
            Control variables. If ``multiple_trajectories==True`` then u
            must be a list of control variable data from each trajectory.
            If the model was fit with control variables then u is not optional.

        metric: callable, optional
            Metric function with which to score the prediction. Default is the
            R^2 coefficient of determination.
            See `Scikit-learn \
            <https://scikit-learn.org/stable/modules/model_evaluation.html>`_
            for more options.

        sample_weight : list of array-like
            Each entry must match the spatial/time shape of the corresponding
            trajectory (same axes as ``x`` with the coordinate axis collapsed
            to length 1). Automatic broadcasting is not applied.
            Weights to give to the samples to give more importance
            to less noisy or more informative samples.

        metric_kws: dict, optional
            Optional keyword arguments to pass to the metric function.

        Returns
        -------
        score: float
            Metric function value for the model prediction of x_next.
        """

        if not _check_multiple_trajectories(x, None, x_next, u, sample_weight):
            x = cast(np.ndarray, x)
            u = cast(Optional[np.ndarray], u)
            x, _, x_next, u, sample_weight = _adapt_to_multiple_trajectories(
                x, None, x_next, u, sample_weight
            )
        x = [standardize_shape(xi) for xi in x]
        if u is not None:
            u = [standardize_shape(ui) for ui in u]
        if x_next is not None:
            x_next = [standardize_shape(xnext_i) for xnext_i in x_next]
        if sample_weight is not None:
            sample_weight = [standardize_shape(wi) for wi in sample_weight]
        _validate_inputs(x, None, x_next, u)

        x_next_predict = self.predict(x, u)
        x_next_predict = [
            AxesArray(arr, axes=xi.axes) for arr, xi in zip(x_next_predict, x)
        ]

        if x_next is None:
            x_next_predict = [xd[:-1] for xd in x_next_predict]
            x_next = [xi[1:] for xi in x]
            x = [xi[:-1] for xi in x]

        x_next = concat_sample_axis(x_next)
        x_next_predict = concat_sample_axis(x_next_predict)
        w_concat = concat_sample_axis(sample_weight)
        x_next, x_next_predict, w_concat = drop_nan_samples(
            x_next, x_next_predict, w=w_concat
        )
        if w_concat is not None:
            metric_kws["sample_weight"] = w_concat.reshape(-1)

        return metric(x_next, x_next_predict, **metric_kws)

    def simulate(
        self,
        x0,
        t,
        u=None,
        stop_condition=None,
    ):
        """
        Simulate the DiscreteSINDy model forward in time.

        Parameters
        ----------
        x0: numpy array, size [n_features]
            Initial condition from which to simulate.

        t: int
            Number of time steps to predict.

        u: list/array, optional (default None)
            Control inputs.
            A list (with ``len(u) == t``) or array (with ``u.shape[0] == 1``)
            giving the control inputs at each step.

        stop_condition: function object, optional
            If model is in discrete time, optional function that gives a
            stopping condition for stepping the simulation forward.

        Returns
        -------
        x: numpy array, shape (n_samples, n_features)
            Simulation results
        """
        check_is_fitted(self)
        if u is None and self.n_control_features_ > 0:
            raise TypeError("Model was fit using control variables, so u is required")

        if not isinstance(t, int) or t <= 0:
            raise ValueError(" t must be an integer")

        if stop_condition is not None:

            def check_stop_condition(xi):
                return stop_condition(xi)

        else:

            def check_stop_condition(xi):
                pass

        x = np.zeros((t, self.n_features_in_ - self.n_control_features_))
        x[0] = x0

        if u is None or self.n_control_features_ == 0:
            if u is not None:
                warnings.warn(
                    "Control variables u were ignored because control "
                    "variables were not used when the model was fit"
                )
            for i in range(1, t):
                x[i] = self.predict(x[i - 1 : i])
                if check_stop_condition(x[i]):
                    return x[: i + 1]
        else:
            for i in range(1, t):
                x[i] = self.predict(x[i - 1 : i], u=u[i - 1, np.newaxis])
                if check_stop_condition(x[i]):
                    return x[: i + 1]
        return x


class BINDy(SINDy):
    """
    Bayesian Identification of Nonlinear Dynamical Systems (BINDy)

    Learns a dynamical model with corrections for measurement noise
    passing through differentiation and feature library.  Maximizes a Gaussian
    (Laplace) approximation of the posterior with a weakly informed hyper
    prior on the feature coefficients, then greedily eliminates model features to
    maximize Bayesian evidence.

    For more information, see this paper: https://doi.org/10.1098/rspa.2024.0200 .

    .. seealso::

        `SBR`
            A Bayesian optimizer that uses a more sophisticated sparsifying prior
            and Monte Carlo sampling. Slower but more accurate.

        `EnsembleOptimizer`
            Model sparsification by b(r)agging.
            Empirically approximating Bayesian method.

    Parameters
    ----------
    sigma_x (required): float
        Measurement noise standard deviation (std) for the state measurements
        ``x``. If ``x_dot`` is provided, ``sigma_x`` is used to set the noise
        variance ``optimizer._sigma2 = sigma_x**2``.

        Otherwise, ``sigma_x`` is propagated through the
        ``differentiation_method`` to estimate the derivative noise variance::

            _sigma2 = TemporalNoisePropagation(
                differentiation_method, t_grid, sigma_x
            )

        For multiple trajectories, ``_sigma2`` is computed per trajectory and
        averaged.


    optimizer
        Optimization method used to fit the SINDy model. This must be a class
        extending :class:`pysindy.optimizers.BaseOptimizer`.
        The default is :class:`pysindy.optimizers.EvidenceGreedy`.

    feature_library
        Feature library object used to specify candidate right-hand side features.
        This must be a class extending
        :class:`pysindy.feature_library.base.BaseFeatureLibrary`.
        The default option is :class:`pysindy.feature_library.PolynomialLibrary`.

    differentiation_method
        Method for differentiating the data. This must be a class extending
        :class:`pysindy.differentiation.base.BaseDifferentiation` class.
        It must also be a linear method.
        The default option is centered finite differences.

    Attributes
    ----------
    model : ``sklearn.pipeline.Pipeline``
        The fitted SINDy model pipeline.

    n_input_features_ : int
        The total number of input features.

    n_output_features_ : int
        The total number of output features.

    n_control_features_ : int
        The total number of control input features.

    feature_names : list of str or None
        Names for the input features.

    Notes
    -----
    Noise propagation from measurement noise ``sigma_x`` to the derivative
    noise variance used by the regression (``optimizer._sigma2``) is only
    performed when:

    1. ``x_dot`` is not provided, and derivatives are estimated internally.
    2. ``differentiation_method`` is linear (e.g.,
       :class:`~pysindy.differentiation.FiniteDifference` or
       :class:`~pysindy.differentiation.SmoothedFiniteDifference`).

    Spectral differentiation is currently not supported for noise
    propagation.



    - FiniteDifference is strongly recommended for EvidenceGreedy because the
      noise propagation algorithm assumes a linear differential operator. If you
      use a different differentiator, set ``optimizer._sigma2`` manually.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.integrate import odeint
    >>> import pysindy as ps
    >>> from pysindy.differentiation import FiniteDifference
    >>> from pysindy.optimizers import EvidenceGreedy
    >>>
    >>> def lorenz(z, t):
    ...     x, y, z_ = z
    ...     return [10.0 * (y - x), x * (28.0 - z_) - y, x * y - 8.0 / 3.0 * z_]
    >>>
    >>> t = np.arange(0, 10, 0.01)
    >>> x0 = np.array([-8.0, 8.0, 27.0])
    >>> sigma_x = 0.01
    >>> x = odeint(lorenz, x0, t)
    >>> x = x + sigma_x * np.random.normal(size=x.shape) # add noise
    >>> dt = t[1] - t[0]
    >>>
    >>> model = ps.BINDy(sigma_x=sigma_x) # You MUST specify sigma_x
    >>> model.fit(x, t=dt)
    >>> model.print()

    """

    def __init__(
        self,
        sigma_x: float,
        optimizer: Optional[EvidenceGreedy] = None,
        feature_library: Optional[BaseFeatureLibrary] = None,
        differentiation_method: Optional[FiniteDifference] = None,
        # Only support differentiation methods that are linear.
        # # TODO: FiniteDifference and SmoothedFiniteDifference are included
        # as it's under FiniteDifference, but what about SpectralDerivative?
    ):
        if optimizer is None:
            optimizer = EvidenceGreedy(
                alpha=1.0,
                _sigma2=sigma_x**2,
                max_iter=None,
                normalize_columns=True,
                unbias=False,
                verbose=False,
            )
        self.optimizer = optimizer

        if feature_library is None:
            feature_library = PolynomialLibrary()
        self.feature_library = feature_library

        # Match the continuous-time convention used by SINDy:
        if differentiation_method is None:
            differentiation_method = FiniteDifference(axis=-2)
        self.differentiation_method = differentiation_method

        self.sigma_x = sigma_x

    def fit(
        self,
        x,
        t,
        x_dot=None,
        u=None,
        feature_names: Optional[list[str]] = None,
    ):
        """
        Fit an BINDy model.

        See :meth:`pysindy.SINDy.fit` for full parameter documentation.
        """

        # If derivatives are supplied, sigma_x does not define derivative-noise.
        if x_dot is not None:
            self.optimizer._sigma2 = self.sigma_x**2
            msg = (
                "BINDy: Noise is not propagated through the differentiation method. "
                "Assuming noise variance from specified sigma_x. "
                f"_sigma2 value used: {self.optimizer._sigma2}"
            )
            warnings.warn(msg, UserWarning)

            return super().fit(x, t, x_dot=x_dot, u=u, feature_names=feature_names)

        # Ensure we treat everything as multiple trajectories for
        # _sigma2 calculation.
        if not _check_multiple_trajectories(x, t, x_dot, u, None):
            x_list, t_list, _, _, _ = _adapt_to_multiple_trajectories(
                x, t, x_dot, u, None
            )
        else:
            x_list, t_list = x, t
        x_list = [standardize_shape(xi) for xi in x_list]
        t_list = [standardize_shape(ti) for ti in t_list]
        _validate_inputs(x_list, t_list, None, None, None)

        _sigma2_vals = []
        eps = float(np.finfo(float).eps)

        for ti in t_list:
            # Call TemporalNoisePropagation to compute an averaged _sigma2
            _sigma2_i = TemporalNoisePropagation(
                self.differentiation_method,
                ti,
                float(self.sigma_x),
            )
            _sigma2_vals.append(float(_sigma2_i))

        _sigma2_mean = float(np.mean(_sigma2_vals))
        _sigma2_mean = max(_sigma2_mean, eps)  # must be positive

        # If user provided a non-Bayesian optimizer, _sigma2
        # attribute may not exist. In that case,
        # we raise an error to avoid mathematically inconsistency
        # with the expectation of a Bayesian optimization.
        # NOTE: This is current commented out because checks are done
        # in the BINDy constructor has ensured that the optimizer is
        # an EvidenceGreedy instance.
        # If we later allow users to pass in other optimizers,
        # we should re-enable this check.
        #
        # if not hasattr(self.optimizer, "_sigma2"):
        #     raise AttributeError(
        #         "BINDy requires an optimizer with a "
        #         "'_sigma2' attribute. Got optimizer of type: "
        #         + type(self.optimizer).__name__
        #     )

        # Set _sigma2 on the underlying optimizer
        self.optimizer._sigma2 = _sigma2_mean

        # Now run the standard SINDy fitting pipeline.
        return super().fit(x, t, x_dot=x_dot, u=u, feature_names=feature_names)


def _zip_like_sequence(x, t):
    """Create an iterable like zip(x, t), but works if t is scalar.

    If t is an array, it is repeated for each x
    """
    if isinstance(t, Sequence):
        return zip(x, t)
    else:
        return product(x, [t])


def _check_multiple_trajectories(
    x: TrajectoryType,
    st_grid: Optional[TrajectoryType | float],
    x_dot: Optional[TrajectoryType],
    u: Optional[TrajectoryType],
    sample_weight: Optional[TrajectoryType] = None,
) -> bool:
    """Determine if data contains multiple trajectories

    Args:
        x: Samples from which to make predictions.
        st_grid: time points or spatiotemporal grid
        x_dot: Pre-computed derivatives of the samples.
        u: Control variables
        sample_weight: Optional, weights for sample importance

    Returns:
        whether data has multiple trajectories

    Raises:
        TypeError if data contains a mix of single/multiple trajectories
        ValueError if either data different numbers of trajectories

    """
    SequenceOrNone = Union[Sequence, None]
    mixed_trajectories = (
        isinstance(x, Sequence)
        and (
            not isinstance(x_dot, SequenceOrNone)
            or not isinstance(u, SequenceOrNone)
            or not isinstance(st_grid, (Sequence, float, int, NoneType))
        )
        or isinstance(st_grid, Sequence)
        and not isinstance(x, Sequence)
        or isinstance(x_dot, Sequence)
        and not isinstance(x, Sequence)
        or isinstance(u, Sequence)
        and not isinstance(x, Sequence)
        or isinstance(sample_weight, Sequence)
        and not isinstance(x, Sequence)
    )
    if mixed_trajectories:
        raise TypeError(
            "If x, t, x_dot, u, or other arguments are a Sequence of trajectories, all"
            " must be a Sequence of trajectories or None."
        )
    if isinstance(x, Sequence):
        matching_lengths = (
            (x_dot is None or len(x) == len(x_dot))
            and (u is None or len(x) == len(u))
            and (sample_weight is None or len(x) == len(sample_weight))
        )
        if not matching_lengths:
            raise ValueError(
                "x, x_dot, u or sample_weight have mismatched number of trajectories"
            )
        return True
    return False


def _adapt_to_multiple_trajectories(
    x: np.ndarray,
    t: Optional[float | np.ndarray],
    x_dot: Optional[np.ndarray],
    u: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray] = None,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    Optional[list[np.ndarray]],
    Optional[list[np.ndarray]],
    Optional[list[np.ndarray]],
]:
    """Adapt model data to that multiple_trajectories.

    Args:
        x: Samples from which to make predictions.
        t: Time step between samples or array of collection times.
        x_dot: Pre-computed derivatives of the samples.
        u: Control variables
        sample_weight: Optional, weights for sample importance

    Returns:
        Tuple of updated x, t, x_dot, u
    """
    lx = [x]
    if isinstance(t, np.ScalarType):
        if t <= 0:
            raise ValueError(
                "If t is a scalar, it must be a positive number representing"
                "the time step between samples."
            )
        dt = t
        if x.ndim < 2:
            raise TypeError(
                "Most arrays must be at least 2d."
                "See the tutorial for array shape conventions"
            )
        n_t = x.shape[-2]
        t_arr = np.arange(0, dt * n_t, dt).reshape((n_t, 1))
        lt = [t_arr]
    elif t is not None:
        lt = cast(list[np.ndarray], [t])
    else:
        lt = None
    lx_dot = [x_dot] if x_dot is not None else None
    lu = [u] if u is not None else None
    l_sample_weight = [sample_weight] if sample_weight is not None else None
    return lx, lt, lx_dot, lu, l_sample_weight


def standardize_shape(arr: np.ndarray) -> AxesArray:
    """Apply package-widestandard shape conventions"""
    if arr.ndim == 1:
        arr = np.reshape(arr, (-1, 1))
    arr = AxesArray(arr, comprehend_axes(arr))
    return arr


def _validate_inputs(x, t, x_dot, u, sample_weight=None) -> None:
    """Validate input types, reshape arrays, and label axes

    Broadly checks that all all arrays have the same spatiotemporal
    dimensions and everything has the
    """
    for xi, ti in _zip_like_sequence(x, t):
        validate_no_reshape(xi, ti)
    if x_dot is not None:
        for xdoti, ti in _zip_like_sequence(x_dot, t):
            validate_no_reshape(xdoti, ti)
    if u is not None:
        for ui, ti in _zip_like_sequence(u, t):
            validate_no_reshape(ui, ti)
    if sample_weight is not None:
        for wi, ti in _zip_like_sequence(sample_weight, t):
            # Sample weights are allowed to be 1D for sklearn compatibility,
            # but if that's not the case, let's remove this special case
            validate_no_reshape(np.reshape(wi, (-1, 1)), ti)
