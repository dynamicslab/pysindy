import numpy as np
import pytest

import pysindy
from pysindy import _core


@pytest.fixture
def fitted_ode():
    time = np.linspace(0, 1, 11)
    states = np.exp(-time)[:, np.newaxis]
    model = pysindy.SINDy().fit(states, t=time, x_dot=-states)
    return model, states[0], time


def test_simulate_reports_a_nonfinite_solver_state(monkeypatch, fitted_ode):
    def nonfinite_step(rhs, time_span, initial_state, **kwargs):
        rhs(time_span[0], np.full_like(initial_state, np.inf))

    monkeypatch.setattr(_core, "solve_ivp", nonfinite_step)
    model, initial_state, time = fitted_ode
    with pytest.raises(pysindy.SimulationError, match="non-finite state") as error:
        model.simulate(initial_state, time)

    assert isinstance(error.value.__cause__, ValueError)


def test_simulate_keeps_a_solver_argument_error(fitted_ode):
    model, initial_state, time = fitted_ode
    with pytest.raises(ValueError) as error:
        model.simulate(initial_state, time, integrator_kws={"method": "invalid"})

    assert type(error.value) is ValueError


def test_simulate_keeps_a_prediction_error_for_a_finite_state(monkeypatch, fitted_ode):
    model, initial_state, time = fitted_ode

    def invalid_prediction(state):
        raise ValueError("invalid prediction")

    monkeypatch.setattr(model, "predict", invalid_prediction)
    with pytest.raises(ValueError, match="invalid prediction") as error:
        model.simulate(initial_state, time, integrator_kws={"method": "RK45"})

    assert type(error.value) is ValueError
