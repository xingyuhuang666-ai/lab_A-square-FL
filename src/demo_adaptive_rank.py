"""Check the draft adaptive-rank formulas on hand-calculable CPU matrices."""

import math
from dataclasses import dataclass

import torch

from utils.digital_uplink import AdaptiveLayerState, encode_client_update


@dataclass
class LayerState:
    residual: torch.Tensor
    smoothed: float | None = None
    threshold: float = 0.90


def participate(delta, state):
    residuals = {'weight': state.residual}
    states = {'weight': AdaptiveLayerState(state.threshold, state.smoothed)}
    _, (stats,) = encode_client_update({'weight': delta}, {'weight'}, residuals, adaptive_states=states)
    residual, current = residuals['weight'], states['weight']
    trend = 0.0 if state.smoothed is None else current.smoothed - state.smoothed
    compensated = delta + state.residual
    assert residual.norm().item()**2 <= (1 - state.threshold) * compensated.norm().item()**2 + 1e-12
    return (LayerState(residual, current.smoothed, current.threshold),
            stats['candidate_rank'], stats['encoding'], stats['relative_residual'], trend)


def check_layer_isolation(delta, zero, expected_next):
    residuals, states = {'A': {}, 'B': {}}, {'A': {}, 'B': {}}
    layers = {'first', 'second'}
    encode_client_update({'first': delta, 'second': zero}, layers,
                         residuals['A'], adaptive_states=states['A'])
    saved = states['A'].copy()
    saved_residual = residuals['A']['first'].clone()
    assert math.isclose(saved['first'].threshold, expected_next)
    assert saved['second'].threshold == 0.80

    encode_client_update({'first': zero, 'second': delta}, layers,
                         residuals['B'], adaptive_states=states['B'])
    assert states['A'] == saved
    torch.testing.assert_close(residuals['A']['first'], saved_residual)
    assert states['B']['first'].threshold == 0.80
    assert math.isclose(states['B']['second'].threshold, expected_next)

    _, (first, second) = encode_client_update({'first': delta, 'second': delta}, layers,
                                             residuals['A'], adaptive_states=states['A'])
    assert first['candidate_rank'] == 3
    assert second['candidate_rank'] == 2


def main():
    torch.set_num_threads(1)
    delta = torch.diag(torch.tensor([4, 2, 1, 0, 0, 0, 0, 0], dtype=torch.float64))
    zero = torch.zeros_like(delta)
    clients = {'A': LayerState(zero), 'B': LayerState(zero)}
    expected_relative = 1 / (math.sqrt(21) + 1)
    expected_next = 0.90 + 0.50 * (expected_relative - 0.20)
    expected_smoothed = 0.80 * expected_relative
    expected_trend = expected_smoothed - expected_relative
    check_layer_isolation(delta, zero, expected_next)

    print('round client threshold rank mode     ||E||       q         s         trend     next')
    for round_number, client, update in [(1, 'A', delta), (2, 'B', zero), (3, 'A', delta)]:
        previous = clients[client]
        current, rank, mode, relative, trend = participate(update, previous)
        clients[client] = current
        print(f'{round_number:5} {client:6} {previous.threshold:.6f} {rank:4} {mode:8} '
              f'{current.residual.norm().item():.6f} {relative:.6f} {current.smoothed:.6f} '
              f'{trend: .6f} {current.threshold:.6f}')

        if round_number == 1:
            assert (rank, mode, trend) == (2, 'factors', 0.0)
            expected_residual = zero.clone()
            expected_residual[2, 2] = 1
            torch.testing.assert_close(current.residual, expected_residual)
            assert math.isclose(relative, expected_relative)
            assert math.isclose(current.smoothed, expected_relative)
            assert math.isclose(current.threshold, expected_next)
        elif round_number == 2:
            assert (rank, mode, relative, current.smoothed) == (0, 'zero', 0.0, 0.0)
            assert current.threshold == 0.80
        else:
            # A reuses its own state. Its compensated spectrum is now 4, 2, 2.
            assert math.isclose(previous.threshold, expected_next)
            assert (rank, mode, relative) == (3, 'factors', 0.0)
            assert math.isclose(current.smoothed, expected_smoothed)
            assert math.isclose(trend, expected_trend)
            assert math.isclose(current.threshold, 0.90 + 0.50 * (expected_smoothed - 0.20)
                                + 0.25 * expected_trend)

    _, rank, mode, _, _ = participate(delta, LayerState(zero, threshold=0.96))
    assert (rank, mode) == (3, 'factors')

    # A previous smoothed value of 1 gives s=0.8 and trend=-0.2 on a zero update.
    # The raw threshold is 1.15, so the upper bound must apply.
    current, _, _, relative, trend = participate(zero, LayerState(zero, smoothed=1.0))
    assert relative == 0.0
    assert math.isclose(current.smoothed, 0.80)
    assert math.isclose(trend, -0.20)
    assert current.threshold == 0.99

    dense = torch.diag(torch.tensor([4, 1], dtype=torch.float64))
    current, rank, mode, relative, _ = participate(dense, LayerState(torch.zeros_like(dense)))
    assert (rank, mode, relative) == (1, 'dense', 0.0)
    torch.testing.assert_close(current.residual, torch.zeros_like(dense))
    print('Checks passed: ranks, residual feedback, client rejoin, threshold bounds, zero, dense fallback.')


if __name__ == '__main__':
    main()
