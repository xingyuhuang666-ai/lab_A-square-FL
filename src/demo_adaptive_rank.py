"""Check the draft adaptive-rank formulas on hand-calculable CPU matrices."""

import math
from dataclasses import dataclass

import torch


@dataclass
class LayerState:
    residual: torch.Tensor
    smoothed: float | None = None
    threshold: float = 0.90


def participate(delta, state):
    compensated = delta + state.residual
    if torch.count_nonzero(compensated).item() == 0:
        rank, mode, decoded = 0, 'zero', torch.zeros_like(compensated)
    else:
        u, singular, vh = torch.linalg.svd(compensated, full_matrices=False)
        energy = singular.square().cumsum(dim=0)
        rank = int(torch.searchsorted(energy, state.threshold * energy[-1]).item()) + 1
        # Count payloads with the same mode tag and a matrix shape known at both ends.
        if rank * sum(compensated.shape) >= compensated.numel():
            mode, decoded = 'dense', compensated
        else:
            mode = 'factors'
            decoded = (u[:, :rank] * singular[:rank]) @ vh[:rank, :]

    residual = compensated - decoded
    residual_norm = residual.norm().item()
    relative = residual_norm / max(delta.norm().item() + residual_norm, 1e-12)
    if state.smoothed is None:
        smoothed, trend = relative, 0.0
    else:
        smoothed = 0.80 * state.smoothed + 0.20 * relative
        trend = smoothed - state.smoothed
    next_threshold = min(0.99, max(0.80, 0.90 + 0.50 * (smoothed - 0.20) + 0.25 * trend))
    assert residual_norm**2 <= (1 - state.threshold) * compensated.norm().item()**2 + 1e-12
    return LayerState(residual, smoothed, next_threshold), rank, mode, relative, trend


def main():
    torch.set_num_threads(1)
    delta = torch.diag(torch.tensor([4, 2, 1, 0, 0, 0, 0, 0], dtype=torch.float64))
    zero = torch.zeros_like(delta)
    clients = {'A': LayerState(zero), 'B': LayerState(zero)}
    expected_relative = 1 / (math.sqrt(21) + 1)
    expected_next = 0.90 + 0.50 * (expected_relative - 0.20)
    expected_smoothed = 0.80 * expected_relative
    expected_trend = expected_smoothed - expected_relative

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
    dense = torch.diag(torch.tensor([4, 1], dtype=torch.float64))
    current, rank, mode, relative, _ = participate(dense, LayerState(torch.zeros_like(dense)))
    assert (rank, mode, relative) == (1, 'dense', 0.0)
    torch.testing.assert_close(current.residual, torch.zeros_like(dense))
    print('Checks passed: thresholds 0.90 and 0.96, residual feedback, client rejoin, zero, dense fallback.')


if __name__ == '__main__':
    main()
