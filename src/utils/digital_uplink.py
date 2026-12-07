"""Encode model updates for the noiseless digital uplink simulation."""

import struct
from dataclasses import dataclass
from typing import Optional

import torch


DENSE, FACTORS, ZERO = range(3)
MODE_NAMES = ('dense', 'factors', 'zero')
RANK_HEADER = struct.Struct('<I')


def _tensor_bytes(tensor):
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    return flat.view(torch.uint8).numpy().tobytes()


def _read_tensor(payload, shape, template):
    if not payload:
        return template.new_empty(shape)
    return torch.frombuffer(bytearray(payload), dtype=template.dtype).reshape(shape).to(template.device)


def encode_dense(tensor):
    return bytes([DENSE]) + _tensor_bytes(tensor)


def encode_low_rank(tensor, *, threshold=None, fixed_rank=None, strict_energy=False):
    """Return the payload and candidate rank before any dense fallback."""
    if (threshold is None) == (fixed_rank is None):
        raise ValueError('Specify exactly one of threshold or fixed_rank')
    if torch.count_nonzero(tensor).item() == 0:
        return bytes([ZERO]), 0

    rows = tensor.shape[0]
    cols = tensor.numel() // rows
    matrix = tensor.reshape(rows, cols)
    if matrix.dtype in (torch.float16, torch.bfloat16):
        matrix = matrix.float()

    if fixed_rank is not None:
        rank = min(fixed_rank, rows, cols)
    else:
        u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        energy = (singular / singular[0]).square().cumsum(dim=0)
        cutoff = torch.searchsorted(energy, threshold * energy[-1], right=strict_energy)
        rank = min(int(cutoff.item()) + 1, singular.numel())

    # Both encodings carry a one-byte tag. Factors additionally carry the rank.
    factor_size = RANK_HEADER.size + rank * (rows + cols) * tensor.element_size()
    if factor_size >= tensor.numel() * tensor.element_size():
        return encode_dense(tensor), rank

    if fixed_rank is not None:
        u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    left = u[:, :rank] * singular[:rank]
    right = vh[:rank, :]
    payload = (
        bytes([FACTORS]) + RANK_HEADER.pack(rank)
        + _tensor_bytes(left.to(tensor.dtype)) + _tensor_bytes(right.to(tensor.dtype))
    )
    return payload, rank


def decode_update(payload, template):
    """Reconstruct a payload using the model's shared shape and dtype."""
    mode = payload[0]
    if mode == ZERO:
        return torch.zeros_like(template)
    if mode == DENSE:
        return _read_tensor(payload[1:], template.shape, template)
    if mode != FACTORS:
        raise ValueError(f'Unknown update encoding: {mode}')

    rank = RANK_HEADER.unpack_from(payload, 1)[0]
    rows = template.shape[0]
    cols = template.numel() // rows
    start = 1 + RANK_HEADER.size
    split = start + rows * rank * template.element_size()
    left = _read_tensor(payload[start:split], (rows, rank), template)
    right = _read_tensor(payload[split:], (rank, cols), template)
    if template.dtype in (torch.float16, torch.bfloat16):
        left, right = left.float(), right.float()
    return (left @ right).reshape(template.shape).to(template.dtype)


@dataclass
class AdaptiveLayerState:
    threshold: float = 0.90
    smoothed: Optional[float] = None


def encode_client_update(delta, compressible, residuals, *, threshold=None, fixed_rank=None,
                         adaptive_states=None):
    """Encode one client's update using dictionaries owned by that client."""
    if adaptive_states is not None and (threshold is not None or fixed_rank is not None):
        raise ValueError('Adaptive state selects the threshold for each layer')
    payloads, stats = {}, []
    for name, update in delta.items():
        if name not in compressible:
            payloads[name] = encode_dense(update)
            continue

        previous = residuals.get(name)
        compensated = update if previous is None else update + previous
        state = None if adaptive_states is None else adaptive_states.get(name, AdaptiveLayerState())
        layer_threshold = threshold if state is None else state.threshold
        payload, rank = encode_low_rank(compensated, threshold=layer_threshold, fixed_rank=fixed_rank)
        # Use the decoded bytes, including any dense fallback, for feedback.
        residual = compensated - decode_update(payload, update)
        residuals[name] = residual
        norm = residual.norm().item()
        relative = norm / max(update.norm().item() + norm, 1e-12)
        if state is not None:
            if state.smoothed is None:
                smoothed, trend = relative, 0.0
            else:
                smoothed = 0.80 * state.smoothed + 0.20 * relative
                trend = smoothed - state.smoothed
            next_threshold = min(0.99, max(0.80, 0.90 + 0.50 * (smoothed - 0.20) + 0.25 * trend))
            adaptive_states[name] = AdaptiveLayerState(next_threshold, smoothed)
        payloads[name] = payload
        layer_stats = {
            'layer': name,
            'candidate_rank': rank,
            'encoding': MODE_NAMES[payload[0]],
            'uplink_bytes': len(payload),
            'relative_residual': relative,
        }
        if state is not None:
            layer_stats.update(
                energy_threshold=layer_threshold,
                smoothed_residual=smoothed,
                residual_trend=trend,
                next_threshold=next_threshold,
            )
        stats.append(layer_stats)
    return payloads, stats


def fedkd_threshold(round_number, total_rounds, warmup_rounds, start, end):
    """Interpolate between the first and final compression rounds."""
    if total_rounds - warmup_rounds <= 1:
        return start
    progress = (round_number - warmup_rounds - 1) / (total_rounds - warmup_rounds - 1)
    return start + (end - start) * progress
