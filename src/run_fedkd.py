"""Run a paired FedKD or FedAvg experiment on local MNIST data."""

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch
from torch import nn
from torchvision.datasets import MNIST

from models.fedkd import client_gradients
from models.Nets import MLP
from utils.averaging import FedAvg
from utils.digital_uplink import FACTORS, decode_update, encode_dense, encode_low_rank, fedkd_threshold
from utils.options import FEDKD_RESULTS_ROOT


MODES = ('fedavg_large', 'fedavg_small', 'fedkd_dense', 'fedkd')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, default='fedkd')
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parents[1] / 'data' / 'mnist')
    parser.add_argument('--output-root', type=Path, default=FEDKD_RESULTS_ROOT / 'reproduction',
                        help='directory for run logs (defaults to progress/fedkd/result/reproduction)')
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--clients', type=int, default=4)
    parser.add_argument('--train-limit', type=int, default=2048)
    parser.add_argument('--test-limit', type=int, default=1024)
    parser.add_argument('--evaluation-split', choices=('validation', 'test'), default='test')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--mentor-width', type=int, default=200)
    parser.add_argument('--student-width', type=int, default=48)
    parser.add_argument('--lr', type=float, default=0.10)
    parser.add_argument('--mentor-lr', type=float, help='private mentor and projection learning rate (defaults to --lr)')
    parser.add_argument('--lr-end-factor', type=float, default=0.25,
                        help='final learning rate as a fraction of the initial rate')
    parser.add_argument('--partition', choices=('iid', 'label_skew'), default='label_skew')
    parser.add_argument('--label-skew', type=float, default=0.6, help='fraction preferentially assigned by label')
    parser.add_argument('--threshold-start', type=float, default=0.95)
    parser.add_argument('--threshold-end', type=float, default=0.99)
    parser.add_argument('--device', default='cpu', help='cpu or a CUDA device such as cuda:0')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    if min(args.rounds, args.eval_every, args.clients, args.batch_size, args.cpu_threads) < 1:
        parser.error('rounds, evaluation interval, clients, batch size and CPU threads must be positive')
    if not args.clients <= args.train_limit <= 60000 or not args.clients <= args.test_limit <= 10000:
        parser.error('data limits must cover the number of clients and fit the MNIST splits')
    if args.evaluation_split == 'validation' and args.train_limit + args.test_limit > 60000:
        parser.error('training and validation both come from the 60000 MNIST training samples')
    if args.mentor_lr is None:
        args.mentor_lr = args.lr
    valid_rates = all(math.isfinite(rate) and rate > 0 for rate in (args.lr, args.mentor_lr))
    if not 0 < args.student_width < args.mentor_width or not valid_rates:
        parser.error('require 0 < student width < mentor width and positive learning rates')
    if not 0 < args.lr_end_factor <= 1:
        parser.error('require 0 < learning rate end factor <= 1')
    if not 0 <= args.label_skew < 1 or not 0 < args.threshold_start <= args.threshold_end <= 1:
        parser.error('require 0 <= label skew < 1 and 0 < threshold start <= threshold end <= 1')
    return args


def load_clients(args, train, seed):
    """Create disjoint client splits, with the same label preference in train and test."""
    use_validation = not train and args.evaluation_split == 'validation'
    dataset = MNIST(str(args.data_root), train=train or use_validation, download=False)
    limit = args.train_limit if train else args.test_limit
    generator = torch.Generator().manual_seed(seed)
    selection = torch.Generator().manual_seed(args.seed if use_validation else seed)
    order = torch.randperm(len(dataset), generator=selection)
    indices = order[-limit:] if use_validation else order[:limit]
    if args.partition == 'iid':
        groups = indices.tensor_split(args.clients)
    else:
        private = [[] for _ in range(args.clients)]
        shared = []
        labels = dataset.targets[indices]
        for label in range(10):
            label_indices = indices[labels == label]
            split = int(args.label_skew * len(label_indices))
            owners = range(label % args.clients, args.clients, 10)
            for owner, portion in zip(owners, label_indices[:split].tensor_split(len(owners))):
                private[owner].append(portion)
            shared.append(label_indices[split:])
        pool = torch.cat(shared)
        parts = pool[torch.randperm(len(pool), generator=generator)].tensor_split(args.clients)
        groups = [torch.cat([parts[client], *private[client]]) for client in range(args.clients)]
    if any(not len(group) for group in groups):
        raise ValueError('Some clients have no samples. Increase the data limit or reduce label skew.')

    result = []
    for group in groups:
        images = dataset.data[group].unsqueeze(1).to(args.device, dtype=torch.float32)
        images.div_(255).sub_(0.1307).div_(0.3081)
        result.append((images, dataset.targets[group].to(args.device)))
    return result


def transmit_gradients(gradients, threshold):
    """Encode and decode one uplink or downlink message, then count wire bytes."""
    reconstructed, payload_bytes, factor_layers = {}, 0, 0
    for name, gradient in gradients.items():
        if threshold is not None and gradient.ndim >= 2:
            payload, _ = encode_low_rank(gradient, threshold=threshold, strict_energy=True)
        else:
            payload = encode_dense(gradient)
        reconstructed[name] = decode_update(payload, gradient)
        payload_bytes += len(payload)
        factor_layers += payload[0] == FACTORS
    return reconstructed, payload_bytes, factor_layers


@torch.no_grad()
def correct_predictions(model, images, labels, batch_size):
    model.eval()
    return sum((model(x).argmax(dim=1) == y).sum().item()
               for x, y in zip(images.split(batch_size), labels.split(batch_size)))


def accuracy(shared, mentors, clients, batch_size):
    count = sum(len(labels) for _, labels in clients)
    shared_hits = sum(correct_predictions(shared, *data, batch_size) for data in clients)
    if not mentors:
        return 100 * shared_hits / count, None
    mentor_hits = sum(correct_predictions(mentor, *data, batch_size)
                      for mentor, data in zip(mentors, clients))
    return 100 * shared_hits / count, 100 * mentor_hits / count


@torch.no_grad()
def apply_update(model, gradients, lr):
    for name, parameter in model.named_parameters():
        parameter.add_(gradients[name], alpha=-lr)


def run(args):
    torch.set_num_threads(args.cpu_threads)
    train_clients = load_clients(args, train=True, seed=args.seed)
    test_clients = load_clients(args, train=False, seed=args.seed + 1)
    torch.manual_seed(args.seed)
    large = MLP(784, args.mentor_width, 10, dropout=0).to(args.device)
    small = MLP(784, args.student_width, 10, dropout=0).to(args.device)
    shared = large if args.mode == 'fedavg_large' else small
    mentors, projections, optimizers = [], [], []
    if args.mode in ('fedkd', 'fedkd_dense'):
        for _ in train_clients:
            mentor = copy.deepcopy(large)
            projection = nn.Linear(args.student_width, args.mentor_width, bias=False).to(args.device)
            mentors.append(mentor)
            projections.append(projection)
            optimizers.append(torch.optim.SGD([*mentor.parameters(), *projection.parameters()], lr=args.mentor_lr))

    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f'{args.mode}_seed{args.seed}_', dir=args.output_root))
    with (output / 'config.json').open('w', encoding='utf-8') as config:
        json.dump(dict(vars(args), train_counts=[len(y) for _, y in train_clients],
                       test_counts=[len(y) for _, y in test_clients],
                       train_label_counts=[y.bincount(minlength=10).tolist() for _, y in train_clients],
                       test_label_counts=[y.bincount(minlength=10).tolist() for _, y in test_clients]),
                  config, indent=2, default=str)
    print(f'Results: {output.resolve()}', flush=True)

    generator = torch.Generator().manual_seed(args.seed + 2)
    cumulative_up, cumulative_down = 0, 0
    started = perf_counter()
    columns = ('round', 'shared_accuracy', 'mentor_accuracy', 'energy_threshold', 'uplink_bytes', 'downlink_bytes',
               'cumulative_uplink_bytes', 'cumulative_downlink_bytes', 'cumulative_total_bytes',
               'uplink_factor_layers', 'downlink_factor_layers', 'shared_lr', 'elapsed_seconds')
    with (output / 'rounds.csv').open('w', newline='', encoding='utf-8') as log:
        writer = csv.writer(log)
        writer.writerow(columns)
        writer.writerow([0, *accuracy(shared, mentors, test_clients, args.batch_size), None, 0, 0, 0, 0, 0,
                         0, 0, None, 0])
        for round_number in range(1, args.rounds + 1):
            progress = (round_number - 1) / max(args.rounds - 1, 1)
            multiplier = args.lr_end_factor + (1 - args.lr_end_factor) * (1 + math.cos(math.pi * progress)) / 2
            shared_lr = args.lr * multiplier
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group['lr'] = args.mentor_lr * multiplier
            threshold = None
            if args.mode == 'fedkd':
                threshold = fedkd_threshold(round_number, args.rounds, 0, args.threshold_start, args.threshold_end)
            uploads, uplink, uplink_factors = [], 0, 0
            for client, (images, labels) in enumerate(train_clients):
                order = torch.randperm(len(labels), generator=generator).to(args.device)
                if mentors:
                    gradients = client_gradients(shared, images, labels, args.batch_size, order,
                                                 mentor=mentors[client], projection=projections[client],
                                                 local_optimizer=optimizers[client])
                else:
                    gradients = client_gradients(shared, images, labels, args.batch_size, order)
                decoded, sent, factor_count = transmit_gradients(gradients, threshold)
                uploads.append(decoded)
                uplink += sent
                uplink_factors += factor_count

            # All clients start at the same weights, so one decoded broadcast gives one shared state.
            decoded, message_bytes, downlink_factors = transmit_gradients(FedAvg(uploads), threshold)
            apply_update(shared, decoded, shared_lr)
            downlink = message_bytes * args.clients
            cumulative_up += uplink
            cumulative_down += downlink
            shared_acc, mentor_acc = None, None
            if round_number % args.eval_every == 0 or round_number == args.rounds:
                shared_acc, mentor_acc = accuracy(shared, mentors, test_clients, args.batch_size)
                mentor_summary = f', mentor {mentor_acc:.2f}%' if mentor_acc is not None else ''
                print(f'Round {round_number}: shared {shared_acc:.2f}%{mentor_summary}, '
                      f'total {cumulative_up + cumulative_down:,} bytes', flush=True)
            writer.writerow([round_number, shared_acc, mentor_acc, threshold, uplink, downlink, cumulative_up,
                             cumulative_down, cumulative_up + cumulative_down, uplink_factors, downlink_factors,
                             shared_lr, round(perf_counter() - started, 3)])
            log.flush()
    return output


if __name__ == '__main__':
    run(parse_args())
