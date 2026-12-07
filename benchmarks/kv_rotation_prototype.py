"""CPU/GPU PyTorch reference sweep for one GQA group or one MLA layer."""

import argparse
import json
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Codec:
    active: int
    bits: int
    group: int

    def groups(self, x):
        return x[..., : self.active].split(self.group, dim=-1)


def ranges(x, codec):
    return [3 * (group.square().mean() + 1e-12).sqrt() for group in codec.groups(x)]


def soft_objective(z, inverse, metric, codec):
    reconstructed = []
    crest_penalty = z.new_zeros(())
    for group, radius in zip(codec.groups(z), ranges(z, codec)):
        step = 2 * radius / (2**codec.bits - 1)
        thresholds = torch.arange(2**codec.bits - 1, device=z.device, dtype=z.dtype)
        thresholds = -radius + (thresholds + 0.5) * step
        probability = torch.sigmoid((group.unsqueeze(-1) - thresholds) / (0.25 * step))
        reconstructed.append(-radius + step * probability.sum(dim=-1))
        crest_penalty = crest_penalty + F.relu(group.abs() / radius - 4 / 3).square().mean()
    y = F.pad(torch.cat(reconstructed, dim=-1), (0, z.shape[-1] - codec.active))
    error = inverse(z - y)
    tail = z[:, codec.active :].square().sum() / z.shape[0]
    return (error @ metric * error).sum() / z.shape[0] + 0.01 * tail + 0.001 * crest_penalty


def orthogonal_start(metric, x):
    covariance = x.T @ x / x.shape[0]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    root = (eigenvectors * eigenvalues.clamp_min(0).sqrt()) @ eigenvectors.T
    eig_matrix = root @ metric @ root
    eig_matrix = (eig_matrix + eig_matrix.T) / 2
    basis = torch.linalg.eigh(eig_matrix).eigenvectors.flip(-1)
    signs = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
    signs[-1] = torch.sign(torch.linalg.det(basis))
    return basis * signs


def cayley(x, metric, codec, start, iterations):
    rotation = start
    identity = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    for _ in range(iterations):
        current = rotation.detach().requires_grad_()
        loss = soft_objective(x @ current, lambda z, basis=current: z @ basis.T, metric, codec)
        (gradient,) = torch.autograd.grad(loss, current)
        with torch.no_grad():
            skew = (gradient @ current.T - current @ gradient.T) / 2
            slope = skew.square().sum().item()
            if slope < 1e-14:
                break
            for attempt in range(12):
                step = 0.5**attempt
                trial = torch.linalg.solve(identity + step * skew / 2, (identity - step * skew / 2) @ current)
                trial_loss = soft_objective(x @ trial, lambda z, basis=trial: z @ basis.T, metric, codec)
                if trial_loss.item() <= loss.item() - 1e-4 * step * slope:
                    rotation = trial
                    break
            else:
                break
    return rotation.detach()


def givens(x, pairs, angles, inverse=False):
    columns = list(x.unbind(dim=-1))
    indices = range(len(pairs) - 1, -1, -1) if inverse else range(len(pairs))
    cosines = angles.cos().unbind()
    sines = (angles.sin() * (-1 if inverse else 1)).unbind()
    for index in indices:
        i, j = pairs[index]
        a, b = columns[i], columns[j]
        c, s = cosines[index], sines[index]
        columns[i], columns[j] = c * a + s * b, -s * a + c * b
    return torch.stack(columns, dim=-1)


def fit_givens(x, metric, codec, start, iterations):
    active = codec.active
    d = x.shape[1]
    pair_count = min(active, d - active, 4)
    pairs = [(i, i + 1) for i in range(0, active - 1, 2)]
    pairs += [(active - 1 - i, active + i) for i in range(pair_count)]
    if not pairs:
        return start
    angles = x.new_zeros(len(pairs))
    caps = x.new_full((len(pairs),), math.pi / 4)
    if pair_count:
        caps[-pair_count:] = math.pi / 12
    base = x @ start
    base_metric = start.T @ metric @ start

    def objective(a):
        return soft_objective(givens(base, pairs, a), lambda z: givens(z, pairs, a, inverse=True), base_metric, codec)

    for _ in range(iterations):
        current = angles.detach().requires_grad_()
        loss = objective(current)
        (gradient,) = torch.autograd.grad(loss, current)
        with torch.no_grad():
            for attempt in range(12):
                trial = (current - 0.5**attempt * gradient).clamp(-caps, caps)
                direction = trial - current
                if direction.square().sum().item() < 1e-14:
                    return givens(start, pairs, angles)
                if objective(trial).item() <= loss.item() + 1e-4 * (gradient @ direction).item():
                    angles = trial
                    break
            else:
                break
    return givens(start, pairs, angles)


def fwht(x):
    width = x.shape[-1]
    stride = 1
    while stride < width:
        paired = x.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = paired.unbind(dim=-2)
        x = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return x / math.sqrt(width)


def block_hadamard(x, active, block_cap):
    columns = []
    for start, stop in ((0, active), (active, x.shape[-1])):
        while start < stop:
            width = 2 ** (min(block_cap, stop - start).bit_length() - 1)
            columns.append(fwht(x[..., start : start + width]))
            start += width
    return torch.cat(columns, dim=-1)


def pack_codes(codes, bits):
    """Use one byte-aligned bit stream per row and group, low bit first."""
    n, width = codes.shape
    offsets = torch.arange(width, device=codes.device) * bits
    byte = offsets // 8
    shift = offsets % 8
    data = torch.zeros(n, (width * bits + 7) // 8 + 1, dtype=torch.int32, device=codes.device)
    shifted = codes.to(torch.int32) << shift.to(torch.int32)
    data.scatter_add_(1, byte.expand(n, -1), shifted & 255)
    data.scatter_add_(1, (byte + 1).expand(n, -1), shifted >> 8)
    return data[:, :-1].to(torch.uint8).contiguous()


def unpack_codes(payload, width, bits):
    offsets = torch.arange(width, device=payload.device) * bits
    byte = offsets // 8
    data = F.pad(payload.to(torch.int32), (0, 1))
    word = data[:, byte] | (data[:, byte + 1] << 8)
    return (word >> (offsets % 8)) & (2**bits - 1)


def hard_codec(train, x, codec):
    if codec.bits == 16:
        payload = x[:, : codec.active].to(torch.float16).contiguous()
        decoded = F.pad(payload.to(x.dtype), (0, x.shape[1] - codec.active))
        return decoded, payload.nbytes, 0
    decoded = []
    payload_bytes = 0
    scale_bytes = 0
    for group, radius in zip(codec.groups(x), ranges(train, codec)):
        step = (2 * radius / (2**codec.bits - 1)).clamp(2**-14, 65504).to(torch.float16)
        scale = step.to(x.dtype)
        mid = (2**codec.bits - 1) / 2
        codes = (group / scale + mid).round().clamp(0, 2**codec.bits - 1)
        codes = codes.to(torch.int32)
        payload = pack_codes(codes, codec.bits)
        decoded.append((unpack_codes(payload, group.shape[1], codec.bits) - mid) * scale)
        payload_bytes += payload.nbytes
        scale_bytes += step.nbytes
    return F.pad(torch.cat(decoded, dim=-1), (0, x.shape[1] - codec.active)), payload_bytes, scale_bytes


def synthetic(arch, n, d, seed):
    gen = torch.Generator().manual_seed(seed)
    mixing = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(7))).Q
    profile = torch.exp(-torch.linspace(0, 3, d))
    key = (torch.randn(n, d, generator=gen) * profile) @ mixing.T
    key[::37] *= 3
    heads = 4
    query = ((torch.randn(heads, n, d, generator=gen) * profile.sqrt()) @ mixing.T) / math.sqrt(d)
    if arch == "gqa":
        return {"key": key, "query": query, "value": torch.randn(n, d, generator=gen)}
    position_width = max(2, d // 4)
    value_map = torch.randn(heads, d, max(2, d // 2), generator=torch.Generator().manual_seed(8)) / math.sqrt(d)
    return {
        "key": key,
        "query": query,
        "value_map": value_map,
        "pos_key": torch.randn(n, position_width, generator=gen),
        "pos_query": torch.randn(heads, n, position_width, generator=gen) / math.sqrt(d),
    }


def pair_metrics(trace, key, side, max_rows, query_tile):
    n = key.shape[0]
    rows = torch.linspace(0, n - 1, min(n, max_rows), device=key.device).round().long()
    tokens = torch.arange(n, device=key.device)
    pos_query = trace.get("pos_query")
    key_error = 0.0
    position_error = 0.0
    logit_error = 0.0
    out_error = 0.0
    pairs = 0
    out_elements = 0
    for rows_batch in rows.split(query_tile):
        valid = tokens <= rows_batch[:, None]
        queries = trace["query"][:, rows_batch, :]
        baseline = queries @ trace["key"].T
        quantized = queries @ key.T
        delta = quantized - baseline
        key_error += delta.square().masked_fill(~valid, 0).sum().item()
        if pos_query is None:
            reference_value = trace["value"]
            quantized_value = side
        else:
            position_queries = pos_query[:, rows_batch, :]
            reference_position = position_queries @ trace["pos_key"].T
            quantized_position = position_queries @ side.T
            position_delta = quantized_position - reference_position
            position_error += position_delta.square().masked_fill(~valid, 0).sum().item()
            baseline = baseline + reference_position
            quantized = quantized + quantized_position
        logit_error += (quantized - baseline).square().masked_fill(~valid, 0).sum().item()
        reference_probs = baseline.masked_fill(~valid, -torch.inf).softmax(dim=-1)
        quantized_probs = quantized.masked_fill(~valid, -torch.inf).softmax(dim=-1)
        if pos_query is None:
            output_delta = quantized_probs @ quantized_value - reference_probs @ reference_value
        else:
            output_delta = (quantized_probs @ key - reference_probs @ trace["key"]) @ trace["value_map"]
        out_error += output_delta.square().sum().item()
        out_elements += output_delta.numel()
        pairs += valid.sum().item() * queries.shape[0]
    return key_error, position_error, logit_error, out_error, pairs, out_elements


def sweep(arch, train, evaluation, args):
    x = torch.cat([trace["key"] for trace in train])
    d = x.shape[-1]
    queries = torch.cat([trace["query"].flatten(0, 1) for trace in train])
    metric = queries.T @ queries / queries.shape[0]
    if arch == "mla":
        value_map = train[0]["value_map"]
        value_metric = (value_map @ value_map.transpose(-1, -2)).mean(0)
        metric = metric + 0.1 * value_metric * metric.trace() / value_metric.trace().clamp_min(1e-12)
    spectral = orthogonal_start(metric, x)
    identity = torch.eye(d, device=x.device, dtype=x.dtype)
    side_field = "value" if arch == "gqa" else "pos_key"
    side_train = torch.cat([trace[side_field] for trace in train])
    side_width = side_train.shape[-1]
    side = Codec(side_width, args.side_bits, args.group)
    fp_side = Codec(side_width, 16, args.group)
    extra = {c.bits: [hard_codec(side_train, t[side_field], c) for t in evaluation] for c in (side, fp_side)}
    stored_elements = sum(t["key"].shape[0] * (d + side_width) for t in evaluation)
    key_elements = sum(t["key"].numel() for t in evaluation)
    results = []

    def evaluate(name, rotation, codec, side_bits):
        ortho_error = (rotation.T @ rotation - identity).abs().max().item()
        if ortho_error > 5e-4:
            raise RuntimeError(f"{name} produced a non-orthogonal matrix with error {ortho_error}")
        key_train = x @ rotation
        metrics = [0.0] * 6
        key_bytes = 0
        side_bytes = 0
        tail_power = 0.0
        peaks = x.new_zeros(len(codec.groups(x)))
        powers = torch.zeros_like(peaks)
        group_sizes = [g.shape[1] for g in codec.groups(x)]
        rows = 0
        for i, trace in enumerate(evaluation):
            rotated = trace["key"] @ rotation
            active_groups = codec.groups(rotated)
            peaks = torch.maximum(peaks, torch.stack([g.abs().amax() for g in active_groups]))
            powers += torch.stack([g.square().sum() for g in active_groups])
            tail_power += rotated[:, codec.active :].square().sum().item()
            rows += rotated.shape[0]
            decoded, payload, metadata = hard_codec(key_train, rotated, codec)
            side_decoded, side_payload, side_metadata = extra[side_bits][i]
            key_bytes += payload + (metadata if i == 0 else 0)
            side_bytes += side_payload + (side_metadata if i == 0 else 0)
            error = pair_metrics(trace, decoded @ rotation.T, side_decoded, args.eval_queries, args.query_tile)
            metrics = [a + b for a, b in zip(metrics, error)]
        key_error, position_error, logit_error, out_error, pairs, out_elements = metrics
        rms = (powers / (rows * x.new_tensor(group_sizes))).sqrt()
        max_crest = (peaks / rms.clamp_min(1e-12)).max().item()
        results.append(
            {
                "architecture": arch,
                "method": name,
                "active": codec.active,
                "bits": codec.bits,
                "side_bits": side_bits,
                "key_bpe": 8 * key_bytes / key_elements,
                "cache_bpe": 8 * (key_bytes + side_bytes) / stored_elements,
                "content_logit_mse": key_error / pairs,
                "logit_mse": logit_error / pairs,
                "positional_logit_mse": position_error / pairs if arch == "mla" else None,
                "attention_output_mse": out_error / out_elements,
                "evaluated_pairs": int(pairs),
                "raw_tail_power_per_row": tail_power / rows,
                "max_group_crest_factor": max_crest,
                "orthogonality_error": ortho_error,
            }
        )

    evaluate("fp16", identity, Codec(d, 16, args.group), 16)
    for k in sorted({min(d, max(1, round(d * fraction))) for fraction in args.active}):
        for bits in args.bits:
            codec = Codec(k, bits, args.group)
            candidates = {
                "identity": identity,
                "spectral": spectral,
                "full_hadamard": block_hadamard(identity, d, d),
                "spectral_block_hadamard": block_hadamard(spectral, k, args.group),
                "cayley": cayley(x, metric, codec, spectral, args.steps),
                "givens": fit_givens(x, metric, codec, spectral, args.steps),
            }
            for name, rotation in candidates.items():
                evaluate(name, rotation, codec, args.side_bits)
    lowest_mse = math.inf
    for row in sorted(results, key=lambda row: (row["cache_bpe"], row["logit_mse"])):
        row["pareto"] = row["logit_mse"] < lowest_mse
        lowest_mse = min(lowest_mse, row["logit_mse"])
    return results


def telemetry_summary(path):
    from vllm_ascend.attention.kv_importance_telemetry import load_kv_importance  # noqa: PLC0415

    artifact = load_kv_importance(path)
    metadata = artifact["metadata"]
    metadata["token_counts"] = {name: int(count) for name, count in metadata["token_counts"].items()}
    layers = {}
    for name, layer in artifact["layers"].items():
        result = {}
        for label, vectors, values in (
            ("query", layer["U_Q"], layer["eigvals_Q"]),
            ("logit", layer["U_sym"], layer["eigvals_sym"]),
        ):
            error = torch.linalg.matrix_norm(vectors.mT @ vectors - torch.eye(vectors.size(-1), dtype=vectors.dtype))
            if not torch.all(error < 1e-5) or not torch.all(values[..., :-1] >= values[..., 1:]):
                raise ValueError(f"{name} has an invalid {label} basis")
            result[label] = {
                "orthogonality_error": error.tolist(),
                **{metric: tensor.tolist() for metric, tensor in layer["summary"][label].items()},
            }
        layers[name] = result
    return {"metadata": metadata, "layers": layers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("gqa", "mla", "both"), default="both")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trace", help="torch.save bundle with calibration and evaluation lists")
    source.add_argument("--telemetry", help="KV importance .pt artifact for spectral analysis")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", type=int, default=512, help="tokens per synthetic split")
    parser.add_argument("--dim", type=int, default=32, help="synthetic feature width")
    parser.add_argument("--bits", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3])
    parser.add_argument("--side-bits", type=int, choices=(2, 3, 4, 16), default=4)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--active", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--eval-queries", type=int, default=128)
    parser.add_argument("--query-tile", type=int, default=32, help="maximum query rows per scoring tile")
    parser.add_argument("--output", help="optional JSON output file")
    args = parser.parse_args()
    if min(args.tokens, args.dim, args.group, args.eval_queries, args.query_tile) < 1 or args.steps < 0:
        parser.error("sizes must be positive and steps must be nonnegative")
    if any(not 0 < fraction <= 1 for fraction in args.active):
        parser.error("active fractions must lie in (0, 1]")
    if args.trace and args.arch == "both":
        parser.error("select one architecture when passing a trace")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    architectures = ("gqa", "mla") if args.arch == "both" else (args.arch,)
    if args.telemetry:
        results = telemetry_summary(args.telemetry)
    else:
        results = []
        for arch in architectures:
            if args.trace:
                bundle = torch.load(args.trace, map_location="cpu", weights_only=True)
            else:
                bundle = {
                    split: [synthetic(arch, args.tokens, args.dim, seed)]
                    for split, seed in (("calibration", 101), ("evaluation", 202))
                }
            train, evaluation = (
                [
                    {key: value.to(device=args.device, dtype=torch.float32) for key, value in trace.items()}
                    for trace in bundle[split]
                ]
                for split in ("calibration", "evaluation")
            )
            results.extend(sweep(arch, train, evaluation, args))
    output = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
