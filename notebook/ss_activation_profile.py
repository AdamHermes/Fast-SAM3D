"""Sample the floating-point SS projections that the benchmark quantizes."""

import torch

from sam3d_objects.model.ss_quantization import dense_ss_projections


def channel_range(peaks):
    median = torch.quantile(peaks, 0.5).item()
    p99 = torch.quantile(peaks, 0.99).item()
    return p99 / median if median > 0 else None


class ActivationStats:
    def __init__(self):
        self.calls = 0

    def observe(self, tensor):
        rows = tensor.detach().reshape(-1, tensor.shape[-1])
        values = rows[::max(1, (len(rows) + 31) // 32)].float()
        if not values.numel():
            return
        peaks = values.abs().amax(dim=0)
        energy = values.square().sum()
        count = values.numel()
        outliers = (values.abs() > 6 * (energy / count).sqrt()).sum()
        if self.calls == 0:
            self.peaks, self.energy, self.count, self.outliers = peaks, energy, count, outliers
        else:
            self.peaks = torch.maximum(self.peaks, peaks)
            self.energy += energy
            self.count += count
            self.outliers += outliers
        self.calls += 1

    def metrics(self, prefix):
        if not self.calls:
            return {}
        rms = (self.energy.item() / self.count) ** 0.5
        return {
            f"{prefix}_max_over_rms": self.peaks.max().item() / rms if rms else None,
            f"{prefix}_channel_p99_over_median": channel_range(self.peaks),
            f"{prefix}_pct_above_6rms": 100 * self.outliers.item() / self.count,
        }


class SSActivationProfile:
    def __init__(self, generator):
        self.stats = [(name, layer, ActivationStats(), ActivationStats())
                      for name, layer in dense_ss_projections(generator)]
        if not self.stats:
            raise ValueError("Activation profiling requires floating-point SS projections")
        self.hooks = []

    def __enter__(self):
        for _, layer, inputs, outputs in self.stats:
            self.hooks.append(layer.register_forward_hook(self.make_hook(inputs, outputs)))
        return self

    def __exit__(self, *args):
        for hook in self.hooks:
            hook.remove()

    @staticmethod
    def make_hook(inputs, outputs):
        def observe(_module, args, result):
            inputs.observe(args[0])
            outputs.observe(result)
        return observe

    def rows(self):
        rows = []
        for name, layer, inputs, outputs in self.stats:
            weight = layer.weight.detach().float()
            peaks = weight.abs().amax(dim=0)
            rms = weight.square().mean().sqrt().item()
            rows.append({
                "layer": name, "calls": inputs.calls,
                "weight_max_over_rms": peaks.max().item() / rms if rms else None,
                "weight_input_channel_p99_over_median": channel_range(peaks),
                **inputs.metrics("input"), **outputs.metrics("output"),
            })
        return rows
