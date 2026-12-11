
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

from compressai.entropy_models import GaussianConditional, EntropyModel

from compressai._CXX import pmf_to_quantized_cdf as _pmf_to_quantized_cdf
from compressai.ops import LowerBound

class DeltaGaussianConditional(EntropyModel):
    def __init__(
        self,
        scale_table: Optional[Union[List, Tuple]],
        weight_table: Optional[Union[List, Tuple]],
        *args: Any,
        scale_bound: float = 0.11,
        weight_bound: float = 2e-9,
        tail_mass: float = 1e-9,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        
        if not isinstance(scale_table, (type(None), list, tuple)):
            raise ValueError(f'Invalid type for scale_table "{type(scale_table)}"')
        
        if isinstance(scale_table, (list, tuple)) and len(scale_table) < 1:
            raise ValueError(f'Invalid scale_table length "{len(scale_table)}"')
        
        if scale_table and (
            scale_table != sorted(scale_table) or any(s <= 0 for s in scale_table)
        ):
            raise ValueError(f'Invalid scale_table "({scale_table})"')
        
        if not isinstance(weight_table, (type(None), list, tuple)):
            raise ValueError(f'Invalid type for weight_table "{type(scale_table)}"')
        
        if isinstance(weight_table, (list, tuple)) and len(weight_table) < 1:
            raise ValueError(f'Invalid weight_table length "{len(weight_table)}"')
        
        if weight_table and (
            weight_table != sorted(weight_table) or any(w <= 0 for w in weight_table) or any(w > 1 for w in weight_table)
        ):
            raise ValueError(f'Invalid weight_table "({weight_table})"')
        
        self.tail_mass = float(tail_mass)
        if scale_bound is None and scale_table:
            scale_bound = self.scale_table[0]
        if scale_bound <= 0:
            raise ValueError("Invalid parameters")
        self.lower_bound_scale = LowerBound(scale_bound)
        
        if weight_bound is None and weight_table:
            weight_bound = self.weight_table[0]
        if weight_bound <= 0:
            raise ValueError("Invalid parameters")
        self.lower_bound_weight = LowerBound(weight_bound)
        
        self.register_buffer(
            "scale_table",
            self._prepare_table(scale_table) if scale_table else torch.Tensor(),
        )
        
        self.register_buffer(
            "scale_bound",
            torch.Tensor([float(scale_bound)]) if scale_bound is not None else None,
        )
        
        self.register_buffer(
            "weight_table",
            self._prepare_table(weight_table) if weight_table else torch.Tensor(),
        )
        
        self.register_buffer(
            "weight_bound",
            torch.Tensor([float(weight_bound)]) if weight_bound is not None else None,
        )
        
    @staticmethod
    def _prepare_table(table):
        return torch.Tensor(tuple(float(t) for t in table))
    
    @staticmethod
    def _ramp(inputs):
        return torch.where(torch.le(inputs, -0.5), 0., torch.where(torch.ge(inputs, 0.5), 1., inputs+0.5))
    
    def _standardized_cumulative(self, inputs: Tensor, weights: Tensor) -> Tensor:
        half = float(0.5)
        const = float(-(2**-0.5))
        return weights * half * torch.erfc(const * inputs) + (1-weights) * self._ramp(inputs)
    
    @staticmethod
    def _standardized_quantile(quantile, weights):
        return torch.tensor(scipy.stats.norm.ppf(quantile / weights.cpu()), dtype=torch.float32, device=weights.device)
    
    def update_tables(self, scale_table, weight_table, force=False):
        if self._offset.numel() > 0 and not force:
            return False
        device = self.scale_table.device
        self.scale_table = self._prepare_table(scale_table).to(device)
        self.weight_table = self._prepare_table(weight_table).to(device)
        self.update()
        return True         
    
    def update(self):
        multiplier = -self._standardized_quantile(self.tail_mass / 2, self.weight_table)
        pmf_center = torch.ceil(torch.matmul(self.scale_table.unsqueeze(-1), multiplier.unsqueeze(0))).int()
        pmf_length = 2 * pmf_center + 1
        max_length = torch.max(pmf_length).item()
        
        device = pmf_center.device
        samples = torch.abs(
            torch.arange(max_length, device=device).int() - pmf_center[:, :, None]
        ).float().flatten(0, 1)
        samples_scale = self.scale_table.float().repeat_interleave(len(self.weight_table)).unsqueeze(-1)
        samples_weights = self.weight_table.float().repeat(len(self.scale_table)).unsqueeze(-1)
        upper = self._standardized_cumulative((0.5 - samples) / samples_scale, samples_weights)
        lower = self._standardized_cumulative((-0.5 - samples) / samples_scale, samples_weights)
        pmf = upper - lower
        
        tail_mass = 2 * lower[:, :1]
        
        pmf = pmf
        tail_mass = tail_mass
        pmf_length = pmf_length.flatten(0, 1)
        pmf_center = pmf_center.flatten(0, 1)
        
        quantized_cdf = torch.Tensor(len(pmf_length), max_length+2)
        quantized_cdf = self._pmf_to_cdf(pmf, tail_mass, pmf_length, max_length)
        self._quantized_cdf = quantized_cdf
        self._offset = -pmf_center
        self._cdf_length = pmf_length + 2
        
    def _likelihood(
        self, inputs: Tensor, scales: Tensor, means: Tensor, weights: Tensor
    ) -> Tensor:
        half = float(0.5)
        
        values = inputs - means
        scales = self.lower_bound_scale(scales)
        weights = self.lower_bound_weight(weights)
        
        values = torch.abs(values)
        upper = self._standardized_cumulative((half - values) / scales, weights)
        lower = self._standardized_cumulative((-half - values) / scales, weights)
        likelihood = upper - lower
        return likelihood
    
    def forward(
        self,
        inputs: Tensor,
        scales: Tensor,
        means: Tensor,
        weights: Tensor,
        training: Optional[bool] = None,
    ) -> Tuple[Tensor, Tensor]:
        if training is None:
            training = self.training
        outputs = self.quantize(inputs, "noise" if training else "dequantize", means)
        likelihood = self._likelihood(outputs, scales, means, weights)
        if self.use_likelihood_bound:
            likelihood = self.likelihood_lower_bound(likelihood)
        return outputs, likelihood
    
    def build_indexes(self, scales: Tensor, weights: Tensor) -> Tensor:
        scales = self.lower_bound_scale(scales)
        weights = self.lower_bound_weight(weights)
        indexes_s = scales.new_full(scales.size(), len(self.scale_table) - 1).int()
        for s in self.scale_table[:-1]:
            indexes_s -= (scales <= s).int()
        indexes_w = weights.new_full(weights.size(), len(self.weight_table) - 1).int()
        for w in self.weight_table[:-1]:
            indexes_w -= (weights <= w).int()
        indexes = indexes_s * len(self.weight_table) + indexes_w
        return indexes