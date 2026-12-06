"""Fourier networks, spatial windows and local phase parameters."""

from __future__ import annotations
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import pi
import copy
import math
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

BOUNDS = ((0.0, 1.0), (0.0, 1.0))


def _inverse_softplus(value: Tensor) -> Tensor:
    return value + torch.log(-torch.expm1(-value))


class FourierMLP(nn.Module):
    """Tanh hidden layers with Fourier inputs and tensor-product outputs."""

    def __init__(
        self,
        frequencies: Sequence[float],
        *,
        hidden_dim: int = 128,
        hidden_layers: int = 3,
        learnable_frequencies: bool = False,
        frequency_convention: str = "angular_physical",
        zero_output: bool = False,
        tensor_product_head: bool = False,
        frequency_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        initial = torch.as_tensor(frequencies, dtype=torch.get_default_dtype())
        if torch.any(initial <= 0):
            raise ValueError("All Fourier frequencies must be positive")
        self.learnable_frequencies = learnable_frequencies
        self.frequency_convention = frequency_convention
        self.tensor_product_head = tensor_product_head
        self.frequency_parameterization = frequency_parameterization
        if learnable_frequencies:
            raw = (
                torch.log(initial)
                if frequency_parameterization == "log"
                else _inverse_softplus(initial)
            )
            self.raw_frequencies = nn.Parameter(raw)
        else:
            self.register_buffer("fixed_frequencies", initial)

        input_dim = 2 + 4 * len(frequencies)
        layers: list[nn.Linear] = []
        previous = input_dim
        for _ in range(hidden_layers):
            layer = nn.Linear(previous, hidden_dim)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            previous = hidden_dim
        self.hidden = nn.ModuleList(layers)
        self.output = nn.Linear(previous, 1)
        if zero_output:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        else:
            nn.init.xavier_normal_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        if tensor_product_head:
            self.cross_output = nn.Linear(4 * len(frequencies) ** 2, 1, bias=False)
            nn.init.zeros_(self.cross_output.weight)
        else:
            self.cross_output = None

    @property
    def frequencies(self) -> Tensor:
        if self.learnable_frequencies:
            if self.frequency_parameterization == "log":
                return torch.exp(self.raw_frequencies)
            return F.softplus(self.raw_frequencies) + 1e-6
        return self.fixed_frequencies

    def phase_angles(
        self, physical_coordinates: Tensor, unit_coordinates: Tensor
    ) -> Tensor:
        phase_coordinates = (
            physical_coordinates
            if self.frequency_convention == "angular_physical"
            else unit_coordinates
        )
        multiplier = (
            1.0 if self.frequency_convention == "angular_physical" else 2.0 * pi
        )
        angles = (
            multiplier
            * phase_coordinates.unsqueeze(-1)
            * self.frequency_axes.view(1, 2, -1)
        )
        if hasattr(self, "phase_linear"):
            displacement = (phase_coordinates - self.phase_origin) / self.phase_length
            correction = (
                self.phase_linear * displacement
                + self.phase_quadratic * displacement.square()
            )
            angles = angles + correction.unsqueeze(-1)
        return angles

    @property
    def frequency_axes(self) -> Tensor:
        y = getattr(self, "axis_y_frequencies", self.frequencies)
        return torch.stack((self.frequencies, y))

    def forward(
        self,
        raw_coordinates: Tensor,
        physical_coordinates: Tensor,
        unit_coordinates: Tensor,
    ) -> Tensor:
        angles = self.phase_angles(physical_coordinates, unit_coordinates)
        sines = torch.sin(angles)
        cosines = torch.cos(angles)
        embedding = torch.cat((sines, cosines), dim=1).flatten(start_dim=1)
        hidden = torch.cat((raw_coordinates, embedding), dim=1)
        for layer in self.hidden:
            hidden = torch.tanh(layer(hidden))
        values = self.output(hidden)
        if self.cross_output is not None:
            sin_x, sin_y = sines[:, 0, :], sines[:, 1, :]
            cos_x, cos_y = cosines[:, 0, :], cosines[:, 1, :]
            products = torch.cat(
                (
                    torch.einsum("bi,bj->bij", sin_x, sin_y).flatten(start_dim=1),
                    torch.einsum("bi,bj->bij", sin_x, cos_y).flatten(start_dim=1),
                    torch.einsum("bi,bj->bij", cos_x, sin_y).flatten(start_dim=1),
                    torch.einsum("bi,bj->bij", cos_x, cos_y).flatten(start_dim=1),
                ),
                dim=1,
            )
            values = values + self.cross_output(products)
        return values

    def frequency_parameters(self) -> Iterable[nn.Parameter]:
        if self.learnable_frequencies:
            yield self.raw_frequencies

    def ordinary_parameters(self) -> Iterable[nn.Parameter]:
        frequency_ids = {id(parameter) for parameter in self.frequency_parameters()}
        for parameter in self.parameters():
            if id(parameter) not in frequency_ids:
                yield parameter


@dataclass(frozen=True)
class SubdomainSpec:
    lower: tuple[float, float]
    upper: tuple[float, float]
    transition: tuple[float, float]
    score: float
    cluster_size: int
    vertices: tuple[tuple[float, float], ...] | None = None
    decay: float = 20.0

    def as_dict(self) -> dict[str, object]:
        return {
            "lower": list(self.lower),
            "upper": list(self.upper),
            "transition": list(self.transition),
            "score": self.score,
            "cluster_size": self.cluster_size,
            "vertices": (
                [list(vertex) for vertex in self.vertices] if self.vertices else None
            ),
            "decay": self.decay,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "SubdomainSpec":
        return cls(
            lower=tuple(float(item) for item in value["lower"]),  # type: ignore[arg-type]
            upper=tuple(float(item) for item in value["upper"]),  # type: ignore[arg-type]
            transition=tuple(float(item) for item in value["transition"]),  # type: ignore[arg-type]
            score=float(value["score"]),
            cluster_size=int(value["cluster_size"]),
            vertices=(
                tuple(tuple(float(coordinate) for coordinate in vertex) for vertex in value["vertices"])  # type: ignore[arg-type]
                if value.get("vertices")
                else None
            ),
            decay=float(value.get("decay", 20.0)),
        )


def smootherstep(value: Tensor) -> Tensor:
    value = value.clamp(0.0, 1.0)
    return value.pow(3) * (value * (value * 6.0 - 15.0) + 10.0)


class LocalCorrection(nn.Module):
    def __init__(
        self,
        spec: SubdomainSpec,
        domain_bounds: Sequence[Sequence[float]],
        frequencies: Sequence[float],
        *,
        hidden_dim: int,
        hidden_layers: int,
        learnable_frequencies: bool,
        frequency_convention: str,
        tensor_product_head: bool,
        frequency_parameterization: str,
        local_architecture: str,
        residual_blocks: int,
        window_mode: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.window_mode = window_mode
        self.register_buffer(
            "lower", torch.tensor(spec.lower, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "upper", torch.tensor(spec.upper, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "transition", torch.tensor(spec.transition, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "domain_lower",
            torch.tensor(
                [item[0] for item in domain_bounds], dtype=torch.get_default_dtype()
            ),
        )
        self.register_buffer(
            "domain_upper",
            torch.tensor(
                [item[1] for item in domain_bounds], dtype=torch.get_default_dtype()
            ),
        )
        self.taper_lower = tuple(
            spec.lower[axis] > float(domain_bounds[axis][0]) + 1e-7 for axis in range(2)
        )
        self.taper_upper = tuple(
            spec.upper[axis] < float(domain_bounds[axis][1]) - 1e-7 for axis in range(2)
        )
        self.network = FourierMLP(
            frequencies,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            learnable_frequencies=learnable_frequencies,
            frequency_convention=frequency_convention,
            zero_output=True,
            tensor_product_head=tensor_product_head,
            frequency_parameterization=frequency_parameterization,
        )

    def window(self, coordinates: Tensor) -> Tensor:
        result = torch.ones(
            (coordinates.shape[0], 1),
            device=coordinates.device,
            dtype=coordinates.dtype,
        )
        for axis in range(2):
            axis_window = torch.ones_like(result)
            if self.taper_lower[axis]:
                left = (
                    coordinates[:, axis : axis + 1] - self.lower[axis]
                ) / self.transition[axis]
                axis_window = axis_window * smootherstep(left)
            if self.taper_upper[axis]:
                right = (
                    self.upper[axis] - coordinates[:, axis : axis + 1]
                ) / self.transition[axis]
                axis_window = axis_window * smootherstep(right)
            result = result * axis_window
        return result

    def forward(self, coordinates: Tensor, unit_coordinates: Tensor) -> Tensor:
        raw_local = 2.0 * (coordinates - self.lower) / (self.upper - self.lower) - 1.0
        correction = self.network(raw_local, coordinates, unit_coordinates)
        return self.window(coordinates) * correction


class SFDNN(nn.Module):
    def __init__(
        self,
        domain_bounds: Sequence[Sequence[float]],
        base_frequencies: Sequence[float],
        *,
        hidden_dim: int = 128,
        hidden_layers: int = 3,
        learnable_frequencies: bool = False,
        frequency_convention: str = "angular_physical",
        local_tensor_product_head: bool = False,
        frequency_parameterization: str = "softplus",
        local_architecture: str = "mlp",
        local_residual_blocks: int = 3,
        base_coordinate_input: str = "normalized",
        local_window: str = "compact",
    ) -> None:
        super().__init__()
        self.domain_bounds = tuple(
            tuple(float(value) for value in item) for item in domain_bounds
        )
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.learnable_frequencies = learnable_frequencies
        self.frequency_convention = frequency_convention
        self.local_tensor_product_head = local_tensor_product_head
        self.frequency_parameterization = frequency_parameterization
        self.local_architecture = local_architecture
        self.local_residual_blocks = local_residual_blocks
        self.base_coordinate_input = base_coordinate_input
        self.local_window = local_window
        self.register_buffer(
            "domain_lower",
            torch.tensor(
                [item[0] for item in domain_bounds], dtype=torch.get_default_dtype()
            ),
        )
        self.register_buffer(
            "domain_upper",
            torch.tensor(
                [item[1] for item in domain_bounds], dtype=torch.get_default_dtype()
            ),
        )
        self.base = FourierMLP(
            base_frequencies,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            learnable_frequencies=learnable_frequencies,
            frequency_convention=frequency_convention,
            frequency_parameterization=frequency_parameterization,
        )
        self.locals = nn.ModuleList()

    def normalized(self, coordinates: Tensor) -> tuple[Tensor, Tensor]:
        unit = (coordinates - self.domain_lower) / (
            self.domain_upper - self.domain_lower
        )
        raw = 2.0 * unit - 1.0
        return raw, unit

    def base_forward(self, coordinates: Tensor) -> Tensor:
        raw, unit = self.normalized(coordinates)
        base_input = coordinates if self.base_coordinate_input == "physical" else raw
        return self.base(base_input, coordinates, unit)

    def forward(self, coordinates: Tensor) -> Tensor:
        raw, unit = self.normalized(coordinates)
        base_input = coordinates if self.base_coordinate_input == "physical" else raw
        values = self.base(base_input, coordinates, unit)
        for local in self.locals:
            values = values + local(coordinates, unit)
        return values

    def add_subdomains(
        self, specs: Sequence[SubdomainSpec], frequencies: Sequence[float]
    ) -> None:
        if self.locals:
            raise RuntimeError("Subdomains have already been added")
        for spec in specs:
            local = LocalCorrection(
                spec,
                self.domain_bounds,
                frequencies,
                hidden_dim=self.hidden_dim,
                hidden_layers=self.hidden_layers,
                learnable_frequencies=self.learnable_frequencies,
                frequency_convention=self.frequency_convention,
                tensor_product_head=self.local_tensor_product_head,
                frequency_parameterization=self.frequency_parameterization,
                local_architecture=self.local_architecture,
                residual_blocks=self.local_residual_blocks,
                window_mode=self.local_window,
            ).to(device=self.domain_lower.device, dtype=self.domain_lower.dtype)
            self.locals.append(local)

    @property
    def subdomain_specs(self) -> list[SubdomainSpec]:
        return [local.spec for local in self.locals]

    def parameter_count(self, *, trainable_only: bool = False) -> int:
        parameters = (
            (parameter for parameter in self.parameters() if parameter.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(parameter.numel() for parameter in parameters)
