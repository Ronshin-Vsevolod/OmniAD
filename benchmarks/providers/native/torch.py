"""CPU/CUDA reconstruction pipelines with MSE, Adam and quantile calibration.

LSTM reconstructs the last point of each window; the convolutional network
reconstructs the entire image. Both share one training and scoring loop.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class _LSTM(nn.Module):  # type: ignore[misc]
    def __init__(self, features: int, hidden: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(features, hidden, batch_first=True)
        self.linear = nn.Linear(hidden, features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(x)
        return cast(torch.Tensor, self.linear(sequence[:, -1, :]))


def _autoencoder(channels: int, hidden: int) -> nn.Module:
    mid = max(hidden // 2, 4)
    return nn.Sequential(
        nn.Conv2d(channels, mid, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid, hidden, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(
            hidden,
            mid,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
        ),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(
            mid,
            channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
        ),
        nn.Sigmoid(),
    )


class NativeTorchDetector:
    """Shared training and inference for a concrete reconstruction task."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        contamination: float = 0.1,
        random_state: int | None = None,
        device: str = "cpu",
        score_metric: str = "mse",
        threshold_strategy: str = "quantile",
    ) -> None:
        self.device = torch.device(device)
        if score_metric != "mse" or threshold_strategy != "quantile":
            raise ValueError("This baseline supports MSE and quantile only")
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.contamination = contamination
        self.seed = random_state
        self.model: Any = None
        self.threshold = 0.0

    @property
    def backend_model(self) -> Any:
        """Expose the fitted PyTorch module to the benchmark workload."""
        return self.model

    def _input(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return np.asarray(X, dtype=np.float32)

    def _build_model(self, X: npt.NDArray[Any]) -> nn.Module:
        raise NotImplementedError

    def _target(self, batch: torch.Tensor) -> torch.Tensor:
        return batch

    def fit(self, X: npt.NDArray[Any]) -> None:
        X = self._input(X)
        generator = None
        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            generator = torch.Generator().manual_seed(self.seed)
        self.model = self._build_model(X).to(self.device)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X)),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
        )
        criterion = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                loss = criterion(self.model(batch), self._target(batch))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.threshold = float(
            np.quantile(self._score_prepared(X), 1 - self.contamination)
        )

    def predict_score(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return self._score_prepared(self._input(X))

    def _score_prepared(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        self.model.eval()
        tensor = torch.from_numpy(X)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(X), self.batch_size):
                batch = tensor[start : start + self.batch_size].to(self.device)
                error = (self._target(batch) - self.model(batch)) ** 2
                dims = tuple(range(1, error.ndim))
                scores.append(error.mean(dim=dims).cpu().numpy())
        return np.concatenate(scores)

    def predict(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return (self.predict_score(X) > self.threshold).astype(int)


class NativeLSTM(NativeTorchDetector):
    """Reconstruct the final point of stride-one time windows."""

    def __init__(
        self,
        *,
        window_size: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.window_size = window_size

    def _input(self, X: npt.NDArray[Any]) -> npt.NDArray[Any]:
        X = super()._input(X)
        if X.ndim == 3:
            return X
        windows = np.lib.stride_tricks.sliding_window_view(X, self.window_size, axis=0)
        return windows.transpose(0, 2, 1).copy()

    def _build_model(self, X: npt.NDArray[Any]) -> nn.Module:
        return _LSTM(X.shape[-1], self.hidden_dim)

    def _target(self, batch: torch.Tensor) -> torch.Tensor:
        return batch[:, -1, :]


class NativeConvAutoencoder(NativeTorchDetector):
    """Reconstruct images in their original CHW representation."""

    def _build_model(self, X: npt.NDArray[Any]) -> nn.Module:
        return _autoencoder(X.shape[1], self.hidden_dim)
