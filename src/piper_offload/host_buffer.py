"""Per-buffer CPU or handle-free file storage primitive."""

from dataclasses import dataclass
from typing import Self

import torch

from .file_tensor import FileBackedTensor
from .pin_manager import HostSource
from .tensor_adapters import capture_host_tensor, contiguous_strides


@dataclass(slots=True, eq=False)
class HostBuffer:
    """Host storage for one registered buffer."""

    tensor: HostSource
    target_layout: tuple[object, ...]

    @classmethod
    def capture(cls, buffer: torch.Tensor) -> Self:
        """Capture contiguous pageable CPU backing, retaining compatible storage."""
        tensor = capture_host_tensor(
            buffer,
            memory_format=torch.contiguous_format,
        )
        return cls(
            tensor=tensor,
            target_layout=cls.target_layout_for(tensor),
        )

    @classmethod
    def from_file_tensor(cls, source: FileBackedTensor) -> Self:
        """Wrap a contiguous :class:`FileBackedTensor` without reading disk."""
        if not isinstance(source, FileBackedTensor):
            raise TypeError(
                f"HostBuffer.from_file_tensor requires FileBackedTensor, got {type(source).__name__}."
            )
        return cls(
            tensor=source,
            target_layout=(source.shape, contiguous_strides(source.shape), source.dtype, torch.strided),
        )

    @classmethod
    def from_source(cls, source: HostSource) -> Self:
        """Build a :class:`HostBuffer` from a CPU tensor or :class:`FileBackedTensor`."""
        if isinstance(source, FileBackedTensor):
            return cls.from_file_tensor(source)
        return cls.capture(source)

    @staticmethod
    def target_layout_for(buffer: torch.Tensor) -> tuple[object, ...]:
        """Opaque target-compatibility layout for ``buffer``."""
        return (
            tuple(buffer.shape),
            tuple(buffer.stride()),
            buffer.dtype,
            buffer.layout,
        )

    @staticmethod
    def bind_layout_for(buffer: torch.Tensor) -> tuple[object, ...]:
        """Opaque bind-compatibility layout for ``buffer``.

        ``dtype`` and ``stride`` are excluded: binding replaces the module's
        buffer with the normalized contiguous host or resting meta tensor, so
        placeholder dtype and layout strides carry no constraint past wrapper
        type, shape, and layout (mirrors :meth:`HostParam.accepts_bind_target`).
        Including ``type(buffer)`` rejects mismatched tensor wrappers such as
        ``DTensor`` buffers against a plain-tensor store.
        """
        return (
            type(buffer),
            tuple(buffer.shape),
            buffer.layout,
        )

    def bind_layout(self) -> tuple[object, ...]:
        """Opaque bind-compatibility layout for this host buffer."""
        if isinstance(self.tensor, torch.Tensor):
            return self.bind_layout_for(self.tensor)
        return (torch.Tensor, self.tensor.shape, torch.strided)

    @property
    def is_file_backed(self) -> bool:
        """Whether this buffer reads its bytes from a :class:`FileBackedTensor`."""
        return isinstance(self.tensor, FileBackedTensor)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.tensor.shape)

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def cache_bytes(self) -> int:
        return self.tensor.nbytes

    def resting_tensor(self) -> torch.Tensor:
        """Return the CPU tensor or lightweight resting ``meta`` placeholder."""
        if isinstance(self.tensor, torch.Tensor):
            return self.tensor
        with torch.inference_mode(False):
            return torch.empty(self.tensor.shape, dtype=self.tensor.dtype, device="meta")

    def materialize_cpu(self) -> torch.Tensor:
        """Return CPU backing, reading from disk on demand for file-backed buffers."""
        if isinstance(self.tensor, torch.Tensor):
            return self.tensor
        return self.tensor.read_cpu()

    def allocate_gpu(self, device: torch.device) -> torch.Tensor:
        """Allocate contiguous target buffer storage on ``device``."""
        if isinstance(self.tensor, torch.Tensor):
            return torch.empty_like(self.tensor, device=device)
        return torch.empty(self.tensor.shape, dtype=self.tensor.dtype, device=device)

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return the existing backing tensor or :class:`FileBackedTensor`, preserving aliases."""
        return (self.tensor,)


__all__ = ["HostBuffer"]
