"""Host caching and device activation for PyTorch models and adapters.

- :class:`ModelCache` uses :class:`ModelSpec` and :class:`AdapterSpec` to cache
  resources and coordinate model activation.
- :class:`ModelStore` and :class:`ModelStoreSpec` hold reusable flat host
  backing that binds to compatible models with :class:`OffloadConfig`.
- :class:`ModelOffloader` provides direct control over one bound model's
  lifecycle, including whole-model uploads, block streaming, runtime
  :meth:`~ModelOffloader.set_vram_budget` resizing, and
  :meth:`~ModelOffloader.no_record_trace` for speculative passes.
- :class:`SlotSchema`, :class:`FieldSpec`, :class:`ExpertSlabPool`,
  :class:`ExpertWave`, :class:`ExpertPoolStats`, and
  :class:`DeviceTransferContext` provide standalone native-dtype MoE expert
  slab caching/wave streaming with dynamic resizing and reusable per-device
  async transfer streams.
- :class:`ResourceCache` and :class:`ObjectSpec` support other cached resources.
- :class:`Adapter` holds reusable model updates applied at CUDA activation.
- :class:`LazyStateDict`, :class:`FileRef`, :class:`FileBackedTensor`,
  :class:`QuantizedCheckpointTensor`, and :data:`host_pin_manager` provide handle-free
  checkpoint backing and host transfer controls.
- :class:`MpsWeights` materializes frozen CPU models on Apple MPS.

Each API's docstring owns its contract. The
`README <https://github.com/Boffee/piper-offload/blob/main/README.md>`_
provides installation, a working example, and links to the caller guides.
The `development guide
<https://github.com/Boffee/piper-offload/blob/main/docs/development.md>`_
maps implementation ownership and extension points.
"""

from ._host_registration import HostRegistrationError
from ._host_weights import StateDictValue, requires_activation
from .adapter import Adapter, AdapterStrength
from .block_compile import BlockCompileConfig
from .checkpoint import (
    CheckpointError,
    LazyStateDict,
)
from .checkpoint_tensor import CheckpointTensor
from .device_transfer import DeviceTransferContext
from .expert_slab_pool import (
    ExpertPoolStats,
    ExpertSlabPool,
    ExpertWave,
    FieldSpec,
    SlotSchema,
)
from .file_tensor import FileBackedTensor, FileRef
from .model_cache import ModelCache
from .model_offloader import ModelOffloader, ModelRuntimeFailedError, ModelRuntimeInUseError
from .model_store import EntrySchema, ModelStore
from .mps_weights import MpsWeights
from .offload_config import OffloadConfig, auto_offload_paths
from .pin_manager import PinLease, PinManager, PinStats, host_pin_manager, transfer_
from .protocols import (
    ResourceBinding,
    ResourceSpec,
    ResourceStore,
)
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor
from .resource_cache import (
    CacheError,
    DuplicateResourceKeyError,
    EvictionCandidate,
    EvictionContext,
    EvictionPolicy,
    EvictionPolicyError,
    LRUEvictionPolicy,
    ResourceCache,
    ResourceCachedError,
    ResourceInfo,
    ResourceLeasedError,
    ResourceNotRegisteredError,
    ResourceTooLargeError,
)
from .resource_specs import AdapterSpec, ModelSpec, ModelStoreSpec, ObjectSpec
from .seeding import derive_seed

__all__ = [
    "Adapter",
    "AdapterSpec",
    "AdapterStrength",
    "BlockCompileConfig",
    "CacheError",
    "CheckpointError",
    "CheckpointTensor",
    "DeviceTransferContext",
    "DuplicateResourceKeyError",
    "EntrySchema",
    "EvictionCandidate",
    "EvictionContext",
    "EvictionPolicy",
    "EvictionPolicyError",
    "ExpertPoolStats",
    "ExpertSlabPool",
    "ExpertWave",
    "FieldSpec",
    "FileBackedTensor",
    "FileRef",
    "HostRegistrationError",
    "LRUEvictionPolicy",
    "LazyStateDict",
    "ModelCache",
    "ModelOffloader",
    "ModelRuntimeFailedError",
    "ModelRuntimeInUseError",
    "ModelSpec",
    "ModelStore",
    "ModelStoreSpec",
    "MpsWeights",
    "ObjectSpec",
    "OffloadConfig",
    "PinLease",
    "PinManager",
    "PinStats",
    "QuantizedCheckpointTensor",
    "ResourceBinding",
    "ResourceCache",
    "ResourceCachedError",
    "ResourceInfo",
    "ResourceLeasedError",
    "ResourceNotRegisteredError",
    "ResourceSpec",
    "ResourceStore",
    "ResourceTooLargeError",
    "SlotSchema",
    "StateDictValue",
    "auto_offload_paths",
    "derive_seed",
    "host_pin_manager",
    "requires_activation",
    "transfer_",
]
