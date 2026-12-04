"""Unbounded, versioned experience capability layers and honest readiness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from dihong.core.composition import CompositionError


class CapabilityError(CompositionError):
    pass


@dataclass(frozen=True)
class CapabilityLayer:
    capability_id: str
    task_family: str
    intent: str
    input_modalities: tuple[str, ...]
    output_object: str
    required_operators: tuple[str, ...]
    natural_structures: tuple[str, ...]
    quality_gates: tuple[str, ...]
    knowledge_domains: tuple[str, ...] = field(default_factory=tuple)
    donor_refs: tuple[str, ...] = field(default_factory=tuple)
    needs_semantic_adapter: bool = True
    needs_experience_training: bool = True
    version: str = "v1"

    def __post_init__(self) -> None:
        required = (self.capability_id, self.task_family, self.intent, self.output_object, self.version)
        if not all(required) or not self.input_modalities or not self.required_operators or not self.natural_structures:
            raise CapabilityError("a capability layer needs identity, task contract, modalities, operators and natural structures")
        if "task_oracle" not in self.quality_gates:
            raise CapabilityError("every capability layer requires a task_oracle quality gate")
        for field_name in ("input_modalities", "required_operators", "natural_structures", "quality_gates", "knowledge_domains", "donor_refs"):
            values = tuple(getattr(self, field_name))
            if len(set(values)) != len(values):
                raise CapabilityError(f"duplicate entries in {field_name}")
            object.__setattr__(self, field_name, values)

    @property
    def reference(self) -> str:
        return f"{self.capability_id}@{self.version}"


class ExperienceCapabilityCatalog:
    """A dynamic catalog: readiness is assessed per layer, never inferred from count."""

    def __init__(self, available_operators: Iterable[str]) -> None:
        self.available_operators = frozenset(available_operators)
        self._layers: dict[tuple[str, str], CapabilityLayer] = {}
        self._latest: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._latest)

    def register(self, layer: CapabilityLayer, *, supersedes: str = "") -> CapabilityLayer:
        key = (layer.capability_id, layer.version)
        if key in self._layers:
            raise CapabilityError("duplicate capability layer version")
        latest = self._latest.get(layer.capability_id)
        if latest is not None and supersedes != latest:
            raise CapabilityError("a newer capability layer must supersede the current version")
        if latest is None and supersedes:
            raise CapabilityError("a new capability cannot supersede a missing version")
        self._layers[key] = layer
        self._latest[layer.capability_id] = layer.version
        return layer

    def get(self, capability_id: str, version: str | None = None) -> CapabilityLayer:
        selected = version or self._latest.get(capability_id)
        if selected is None or (capability_id, selected) not in self._layers:
            raise CapabilityError(f"unknown capability layer: {capability_id}")
        return self._layers[(capability_id, selected)]

    def assess(self, capability_id: str, *, real_task_validated: bool = False) -> dict[str, object]:
        layer = self.get(capability_id)
        missing = tuple(operator for operator in layer.required_operators if operator not in self.available_operators)
        operator_ready = not missing
        parameter_donor_available = bool(layer.donor_refs)
        semantic_adapter_ready = not layer.needs_semantic_adapter
        experience_trained = not layer.needs_experience_training
        return {
            "capability": layer.reference,
            "task_family": layer.task_family,
            "intent": layer.intent,
            "operator_ready": operator_ready,
            "missing_operators": list(missing),
            "parameter_donor_available": parameter_donor_available,
            "donor_refs": list(layer.donor_refs),
            "semantic_adapter_ready": semantic_adapter_ready,
            "experience_trained": experience_trained,
            "real_task_validated": bool(real_task_validated),
            "native_task_ready": all((operator_ready, parameter_donor_available, semantic_adapter_ready, experience_trained, real_task_validated)),
            "scope": "small_shape_primitives" if operator_ready else "declared_only",
        }

    def search(self, query: str = "", *, modality: str = "") -> tuple[CapabilityLayer, ...]:
        terms = tuple(term for term in query.lower().split() if term)
        matches = []
        for capability_id, version in self._latest.items():
            layer = self._layers[(capability_id, version)]
            text = f"{layer.capability_id} {layer.task_family} {layer.intent}".lower()
            if terms and not all(term in text for term in terms):
                continue
            if modality and modality not in layer.input_modalities:
                continue
            matches.append(layer)
        return tuple(sorted(matches, key=lambda layer: layer.capability_id))

    def snapshot(self) -> dict[str, object]:
        layers = [self.assess(capability_id) for capability_id in sorted(self._latest)]
        return {
            "layer_count": len(layers),
            "fixed_layer_limit": None,
            "operator_ready_layers": sum(bool(layer["operator_ready"]) for layer in layers),
            "native_task_ready_layers": sum(bool(layer["native_task_ready"]) for layer in layers),
            "layers": layers,
        }


def _layer(
    capability_id: str,
    family: str,
    intent: str,
    modalities: tuple[str, ...],
    output: str,
    operators: tuple[str, ...],
    structures: tuple[str, ...],
    *gates: str,
) -> CapabilityLayer:
    return CapabilityLayer(
        capability_id, family, intent, modalities, output, operators, structures,
        ("task_oracle", *gates),
    )


def default_capability_layers() -> tuple[CapabilityLayer, ...]:
    """Initial capability contracts, not a ceiling and not trained-quality evidence."""

    return (
        _layer("language.generation", "language", "text generation and reasoning", ("text",), "tokens", ("embedding", "attention", "rms_norm", "swiglu", "rope_interleaved", "linear", "categorical"), ("token embeddings", "attention heads", "SwiGLU row blocks", "LM head"), "exact_math", "quality_suite"),
        _layer("language.encoding", "language", "text representation", ("text",), "embeddings", ("embedding", "attention", "rms_norm", "linear"), ("token embeddings", "attention heads", "FFN row blocks"), "representation_alignment"),
        _layer("vision.understanding", "multimodal", "image representation", ("image",), "visual embeddings", ("conv2d", "layer_norm", "attention", "gelu", "linear"), ("patch projection", "vision blocks", "image projection"), "visual_alignment"),
        _layer("multimodal.grounded_qa", "multimodal", "image or video question answering", ("text", "image", "video"), "tokens", ("conv2d", "attention", "layer_norm", "embedding", "linear", "categorical"), ("temporal patches", "cross-modal projection", "language blocks"), "temporal_alignment", "grounding"),
        _layer("document.structure", "multimodal", "document and region understanding", ("image", "text"), "structured document", ("conv2d", "attention", "linear", "detection_nms"), ("visual blocks", "region heads", "text decoder"), "schema_exactness", "writeback_exactness"),
        _layer("image.generation", "generation", "text to image and image editing", ("text", "image"), "image latent", ("conv2d", "attention", "rms_norm", "diffusion_euler_step"), ("DiT blocks", "time-text conditioning", "VAE"), "latent_roundtrip", "image_quality"),
        _layer("video.generation", "generation", "text or image to video", ("text", "image"), "video latents", ("conv2d", "attention", "rms_norm", "diffusion_euler_step"), ("temporal DiT blocks", "cross attention", "video VAE"), "temporal_consistency", "long_rollout_drift"),
        _layer("speech.recognition", "speech", "speech to text", ("audio",), "tokens and timestamps", ("conv2d", "attention", "ctc_greedy", "categorical"), ("acoustic encoder", "decoder blocks"), "word_error_rate", "streaming_latency"),
        _layer("speech.synthesis", "speech", "text and speaker to speech", ("text", "audio"), "waveform", ("embedding", "attention", "conv2d", "nearest_upsample2d", "categorical"), ("semantic tokens", "acoustic blocks", "vocoder"), "speaker_similarity", "prosody"),
        _layer("music.generation", "audio", "lyrics or genre to music", ("text",), "audio latent", ("attention", "rms_norm", "diffusion_euler_step"), ("lyric encoder", "genre embedding", "music DiT", "audio VAE"), "rhythm", "audio_quality"),
        _layer("3d.generation", "3d", "image or text to geometry", ("image", "text"), "geometry latent", ("conv2d", "attention", "diffusion_euler_step", "linear"), ("image conditioner", "3D DiT", "geometry VAE"), "geometry_validity", "render_consistency"),
        _layer("vision.detection", "perception", "object and keypoint detection", ("image",), "boxes and keypoints", ("conv2d", "layer_norm", "attention", "detection_nms"), ("backbone blocks", "detection heads"), "detection_map", "coordinate_exactness"),
        _layer("vision.segmentation", "perception", "semantic and instance masks", ("image",), "masks", ("conv2d", "attention", "nearest_upsample2d"), ("image encoder", "mask decoder"), "mask_iou"),
        _layer("vision.depth", "perception", "monocular depth", ("image",), "depth map", ("conv2d", "attention", "linear"), ("visual blocks", "depth head"), "depth_rmse"),
        _layer("image.restoration", "restoration", "faithful upscale and repair", ("image",), "image", ("conv2d", "nearest_upsample2d", "gelu"), ("restoration blocks", "upsampler"), "psnr_ssim", "no_generative_substitution"),
        _layer("generation.control", "generation", "pose depth identity and style control", ("text", "image"), "controlled latent", ("conv2d", "attention", "diffusion_euler_step"), ("ControlNet branches", "IP projection", "base-compatible patches"), "condition_following", "base_compatibility"),
        _layer("world.transition", "world", "action conditioned state prediction", ("state", "action"), "next state", ("state_transition", "linear"), ("state encoder", "transition blocks"), "multi_step_rollout", "action_response"),
        _layer("policy.value", "decision", "policy and value estimation", ("state", "action"), "action distribution and value", ("state_transition", "linear", "categorical"), ("policy head", "value head", "replay features"), "reward_safety", "out_of_sample"),
        _layer("recommendation.ranking", "ranking", "candidate ranking", ("text", "state"), "ranked candidates", ("embedding", "cosine_rank", "linear"), ("query embeddings", "candidate embeddings", "ranking head"), "ndcg_recall", "feedback_bias"),
        _layer("agent.planning", "agent", "tool plan and result explanation", ("text", "state"), "action plan", ("linear", "categorical"), ("tool schema", "policy parameters", "evidence references"), "tool_contract", "recovery"),
    )
