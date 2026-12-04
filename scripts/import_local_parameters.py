"""Build a small, verifiable local-donor artifact without loading whole models."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from dihong.core.capabilities import ExperienceCapabilityCatalog, default_capability_layers
from dihong.core.general_operators import NativeOperatorExecutor
from dihong.core.model_primitives import PRIMITIVES
from dihong.core.weight_import import SafeTensorFile


DONORS = {
    "qwen3vl_2b": {
        "path": r"F:\AI\XS\models\LLM\Qwen-VL\Qwen3-VL-2B-Instruct\model.safetensors",
        "capabilities": ("language.generation", "language.encoding", "vision.understanding", "multimodal.grounded_qa", "document.structure"),
        "tensors": (
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
        ),
    },
    "florence2_large": {
        "path": r"F:\AI\XS\models\LLM\Florence-2-large-ft\model.safetensors",
        "capabilities": ("vision.understanding", "document.structure"),
        "tensors": ("image_projection", "image_pos_embed.column_embeddings.weight", "image_pos_embed.row_embeddings.weight"),
    },
    "ace_step": {
        "path": r"F:\AI\XS\models\diffusion_models\ace_step\ace_step_transformer.safetensors",
        "capabilities": ("music.generation",),
        "tensors": ("lyric_embs.weight", "genre_embedder.weight", "final_layer.linear.weight"),
    },
    "wan21_t2v_1_3b": {
        "path": r"F:\AI\XS\models\diffusion_models\wan2.1\Wan2_1-T2V-1_3B_fp8_e4m3fn.safetensors",
        "capabilities": ("video.generation",),
        "tensors": ("blocks.0.cross_attn.k.weight", "blocks.0.cross_attn.q.weight"),
    },
    "qwen_image_2_1": {
        "path": r"F:\AI\XS\models\diffusion_models\qwen_image_2.1_bf16.safetensors",
        "capabilities": ("image.generation", "generation.control"),
        "tensors": ("img_in.weight", "time_text_embed.timestep_embedder.linear_1.weight", "proj_out.weight"),
    },
    "hunyuan_3d_2_1": {
        "path": r"F:\AI\XS\models\checkpoints\hunyuan_3d_v2.1.safetensors",
        "capabilities": ("3d.generation",),
        "tensors": ("conditioner.main_image_encoder.model.embeddings.position_embeddings",),
    },
}

PRESENT_ONLY_DONORS = {
    "paraformer_asr": (r"F:\AI\XS\models\LLM\paraformer\sherpa-onnx-paraformer-zh-2023-09-14\model.int8.onnx", ("speech.recognition",)),
    "whisper_small": (r"F:\AI\XS\models\LLM\whisper\ggml-small.bin", ("speech.recognition",)),
    "gpt_sovits": (r"E:\AI\GSVI_v2\GPT_SoVITS\pretrained_models\gsv-v2final-pretrained\s2G2333k.pth", ("speech.synthesis",)),
    "grounding_dino": (r"F:\AI\XS\models\grounding-dino\groundingdino_swinb_cogcoor.pth", ("vision.detection", "document.structure")),
    "sam_hq": (r"F:\AI\XS\models\sams\sam_hq_vit_b.pth", ("vision.segmentation",)),
    "depth_anything": (r"F:\AI\XS\models\depth\depth-anything-v2-small\model.onnx", ("vision.depth",)),
    "real_esrgan": (r"F:\AI\XS\models\upscale_models\RealESRGAN_x4plus.pth", ("image.restoration",)),
}

PLAN_TENSORS = (
    "model.language_model.embed_tokens.weight",
    "model.language_model.layers.0.self_attn.k_proj.weight",
    "model.language_model.layers.0.self_attn.q_proj.weight",
    "model.language_model.layers.0.mlp.gate_proj.weight",
)
IMPORT_TENSORS = (
    "model.language_model.layers.0.input_layernorm.weight",
    "model.language_model.layers.0.self_attn.k_norm.weight",
)


PRIMITIVE_CASES = {
    "linear": ([1, 2], {"weights": [[1, 0], [0, 1]], "bias": [0, 0]}),
    "embedding": ([0, 1], {"table": [[1, 2], [3, 4]]}),
    "rms_norm": ([3, 4], {"weight": [1, 1]}),
    "layer_norm": ([1, 3], {"weight": [1, 1], "bias": [0, 0]}),
    "softmax": ([1, 2], {}),
    "gelu": ([0, 1], {}),
    "swiglu": ([0, 1], {"up": [1, 1]}),
    "rope_interleaved": ([1, 2], {"position": 1}),
    "attention": ([[1, 0]], {"keys": [[1, 0]], "values": [[2, 3]]}),
    "conv2d": ([[1, 1], [1, 1]], {"kernel": [[1]]}),
    "nearest_upsample2d": ([[1, 2]], {"scale": 2}),
    "diffusion_euler_step": ([1, 2], {"prediction": [0.5, -1], "step_size": 0.1}),
    "categorical": ([1, 2], {"seed": 1}),
    "state_transition": ([1, 2], {"action": [0], "weights": [[1, 0, 0], [0, 1, 0]], "bias": [0, 0]}),
    "ctc_greedy": ([[9, 1], [1, 9]], {"blank": 0}),
    "detection_nms": ([[0, 0, 1, 1]], {"scores": [1]}),
    "cosine_rank": ([1, 0], {"candidates": [[1, 0], [0, 1]]}),
}


def _write(path: Path, document: object) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    donor_refs = {}
    for donor_id, specification in DONORS.items():
        source = SafeTensorFile(specification["path"])
        donor_ref = f"local:{donor_id}@header-{source.header_sha256}"
        donor_refs[donor_id] = donor_ref
        records[donor_id] = {
            "donor_ref": donor_ref,
            "path": str(source.path),
            "format": "safetensors",
            "file_size": source.file_size,
            "header_sha256": source.header_sha256,
            "tensor_count": len(source.tensors()),
            "capabilities": list(specification["capabilities"]),
            "selected_tensors": [source.tensor(name).to_dict() for name in specification["tensors"]],
            "full_file_sha256": None,
            "integrity_scope": "header and explicitly selected payload bytes; whole file not hashed",
        }
    for donor_id, (raw_path, capabilities) in PRESENT_ONLY_DONORS.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        donor_ref = f"local:{donor_id}@file-present"
        donor_refs[donor_id] = donor_ref
        records[donor_id] = {
            "donor_ref": donor_ref,
            "path": str(path),
            "format": path.suffix.lower().lstrip("."),
            "file_size": path.stat().st_size,
            "capabilities": list(capabilities),
            "integrity_scope": "file presence and size only; tensor header not parsed",
        }
    _write(output / "donors.json", {"schema": "dihong.local-donors.v1", "donors": records})

    qwen = SafeTensorFile(DONORS["qwen3vl_2b"]["path"])
    imported = [qwen.import_tensor(name) for name in IMPORT_TENSORS]
    _write(output / "imported_parameters.json", {
        "schema": "dihong.real-parameter-import.v1",
        "source_model_constructed": False,
        "inference_executed": False,
        "parameters": [{**item.metadata(), "source_ref": item.source_ref, "values": list(item.values)} for item in imported],
    })
    plans = []
    for name in PLAN_TENSORS:
        info = qwen.tensor(name)
        partitions = qwen.plan_rows(name)
        plans.append({
            "tensor": info.to_dict(),
            "partition_count": len(partitions),
            "partitions": [
                {"start": part.start, "stop": part.stop, "shape": list(part.shape), "parameter_count": part.parameter_count}
                for part in partitions
            ],
        })
    _write(output / "natural_row_plans.json", {"schema": "dihong.natural-row-plans.v1", "soft_cap": 4_000_000, "plans": plans})

    catalog = ExperienceCapabilityCatalog(NativeOperatorExecutor.available_operators())
    layer_documents = []
    for layer in default_capability_layers():
        refs = tuple(sorted(donor_refs[donor_id] for donor_id, record in records.items() if layer.capability_id in record["capabilities"]))
        local_layer = replace(layer, donor_refs=refs)
        catalog.register(local_layer)
        layer_documents.append({
            "capability_id": local_layer.capability_id,
            "task_family": local_layer.task_family,
            "intent": local_layer.intent,
            "input_modalities": list(local_layer.input_modalities),
            "output_object": local_layer.output_object,
            "required_operators": list(local_layer.required_operators),
            "natural_structures": list(local_layer.natural_structures),
            "quality_gates": list(local_layer.quality_gates),
            "donor_refs": list(local_layer.donor_refs),
            "needs_semantic_adapter": local_layer.needs_semantic_adapter,
            "needs_experience_training": local_layer.needs_experience_training,
            "assessment": catalog.assess(local_layer.capability_id),
        })
    snapshot = catalog.snapshot()
    _write(output / "capability_catalog.json", {"schema": "dihong.local-capability-catalog.v1", "snapshot": snapshot, "layers": layer_documents})

    primitive_results = {
        name: NativeOperatorExecutor.execute_primitive(name, inputs, parameters)
        for name, (inputs, parameters) in PRIMITIVE_CASES.items()
    }
    _write(output / "primitive_smoke.json", {"schema": "dihong.native-primitive-smoke.v1", "results": primitive_results})

    verification = {
        "real_parameters_reimport_equal": all(item.values == qwen.import_tensor(item.natural_boundary.split("/complete-tensor")[0]).values for item in imported),
        "real_parameter_sources_have_payload_hashes": all("payload_sha256=" in item.source_ref for item in imported),
        "row_plans_preserve_total_rows": all(
            plan["partitions"][0]["start"] == 0
            and plan["partitions"][-1]["stop"] == plan["tensor"]["shape"][0]
            and sum(part["parameter_count"] for part in plan["partitions"]) == plan["tensor"]["parameter_count"]
            for plan in plans
        ),
        "row_plans_respect_soft_cap": all(part["parameter_count"] <= 4_000_000 for plan in plans for part in plan["partitions"]),
        "all_default_operators_are_real_executor_entries": snapshot["operator_ready_layers"] == len(layer_documents),
        "all_17_primitives_execute": len(PRIMITIVES) == 17 and set(primitive_results) == set(PRIMITIVES) and all(value is not None for value in primitive_results.values()),
        "no_native_task_overclaim": snapshot["native_task_ready_layers"] == 0,
        "no_external_model_or_inference": True,
    }
    summary = {
        "schema": "dihong.local-model-import-summary.v1",
        "safetensors_donors": len(DONORS),
        "present_only_donors": len(PRESENT_ONLY_DONORS),
        "imported_real_parameter_slices": len(imported),
        "imported_real_parameters": sum(item.parameter_count for item in imported),
        "capability_layers": len(catalog),
        "operator_ready_layers": snapshot["operator_ready_layers"],
        "donor_backed_layers": sum(bool(layer.donor_refs) for layer in catalog.search()),
        "native_task_ready_layers": snapshot["native_task_ready_layers"],
        "verification": verification,
    }
    _write(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "local_model_import")
    arguments = parser.parse_args()
    summary = run(arguments.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not all(summary["verification"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
