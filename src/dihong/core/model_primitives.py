"""Small-shape native primitives shared by multiple model families.

These are general computation contracts, not per-expert static model objects.
No third-party numerical package or external model runtime is used.
"""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

from dihong.core.contracts import ContractError


def _vector(values: Sequence[float], name: str = "vector") -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ContractError(f"{name} must be a non-empty vector")
    result = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in result):
        raise ContractError(f"{name} values must be finite")
    return result


def _matrix(values: Sequence[Sequence[float]], name: str = "matrix") -> tuple[tuple[float, ...], ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ContractError(f"{name} must be a non-empty matrix")
    rows = tuple(_vector(row, name) for row in values)
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ContractError(f"{name} must be rectangular")
    return rows


def linear(inputs: Sequence, parameters: Mapping[str, Any]) -> list[float] | list[list[float]]:
    weights = _matrix(parameters["weights"], "weights")
    input_size = len(weights[0])
    output_size = len(weights)
    bias = tuple(float(value) for value in parameters.get("bias", (0.0,) * output_size))
    if len(bias) != output_size or any(not math.isfinite(value) for value in bias):
        raise ContractError("linear bias does not match the output width")
    is_matrix = bool(inputs) and isinstance(inputs[0], Sequence) and not isinstance(inputs[0], (str, bytes))
    rows = _matrix(inputs, "inputs") if is_matrix else (_vector(inputs, "inputs"),)
    if any(len(row) != input_size for row in rows):
        raise ContractError("linear input and weight dimensions differ")
    output = [
        [math.fsum(weights[out][index] * row[index] for index in range(input_size)) + bias[out] for out in range(output_size)]
        for row in rows
    ]
    return output if is_matrix else output[0]


def embedding(inputs: Sequence[int], parameters: Mapping[str, Any]) -> list[list[float]]:
    table = _matrix(parameters["table"], "embedding table")
    output = []
    for token in inputs:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0 or token >= len(table):
            raise ContractError("embedding token index is out of range")
        output.append(list(table[token]))
    return output


def rms_norm(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[float]:
    vector = _vector(inputs)
    weight = _vector(parameters["weight"], "RMSNorm weight")
    if len(vector) != len(weight):
        raise ContractError("RMSNorm dimensions differ")
    epsilon = float(parameters.get("eps", 1e-6))
    if not 0.0 < epsilon < 1.0:
        raise ContractError("RMSNorm epsilon is invalid")
    scale = 1.0 / math.sqrt(math.fsum(value * value for value in vector) / len(vector) + epsilon)
    return [vector[index] * scale * weight[index] for index in range(len(vector))]


def layer_norm(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[float]:
    vector = _vector(inputs)
    weight = _vector(parameters["weight"], "LayerNorm weight")
    bias = _vector(parameters["bias"], "LayerNorm bias")
    if len(vector) != len(weight) or len(vector) != len(bias):
        raise ContractError("LayerNorm dimensions differ")
    epsilon = float(parameters.get("eps", 1e-5))
    if not 0.0 < epsilon < 1.0:
        raise ContractError("LayerNorm epsilon is invalid")
    mean = math.fsum(vector) / len(vector)
    variance = math.fsum((value - mean) ** 2 for value in vector) / len(vector)
    scale = 1.0 / math.sqrt(variance + epsilon)
    return [(vector[index] - mean) * scale * weight[index] + bias[index] for index in range(len(vector))]


def softmax(inputs: Sequence[float], parameters: Mapping[str, Any] | None = None) -> list[float]:
    vector = _vector(inputs)
    maximum = max(vector)
    exponents = [math.exp(value - maximum) for value in vector]
    total = math.fsum(exponents)
    return [value / total for value in exponents]


def gelu(inputs: Sequence[float], parameters: Mapping[str, Any] | None = None) -> list[float]:
    vector = _vector(inputs)
    approximation = (parameters or {}).get("approximation", "none")
    if approximation not in {"none", "tanh"}:
        raise ContractError("GELU approximation must be none or tanh")
    if approximation == "tanh":
        return [0.5 * value * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (value + 0.044715 * value ** 3))) for value in vector]
    return [0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0))) for value in vector]


def swiglu(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[float]:
    gate = _vector(inputs, "SwiGLU gate")
    up = _vector(parameters["up"], "SwiGLU up")
    if len(gate) != len(up):
        raise ContractError("SwiGLU gate and up dimensions differ")
    output = []
    for index, value in enumerate(gate):
        sigmoid = 1.0 / (1.0 + math.exp(-value)) if value >= 0.0 else math.exp(value) / (1.0 + math.exp(value))
        output.append(value * sigmoid * up[index])
    return output


def rope(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[float]:
    vector = _vector(inputs)
    if len(vector) % 2:
        raise ContractError("interleaved RoPE requires an even hidden width")
    position = float(parameters.get("position", 0))
    base = float(parameters.get("base", 10000))
    if not math.isfinite(position) or not math.isfinite(base) or base <= 1.0:
        raise ContractError("RoPE position and base are invalid")
    output = list(vector)
    for index in range(0, len(vector), 2):
        frequency = position / (base ** (index / len(vector)))
        cosine, sine = math.cos(frequency), math.sin(frequency)
        first, second = vector[index], vector[index + 1]
        output[index] = first * cosine - second * sine
        output[index + 1] = first * sine + second * cosine
    return output


def attention(inputs: Sequence[Sequence[float]], parameters: Mapping[str, Any]) -> list[list[float]]:
    queries = _matrix(inputs, "queries")
    keys = _matrix(parameters["keys"], "keys")
    values = _matrix(parameters["values"], "values")
    width = len(queries[0])
    if len(keys) != len(values) or any(len(key) != width for key in keys):
        raise ContractError("attention query/key/value dimensions differ")
    causal = bool(parameters.get("causal", False))
    scale = 1.0 / math.sqrt(width)
    output = []
    for query_index, query in enumerate(queries):
        allowed = [index for index in range(len(keys)) if not causal or index <= query_index]
        if not allowed:
            raise ContractError("attention has no visible key")
        logits = [math.fsum(query[index] * keys[key_index][index] for index in range(width)) * scale for key_index in allowed]
        probabilities = softmax(logits)
        output.append([
            math.fsum(probabilities[position] * values[key_index][column] for position, key_index in enumerate(allowed))
            for column in range(len(values[0]))
        ])
    return output


def conv2d(inputs: Sequence[Sequence[float]], parameters: Mapping[str, Any]) -> list[list[float]]:
    image = _matrix(inputs, "image")
    kernel = _matrix(parameters["kernel"], "kernel")
    stride = int(parameters.get("stride", 1))
    padding = int(parameters.get("padding", 0))
    bias = float(parameters.get("bias", 0.0))
    if stride <= 0 or padding < 0 or not math.isfinite(bias):
        raise ContractError("conv2d stride, padding or bias is invalid")
    input_height, input_width = len(image), len(image[0])
    kernel_height, kernel_width = len(kernel), len(kernel[0])
    output_height = (input_height + 2 * padding - kernel_height) // stride + 1
    output_width = (input_width + 2 * padding - kernel_width) // stride + 1
    if output_height <= 0 or output_width <= 0:
        raise ContractError("conv2d kernel is larger than the padded image")
    output = []
    for out_y in range(output_height):
        row = []
        for out_x in range(output_width):
            terms = []
            for kernel_y in range(kernel_height):
                for kernel_x in range(kernel_width):
                    image_y = out_y * stride + kernel_y - padding
                    image_x = out_x * stride + kernel_x - padding
                    if 0 <= image_y < input_height and 0 <= image_x < input_width:
                        terms.append(image[image_y][image_x] * kernel[kernel_y][kernel_x])
            row.append(math.fsum(terms) + bias)
        output.append(row)
    return output


def nearest_upsample2d(inputs: Sequence[Sequence[float]], parameters: Mapping[str, Any]) -> list[list[float]]:
    image = _matrix(inputs, "image")
    scale = int(parameters.get("scale", 2))
    if scale <= 0:
        raise ContractError("upsample scale must be positive")
    return [[value for value in row for _ in range(scale)] for row in image for _ in range(scale)]


def diffusion_step(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[float]:
    sample = _vector(inputs, "diffusion sample")
    prediction = _vector(parameters["prediction"], "diffusion prediction")
    step_size = float(parameters["step_size"])
    if len(sample) != len(prediction) or not math.isfinite(step_size):
        raise ContractError("diffusion step dimensions or step size are invalid")
    return [sample[index] - step_size * prediction[index] for index in range(len(sample))]


def categorical(inputs: Sequence[float], parameters: Mapping[str, Any]) -> dict[str, Any]:
    logits = _vector(inputs, "logits")
    seed = parameters.get("seed")
    probabilities = softmax(logits)
    if seed is None:
        index = max(range(len(logits)), key=lambda item: logits[item])
    else:
        threshold = random.Random(int(seed)).random()
        cumulative = 0.0
        index = len(logits) - 1
        for candidate, probability in enumerate(probabilities):
            cumulative += probability
            if threshold <= cumulative:
                index = candidate
                break
    return {"index": index, "probability": probabilities[index], "seed": seed}


def state_transition(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[float]:
    state = _vector(inputs, "state")
    action = _vector(parameters["action"], "action")
    return linear([list(state + action)], parameters)[0]


def ctc_greedy(inputs: Sequence[Sequence[float]], parameters: Mapping[str, Any]) -> list[int]:
    logits = _matrix(inputs, "CTC logits")
    blank = int(parameters.get("blank", 0))
    output = []
    previous = None
    for row in logits:
        index = max(range(len(row)), key=lambda item: row[item])
        if index != previous and index != blank:
            output.append(index)
        previous = index
    return output


def detection_nms(inputs: Sequence[Sequence[float]], parameters: Mapping[str, Any]) -> list[int]:
    boxes = _matrix(inputs, "boxes")
    scores = _vector(parameters["scores"], "scores")
    if len(boxes) != len(scores) or any(len(box) != 4 for box in boxes):
        raise ContractError("NMS boxes and scores differ")
    threshold = float(parameters.get("iou_threshold", 0.5))
    score_threshold = float(parameters.get("score_threshold", -math.inf))
    if not 0.0 <= threshold <= 1.0 or math.isnan(score_threshold):
        raise ContractError("NMS thresholds are invalid")
    candidates = sorted((index for index, score in enumerate(scores) if score >= score_threshold), key=lambda index: (-scores[index], index))
    kept = []
    for candidate in candidates:
        box = boxes[candidate]
        if box[2] < box[0] or box[3] < box[1]:
            raise ContractError("NMS box coordinates are invalid")
        suppress = False
        for selected in kept:
            other = boxes[selected]
            intersection = max(0.0, min(box[2], other[2]) - max(box[0], other[0])) * max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
            area = (box[2] - box[0]) * (box[3] - box[1])
            other_area = (other[2] - other[0]) * (other[3] - other[1])
            union = area + other_area - intersection
            if union > 0.0 and intersection / union > threshold:
                suppress = True
                break
        if not suppress:
            kept.append(candidate)
    return kept


def cosine_rank(inputs: Sequence[float], parameters: Mapping[str, Any]) -> list[dict[str, float | int]]:
    query = _vector(inputs, "query")
    candidates = _matrix(parameters["candidates"], "candidates")
    if any(len(candidate) != len(query) for candidate in candidates):
        raise ContractError("cosine ranking dimensions differ")
    top_k = int(parameters.get("top_k", len(candidates)))
    if top_k <= 0:
        raise ContractError("top_k must be positive")
    query_norm = math.sqrt(math.fsum(value * value for value in query))
    scores = []
    for index, candidate in enumerate(candidates):
        candidate_norm = math.sqrt(math.fsum(value * value for value in candidate))
        score = 0.0 if query_norm == 0.0 or candidate_norm == 0.0 else math.fsum(query[column] * candidate[column] for column in range(len(query))) / (query_norm * candidate_norm)
        scores.append({"index": index, "score": score})
    return sorted(scores, key=lambda item: (-float(item["score"]), int(item["index"])))[:top_k]


PRIMITIVES = {
    "linear": linear,
    "embedding": embedding,
    "rms_norm": rms_norm,
    "layer_norm": layer_norm,
    "softmax": softmax,
    "gelu": gelu,
    "swiglu": swiglu,
    "rope_interleaved": rope,
    "attention": attention,
    "conv2d": conv2d,
    "nearest_upsample2d": nearest_upsample2d,
    "diffusion_euler_step": diffusion_step,
    "categorical": categorical,
    "state_transition": state_transition,
    "ctc_greedy": ctc_greedy,
    "detection_nms": detection_nms,
    "cosine_rank": cosine_rank,
}
