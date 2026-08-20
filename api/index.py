from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import math

app = FastAPI()

PRIORITY = ["prompt_only", "retrieval", "lora", "qlora"]

CODES = [
    "INVALID_INPUT",
    "UNAVAILABLE",
    "QUALITY_FLOOR",
    "FRESHNESS_REQUIRED",
    "LATENCY_LIMIT",
    "MEMORY_LIMIT",
    "DATA_LIMIT",
    "COST_LIMIT"
]


def sort_codes(codes):
    return sorted(set(codes), key=lambda x: x.encode("utf-8"))


def valid_number(x):
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    )


def valid_nonnegative_number(x):
    return valid_number(x) and x >= 0


def valid_safe_int(x):
    return (
        isinstance(x, int)
        and not isinstance(x, bool)
        and 0 <= x <= 9007199254740991
    )


def choose(data):
    policy = data.get("policy")
    candidates = data.get("candidates")

    result_costs = {name: None for name in PRIORITY}
    result_reasons = {name: ["INVALID_INPUT"] for name in PRIORITY}

    if not isinstance(policy, dict) or not isinstance(candidates, list):
        return {
            "selected": None,
            "eligible": [],
            "totalCosts": result_costs,
            "reasonCodes": result_reasons
        }

    required_policy = [
        "minQuality",
        "freshnessRequired",
        "maxLatencyMs",
        "maxMemoryMb",
        "maxLabeledExamples",
        "maxTotalCost",
        "horizonRequests"
    ]

    if any(key not in policy for key in required_policy):
        return {
            "selected": None,
            "eligible": [],
            "totalCosts": result_costs,
            "reasonCodes": result_reasons
        }

    if not (
        valid_number(policy["minQuality"])
        and 0 <= policy["minQuality"] <= 1
        and isinstance(policy["freshnessRequired"], bool)
        and valid_nonnegative_number(policy["maxLatencyMs"])
        and valid_nonnegative_number(policy["maxMemoryMb"])
        and valid_safe_int(policy["maxLabeledExamples"])
        and valid_nonnegative_number(policy["maxTotalCost"])
        and valid_safe_int(policy["horizonRequests"])
    ):
        return {
            "selected": None,
            "eligible": [],
            "totalCosts": result_costs,
            "reasonCodes": result_reasons
        }

    by_name = {}

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        name = candidate.get("name")

        if name in PRIORITY:
            if name in by_name:
                # Duplicate candidate means invalid input.
                return {
                    "selected": None,
                    "eligible": [],
                    "totalCosts": {
                        n: None for n in PRIORITY
                    },
                    "reasonCodes": {
                        n: ["INVALID_INPUT"] for n in PRIORITY
                    }
                }

            by_name[name] = candidate

    # Exactly one candidate for each intervention.
    if set(by_name.keys()) != set(PRIORITY):
        return {
            "selected": None,
            "eligible": [],
            "totalCosts": {
                n: None for n in PRIORITY
            },
            "reasonCodes": {
                n: ["INVALID_INPUT"] for n in PRIORITY
            }
        }

    eligible = []

    for name in PRIORITY:
        c = by_name[name]

        required_candidate = [
            "available",
            "quality",
            "freshness",
            "latencyMs",
            "memoryMb",
            "labeledExamples",
            "oneTimeCost",
            "recurringCost"
        ]

        if any(key not in c for key in required_candidate):
            result_costs[name] = None
            result_reasons[name] = ["INVALID_INPUT"]
            continue

        valid = (
            isinstance(c["available"], bool)
            and valid_number(c["quality"])
            and 0 <= c["quality"] <= 1
            and isinstance(c["freshness"], bool)
            and valid_nonnegative_number(c["latencyMs"])
            and valid_nonnegative_number(c["memoryMb"])
            and valid_safe_int(c["labeledExamples"])
            and valid_nonnegative_number(c["oneTimeCost"])
            and valid_nonnegative_number(c["recurringCost"])
        )

        if not valid:
            result_costs[name] = None
            result_reasons[name] = ["INVALID_INPUT"]
            continue

        total = (
            c["oneTimeCost"]
            + policy["horizonRequests"] * c["recurringCost"]
        )

        total = round(total, 12)

        result_costs[name] = total

        reasons = []

        if not c["available"]:
            reasons.append("UNAVAILABLE")

        if c["quality"] < policy["minQuality"]:
            reasons.append("QUALITY_FLOOR")

        if (
            policy["freshnessRequired"]
            and not c["freshness"]
        ):
            reasons.append("FRESHNESS_REQUIRED")

        if c["latencyMs"] > policy["maxLatencyMs"]:
            reasons.append("LATENCY_LIMIT")

        if c["memoryMb"] > policy["maxMemoryMb"]:
            reasons.append("MEMORY_LIMIT")

        if c["labeledExamples"] > policy["maxLabeledExamples"]:
            reasons.append("DATA_LIMIT")

        if total > policy["maxTotalCost"]:
            reasons.append("COST_LIMIT")

        reasons = sort_codes(reasons)

        result_reasons[name] = reasons

        if not reasons:
            eligible.append(name)

    selected = eligible[0] if eligible else None

    return {
        "selected": selected,
        "eligible": eligible,
        "totalCosts": result_costs,
        "reasonCodes": result_reasons
    }

def repair(data):
    reasons = set()

    tokens = data.get("tokens")
    labels = []

    token_valid = isinstance(tokens, list) and len(tokens) > 0

    if token_valid:
        for token in tokens:
            if not (
                isinstance(token, dict)
                and isinstance(token.get("id"), int)
                and not isinstance(token.get("id"), bool)
                and token["id"] >= 0
                and token["id"] <= 9007199254740991
                and token.get("role") in {
                    "system",
                    "user",
                    "assistant"
                }
                and isinstance(token.get("padding"), bool)
                and isinstance(token.get("text"), str)
            ):
                token_valid = False
                break

    if not token_valid:
        reasons.add("INVALID_TOKEN")
        labels = [-100] * (
            len(tokens) if isinstance(tokens, list) else 0
        )
    else:
        for token in tokens:
            if (
                token["role"] == "assistant"
                and token["padding"] is False
            ):
                labels.append(token["id"])
            else:
                labels.append(-100)

    template_pass = data.get("templateApplications") == 1

    if not template_pass:
        reasons.add("CHAT_TEMPLATE_COUNT")

    parameters = data.get("parameters")
    allowed_targets = data.get("allowedTargets")

    parameter_pass = True

    if not isinstance(parameters, list):
        parameter_pass = False
        parameters = []

    if (
        not isinstance(allowed_targets, list)
        or len(allowed_targets) == 0
        or any(not isinstance(x, str) for x in allowed_targets)
        or len(set(allowed_targets)) != len(allowed_targets)
    ):
        parameter_pass = False
        allowed_targets = []

    seen_names = set()
    trainable = []

    for parameter in parameters:
        valid_parameter = (
            isinstance(parameter, dict)
            and isinstance(parameter.get("name"), str)
            and isinstance(parameter.get("target"), str)
            and isinstance(parameter.get("numel"), int)
            and not isinstance(parameter.get("numel"), bool)
            and parameter["numel"] > 0
            and parameter["numel"] <= 9007199254740991
        )

        if not valid_parameter:
            parameter_pass = False
            continue

        name = parameter["name"]

        if name in seen_names:
            parameter_pass = False

        seen_names.add(name)

        suffix_ok = (
            name.endswith(".lora_A.weight")
            or name.endswith(".lora_B.weight")
        )

        target_ok = parameter["target"] in allowed_targets

        if suffix_ok and target_ok:
            trainable.append(parameter)

    if not trainable:
        parameter_pass = False

    if not parameter_pass:
        reasons.add("INVALID_PARAMETER")

    trainable.sort(
        key=lambda x: x["name"].encode("utf-8")
    )

    trainable_params = [
        x["name"] for x in trainable
    ]

    trainable_count = 0

    for parameter in trainable:
        trainable_count += parameter["numel"]

        if trainable_count > 9007199254740991:
            trainable_count = 0
            trainable_params = []
            parameter_pass = False
            reasons.add("INVALID_PARAMETER")
            break

    peft_config_pass = (
        template_pass and parameter_pass
    )

    if data.get("inferenceMode") is not False:
        reasons.add("INFERENCE_MODE")

    artifact_files = data.get("artifactFiles")

    expected_files = {
        "adapter_config.json",
        "adapter_model.safetensors"
    }

    adapter_pass = (
        isinstance(artifact_files, list)
        and len(artifact_files) == 2
        and set(artifact_files) == expected_files
    )

    if not adapter_pass:
        reasons.add("ADAPTER_FILE_SET")

    if adapter_pass:
        adapter_files = sorted(
            artifact_files,
            key=lambda x: x.encode("utf-8")
        )
    else:
        adapter_files = []

    checkpoint = data.get("checkpoint")

    checkpoint_keys = {
        "model",
        "optimizer",
        "scheduler",
        "step",
        "rng",
        "dataPosition"
    }

    checkpoint_complete = (
        isinstance(checkpoint, dict)
        and checkpoint_keys.issubset(checkpoint.keys())
    )

    if not checkpoint_complete:
        reasons.add("INCOMPLETE_CHECKPOINT")

    base_revision = data.get("baseRevision")
    dataset_digest = data.get("datasetDigest")
    code_digest = data.get("codeDigest")
    config_digest = data.get("configDigest")
    expected_digests = data.get("expectedDigests")

    if not (
        isinstance(base_revision, str)
        and len(base_revision) == 40
        and all(c in "0123456789abcdef"
                for c in base_revision)
    ):
        reasons.add("MUTABLE_BASE_REVISION")

    lineage_pass = (
        isinstance(dataset_digest, str)
        and len(dataset_digest) == 64
        and all(c in "0123456789abcdef"
                for c in dataset_digest)
        and isinstance(code_digest, str)
        and len(code_digest) == 64
        and all(c in "0123456789abcdef"
                for c in code_digest)
        and isinstance(config_digest, str)
        and len(config_digest) == 64
        and all(c in "0123456789abcdef"
                for c in config_digest)
        and isinstance(expected_digests, dict)
        and expected_digests.get("datasetDigest")
            == dataset_digest
        and expected_digests.get("codeDigest")
            == code_digest
        and expected_digests.get("configDigest")
            == config_digest
    )

    if not lineage_pass:
        reasons.add("LINEAGE_MISMATCH")

    micro = data.get("microBatch")
    accumulation = data.get("gradientAccumulation")
    replicas = data.get("replicas")
    expected_batch = data.get("expectedEffectiveBatch")

    batch_pass = (
        isinstance(micro, int)
        and micro > 0
        and isinstance(accumulation, int)
        and accumulation > 0
        and isinstance(replicas, int)
        and replicas > 0
        and isinstance(expected_batch, int)
        and expected_batch > 0
        and micro * accumulation * replicas
            == expected_batch
    )

    if not batch_pass:
        reasons.add("EFFECTIVE_BATCH_MISMATCH")

    train_ids = data.get("trainRowIds")
    eval_ids = data.get("evalRowIds")

    eval_isolated = (
        isinstance(train_ids, list)
        and isinstance(eval_ids, list)
        and len(train_ids) > 0
        and len(eval_ids) > 0
        and all(isinstance(x, str) and x for x in train_ids)
        and all(isinstance(x, str) and x for x in eval_ids)
        and len(set(train_ids)) == len(train_ids)
        and len(set(eval_ids)) == len(eval_ids)
        and set(train_ids).isdisjoint(set(eval_ids))
    )

    if not eval_isolated:
        reasons.add("EVAL_LEAKAGE")

    dropout_active = data.get(
        "dropoutActiveDuringEval"
    )

    if dropout_active is not False:
        reasons.add("EVAL_DROPOUT_ACTIVE")

    evaluation_deterministic = (
        eval_isolated
        and dropout_active is False
    )

    uninterrupted = data.get(
        "uninterruptedWeights"
    )
    resumed = data.get(
        "resumedWeights"
    )
    tolerance = data.get(
        "resumeTolerance"
    )

    resume_pass = True

    if (
        not isinstance(uninterrupted, list)
        or not isinstance(resumed, list)
        or len(uninterrupted) == 0
        or len(uninterrupted) != len(resumed)
        or not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(float(tolerance))
        or tolerance < 0
    ):
        resume_pass = False
    else:
        for a, b in zip(uninterrupted, resumed):
            if (
                not isinstance(a, (int, float))
                or isinstance(a, bool)
                or not math.isfinite(float(a))
                or not isinstance(b, (int, float))
                or isinstance(b, bool)
                or not math.isfinite(float(b))
                or abs(float(a) - float(b)) > tolerance
            ):
                resume_pass = False
                break

    if not resume_pass:
        reasons.add("RESUME_DIVERGENCE")

    return {
        "labels": labels,
        "templatePass": template_pass,
        "trainableParams": trainable_params,
        "trainableCount": trainable_count,
        "peftConfigPass": peft_config_pass,
        "adapterFiles": adapter_files,
        "checkpointComplete": checkpoint_complete,
        "lineagePass": lineage_pass,
        "evalIsolated": eval_isolated,
        "evaluationDeterministic": evaluation_deterministic,
        "resumePass": resume_pass,
        "reasonCodes": sorted(
            reasons,
            key=lambda x: x.encode("utf-8")
        )
    }
@app.post("/adapt")
async def adapt(request: Request):
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    if not isinstance(data, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    operation = data.get("operation")

    if operation == "choose":
        return choose(data)

    if operation == "repair":
        return repair(data)

    return JSONResponse(
        status_code=400,
        content={"error": "INVALID_INPUT"}
    )
# deployment refresh
