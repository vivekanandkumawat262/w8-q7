import json
import hashlib
import math
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()


# ============================================================
# CONSTANTS
# ============================================================

REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
)

MARKER_PREFIX = "<!-- tds-model-card "

BASE_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


# ============================================================
# BASIC HELPERS
# ============================================================

def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_text(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def is_safe_integer(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= 9007199254740991
    )


def is_positive_safe_integer(value):
    return (
        is_safe_integer(value)
        and value >= 1
    )


def nonempty_string(value):
    return (
        isinstance(value, str)
        and value != ""
    )


def valid_probability(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0 <= float(value) <= 1
    )


def utf8_sort(value):
    return value.encode("utf-8")


def add_violation(violations, code):
    if code not in violations:
        violations.append(code)


def sort_violations(violations):
    return sorted(
        set(violations),
        key=lambda x: x.encode("utf-8"),
    )


# ============================================================
# JSON PARSING
# ============================================================

def parse_json_file(files, filename):
    """
    Returns:
        (parsed_value, valid)
    """

    value = files.get(filename)

    if not isinstance(value, str):
        return None, False

    try:
        return json.loads(value), True
    except Exception:
        return None, False


# ============================================================
# POLICY VALIDATION
# ============================================================

def validate_policy(policy):
    violations = []

    if not isinstance(policy, dict):
        add_violation(
            violations,
            "INVALID_POLICY",
        )
        return violations

    required_slices = policy.get(
        "requiredSlices"
    )

    license_value = policy.get("license")
    intended_use = policy.get("intendedUse")
    limitations = policy.get("limitations")

    if (
        not isinstance(required_slices, list)
        or len(required_slices) == 0
        or any(
            not nonempty_string(x)
            for x in required_slices
        )
        or len(set(required_slices))
        != len(required_slices)
    ):
        add_violation(
            violations,
            "INVALID_POLICY",
        )

    if not nonempty_string(license_value):
        add_violation(
            violations,
            "INVALID_POLICY",
        )

    if not nonempty_string(intended_use):
        add_violation(
            violations,
            "INVALID_POLICY",
        )

    if not nonempty_string(limitations):
        add_violation(
            violations,
            "INVALID_POLICY",
        )

    return violations


# ============================================================
# INVENTORY
# ============================================================

def recompute_inventory(files):
    """
    Recompute inventory for every file except inventory.json.

    Inventory entries must use exactly:
        name, bytes, sha256
    """

    inventory = []

    for filename in files.keys():

        if filename == "inventory.json":
            continue

        if not isinstance(filename, str):
            continue

        content = files[filename]

        if not isinstance(content, str):
            continue

        raw = content.encode("utf-8")

        inventory.append({
            "name": filename,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        })

    inventory.sort(
        key=lambda item: utf8_sort(item["name"])
    )

    return inventory


def validate_inventory_structure(inventory):
    """
    Validate that inventory.json is exactly a compact JSON array
    of objects having keys:
        name, bytes, sha256
    in that exact order.
    """

    if not isinstance(inventory, list):
        return False

    previous_name = None

    for item in inventory:

        if not isinstance(item, dict):
            return False

        # Exact key order.
        if list(item.keys()) != [
            "name",
            "bytes",
            "sha256",
        ]:
            return False

        name = item.get("name")
        size = item.get("bytes")
        digest = item.get("sha256")

        if not nonempty_string(name):
            return False

        if not is_safe_integer(size):
            return False

        if not HEX64_RE.fullmatch(
            digest
            if isinstance(digest, str)
            else ""
        ):
            return False

        if (
            previous_name is not None
            and utf8_sort(name)
            < utf8_sort(previous_name)
        ):
            return False

        previous_name = name

    return True


def inventory_matches(files, supplied_inventory):
    recomputed = recompute_inventory(files)

    if not validate_inventory_structure(
        supplied_inventory
    ):
        return False, recomputed

    # Inventory must not contain itself.
    names = [
        item["name"]
        for item in supplied_inventory
    ]

    if "inventory.json" in names:
        return False, recomputed

    if len(names) != len(set(names)):
        return False, recomputed

    # Must contain exactly all other files.
    expected_names = sorted(
        [
            name
            for name in files.keys()
            if name != "inventory.json"
        ],
        key=utf8_sort,
    )

    if names != expected_names:
        return False, recomputed

    if supplied_inventory != recomputed:
        return False, recomputed

    return True, recomputed


# ============================================================
# ADAPTER CONFIG
# ============================================================

def validate_adapter_config(config):
    if not isinstance(config, dict):
        return False

    r = config.get("r")
    target_modules = config.get(
        "target_modules"
    )

    if not is_positive_safe_integer(r):
        return False

    if (
        not isinstance(target_modules, list)
        or len(target_modules) == 0
    ):
        return False

    if any(
        not nonempty_string(x)
        for x in target_modules
    ):
        return False

    if len(set(target_modules)) != len(
        target_modules
    ):
        return False

    return True


# ============================================================
# TRAINING MANIFEST
# ============================================================

MANIFEST_FIELDS = [
    "baseRevision",
    "task",
    "datasetDigest",
    "codeDigest",
    "trainingConfigDigest",
    "modelArtifactDigest",
    "evaluationArtifactDigest",
]


def validate_training_manifest(manifest):
    violations = []

    if not isinstance(manifest, dict):
        add_violation(
            violations,
            "INVALID_TRAINING_MANIFEST",
        )
        return violations

    base_revision = manifest.get(
        "baseRevision"
    )

    if not (
        isinstance(base_revision, str)
        and BASE_REVISION_RE.fullmatch(
            base_revision
        )
    ):
        add_violation(
            violations,
            "MUTABLE_BASE_REVISION",
        )

    for field in MANIFEST_FIELDS:

        if not nonempty_string(
            manifest.get(field)
        ):
            add_violation(
                violations,
                f"MISSING_MANIFEST_FIELD:{field}",
            )

    return violations


# ============================================================
# EVALUATION
# ============================================================

def validate_evaluation(
    evaluation,
    model_digest,
    required_slices,
):
    violations = []

    if not isinstance(evaluation, dict):
        add_violation(
            violations,
            "INVALID_EVALUATION",
        )
        return violations

    # Model digest binding.
    evaluation_model_digest = (
        evaluation.get("modelArtifactDigest")
    )

    if (
        evaluation_model_digest
        != model_digest
    ):
        add_violation(
            violations,
            "MODEL_ARTIFACT_MISMATCH",
        )

    # Aggregate.
    if "aggregate" not in evaluation:
        add_violation(
            violations,
            "INVALID_AGGREGATE",
        )
    elif not valid_probability(
        evaluation.get("aggregate")
    ):
        add_violation(
            violations,
            "INVALID_AGGREGATE",
        )

    # Required slices.
    slices = evaluation.get("slices")

    if not isinstance(slices, dict):
        for slice_name in required_slices:
            add_violation(
                violations,
                f"MISSING_SLICE:{slice_name}",
            )

        return violations

    for slice_name in required_slices:

        if slice_name not in slices:
            add_violation(
                violations,
                f"MISSING_SLICE:{slice_name}",
            )
            continue

        value = slices[slice_name]

        if not valid_probability(value):
            add_violation(
                violations,
                f"SLICE_RANGE:{slice_name}",
            )

    return violations


# ============================================================
# MODEL CARD
# ============================================================

def find_model_card_markers(readme):
    """
    Find complete markers:

    <!-- tds-model-card {JSON} -->

    Braces inside JSON strings are ordinary characters.
    We therefore locate the prefix and then use JSONDecoder
    raw_decode to parse exactly one JSON value.
    """

    markers = []

    if not isinstance(readme, str):
        return markers

    position = 0

    while True:

        start = readme.find(
            MARKER_PREFIX,
            position,
        )

        if start == -1:
            break

        json_start = (
            start + len(MARKER_PREFIX)
        )

        decoder = json.JSONDecoder()

        try:
            payload, consumed = (
                decoder.raw_decode(
                    readme[json_start:]
                )
            )
        except Exception:
            # The prefix exists but JSON is malformed.
            markers.append({
                "valid_json": False,
                "object": None,
            })

            position = json_start
            continue

        end_of_json = (
            json_start + consumed
        )

        if not readme.startswith(
            " -->",
            end_of_json,
        ):
            # Exact literal delimiter is:
            # -->
            if not readme.startswith(
                "-->",
                end_of_json,
            ):
                markers.append({
                    "valid_json": False,
                    "object": None,
                })

                position = json_start
                continue

        markers.append({
            "valid_json": True,
            "object": payload,
        })

        position = end_of_json + 3

    return markers


def extract_model_card(readme):
    """
    The marker format is:

    <!-- tds-model-card {"task":"..."} -->

    Return:
        count
        parsed cards
        malformed marker count
    """

    markers = []

    if not isinstance(readme, str):
        return markers

    position = 0

    while True:

        start = readme.find(
            MARKER_PREFIX,
            position,
        )

        if start == -1:
            break

        json_start = (
            start + len(MARKER_PREFIX)
        )

        decoder = json.JSONDecoder()

        try:
            payload, consumed = (
                decoder.raw_decode(
                    readme[json_start:]
                )
            )
        except Exception:
            markers.append({
                "valid": False,
                "value": None,
            })
            position = json_start
            continue

        end = json_start + consumed

        if not readme.startswith(
            "-->",
            end,
        ):
            markers.append({
                "valid": False,
                "value": None,
            })
            position = end
            continue

        markers.append({
            "valid": True,
            "value": payload,
        })

        position = end + 3

    return markers


def validate_model_card(
    readme,
    manifest,
    policy,
):
    violations = []

    markers = extract_model_card(
        readme
    )

    if len(markers) == 0:
        add_violation(
            violations,
            "MISSING_MODEL_CARD",
        )
        return violations

    if len(markers) > 1:
        add_violation(
            violations,
            "MODEL_CARD_COUNT",
        )
        return violations

    marker = markers[0]

    if not marker["valid"]:
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return violations

    card = marker["value"]

    if not isinstance(card, dict):
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return violations

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get(
            "baseRevision"
        ),
        "datasetDigest": manifest.get(
            "datasetDigest"
        ),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get(
            "license"
        ),
        "intendedUse": policy.get(
            "intendedUse"
        ),
        "limitations": policy.get(
            "limitations"
        ),
    }

    for field, expected_value in expected.items():

        if card.get(field) != expected_value:
            add_violation(
                violations,
                "MODEL_CARD_MISMATCH",
            )
            break

    return violations


# ============================================================
# MAIN VERIFICATION
# ============================================================

def verify_bundle(body):
    violations = []

    policy = body.get("policy")
    files = body.get("files")

    # --------------------------------------------------------
    # Required files
    # --------------------------------------------------------

    for filename in REQUIRED_FILES:

        if filename not in files:
            add_violation(
                violations,
                f"MISSING_FILE:{filename}",
            )

    # --------------------------------------------------------
    # File types
    # --------------------------------------------------------

    for filename in files.keys():

        if not isinstance(filename, str):
            continue

        lowered = filename.lower()

        if lowered.endswith(
            UNSAFE_EXTENSIONS
        ):
            add_violation(
                violations,
                "UNSAFE_WEIGHTS",
            )

    # --------------------------------------------------------
    # File value validation
    # --------------------------------------------------------

    for filename, content in files.items():

        if not isinstance(
            filename,
            str,
        ):
            add_violation(
                violations,
                "INVALID_FILE:" + str(filename),
            )
            continue

        if not isinstance(
            content,
            str,
        ):
            add_violation(
                violations,
                f"INVALID_FILE:{filename}",
            )

    # --------------------------------------------------------
    # Inventory
    # --------------------------------------------------------

    inventory_digest = None

    if "inventory.json" in files:

        inventory_value, inventory_json_valid = (
            parse_json_file(
                files,
                "inventory.json",
            )
        )

        if not inventory_json_valid:
            add_violation(
                violations,
                "INVALID_JSON:inventory.json",
            )

        else:

            matches, recomputed = (
                inventory_matches(
                    files,
                    inventory_value,
                )
            )

            if not matches:
                add_violation(
                    violations,
                    "INVENTORY_MISMATCH",
                )

            # Digest is always based on recomputed inventory.
            inventory_digest = sha256_text(
                compact_json(recomputed)
            )

    # --------------------------------------------------------
    # Extra / untracked files
    # --------------------------------------------------------

    required_set = set(REQUIRED_FILES)

    for filename in files.keys():

        if filename not in required_set:
            add_violation(
                violations,
                "UNTRACKED_FILE",
            )

    # --------------------------------------------------------
    # Adapter config
    # --------------------------------------------------------

    adapter_config = None

    if "adapter_config.json" in files:

        adapter_config, valid = (
            parse_json_file(
                files,
                "adapter_config.json",
            )
        )

        if not valid:
            add_violation(
                violations,
                "INVALID_JSON:adapter_config.json",
            )

        elif not validate_adapter_config(
            adapter_config
        ):
            add_violation(
                violations,
                "INVALID_ADAPTER_CONFIG",
            )

    # --------------------------------------------------------
    # Training manifest
    # --------------------------------------------------------

    manifest = None

    if "training_manifest.json" in files:

        manifest, valid = (
            parse_json_file(
                files,
                "training_manifest.json",
            )
        )

        if not valid:
            add_violation(
                violations,
                "INVALID_JSON:training_manifest.json",
            )

        else:
            violations.extend(
                validate_training_manifest(
                    manifest
                )
            )

    # --------------------------------------------------------
    # Model artifact digest
    # --------------------------------------------------------

    actual_model_digest = None

    if "adapter_model.safetensors" in files:

        model_content = files.get(
            "adapter_model.safetensors"
        )

        if isinstance(
            model_content,
            str,
        ):
            actual_model_digest = (
                sha256_bytes(
                    model_content.encode(
                        "utf-8"
                    )
                )
            )

    if (
        manifest is not None
        and isinstance(manifest, dict)
        and actual_model_digest is not None
    ):

        if manifest.get(
            "modelArtifactDigest"
        ) != actual_model_digest:

            add_violation(
                violations,
                "MODEL_ARTIFACT_MISMATCH",
            )

    # --------------------------------------------------------
    # Evaluation artifact digest
    # --------------------------------------------------------

    actual_evaluation_digest = None

    if "evaluation.json" in files:

        evaluation_content = files.get(
            "evaluation.json"
        )

        if isinstance(
            evaluation_content,
            str,
        ):
            actual_evaluation_digest = (
                sha256_bytes(
                    evaluation_content.encode(
                        "utf-8"
                    )
                )
            )

    if (
        manifest is not None
        and isinstance(manifest, dict)
        and actual_evaluation_digest is not None
    ):

        if manifest.get(
            "evaluationArtifactDigest"
        ) != actual_evaluation_digest:

            add_violation(
                violations,
                "EVALUATION_ARTIFACT_MISMATCH",
            )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    evaluation = None

    if "evaluation.json" in files:

        evaluation, valid = (
            parse_json_file(
                files,
                "evaluation.json",
            )
        )

        if not valid:
            add_violation(
                violations,
                "INVALID_JSON:evaluation.json",
            )

        else:

            model_digest = (
                manifest.get(
                    "modelArtifactDigest"
                )
                if isinstance(
                    manifest,
                    dict,
                )
                else actual_model_digest
            )

            required_slices = (
                policy.get(
                    "requiredSlices",
                    []
                )
                if isinstance(
                    policy,
                    dict,
                )
                else []
            )

            violations.extend(
                validate_evaluation(
                    evaluation,
                    model_digest,
                    required_slices,
                )
            )

    # --------------------------------------------------------
    # README / model card
    # --------------------------------------------------------

    if "README.md" in files:

        readme = files.get(
            "README.md"
        )

        if not isinstance(
            readme,
            str,
        ):
            add_violation(
                violations,
                "INVALID_FILE:README.md",
            )

        elif (
            manifest is not None
            and isinstance(manifest, dict)
            and isinstance(policy, dict)
        ):

            violations.extend(
                validate_model_card(
                    readme,
                    manifest,
                    policy,
                )
            )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    violations = sort_violations(
        violations
    )

    decision = (
        "admit"
        if len(violations) == 0
        else "reject"
    )

    return {
        "decision": decision,
        "violations": violations,
        "inventoryDigest": inventory_digest,
    }


# ============================================================
# ENDPOINT
# ============================================================

@app.post("/verify-bundle")
async def verify_bundle_endpoint(
    request: Request
):

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    policy = body.get("policy")
    files = body.get("files")

    if not isinstance(
        policy,
        dict,
    ) or not isinstance(
        files,
        dict,
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_INPUT"
            },
        )

    try:
        # Policy is part of the request and must be valid
        # enough for verification.
        policy_errors = validate_policy(
            policy
        )

        if policy_errors:
            # The endpoint itself remains HTTP 200;
            # INVALID_POLICY belongs in violations.
            result = verify_bundle(body)

            return JSONResponse(
                status_code=200,
                content=result,
            )

        result = verify_bundle(body)

        return JSONResponse(
            status_code=200,
            content=result,
        )

    except Exception:
        return JSONResponse(
            status_code=500,
            content={
                "error": "INTERNAL_ERROR"
            },
        )


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )