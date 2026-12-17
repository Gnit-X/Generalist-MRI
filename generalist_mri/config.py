from dataclasses import dataclass, fields
import math
from pathlib import Path
from .imaging import label_dtype


CASE_TOKEN_LIMIT = 2_000_000


@dataclass
class Limits:
    full_visual_context: bool = False
    context_window_tokens: int = 1050000
    context_input_tokens: int = 922000
    max_api_requests: int = 100
    max_iterations: int = 40
    max_tool_calls: int = 100
    max_total_tokens: int = CASE_TOKEN_LIMIT
    max_output_tokens: int = 4096
    max_wall_seconds: float = 1800
    tool_timeout_seconds: float = 60
    api_timeout_seconds: float = 120
    api_retries: int = 2
    cpus: float = 2
    memory_mb: int = 4096
    pids: int = 64
    max_file_mb: int = 128
    max_workspace_mb: int = 1024
    max_response_bytes: int = 1000000

    def __post_init__(self):
        if type(self.full_visual_context) is not bool:
            raise ValueError("full_visual_context must be boolean")
        if self.max_total_tokens != CASE_TOKEN_LIMIT:
            raise ValueError(f"max_total_tokens is fixed at {CASE_TOKEN_LIMIT:,} per case")
        for field in fields(self):
            if field.name == "full_visual_context":
                continue
            value = getattr(self, field.name)
            minimum = 0 if field.name == "api_retries" else 1
            if (not finite_number(value) or (field.type is int and type(value) is not int)
                    or value < minimum):
                raise ValueError(f"Invalid limit: {field.name}")


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def normalize_task(task):
    task = dict(task)
    output = task.get('output', 'segmentation')
    if output == 'classification':
        classes = task.get('classes')
        if not isinstance(classes, dict) or len(classes) < 2:
            raise ValueError('Classification requires at least two declared classes')
        normalized = {}
        for key, name in classes.items():
            if isinstance(key, bool) or str(int(key)) != str(key) or not isinstance(name, str) or not name.strip():
                raise ValueError('Class keys must be canonical integers and names nonempty')
            normalized[str(int(key))] = name
        if len(set(normalized.values())) != len(normalized):
            raise ValueError('Class names must be unique')
        positive = task.get('positive_class')
        if type(positive) is not int or str(positive) not in normalized:
            raise ValueError('Explicit declared positive_class required')
        task['classes'] = normalized
        prediction_format = task.get('classification_format', 'single_object')
        if prediction_format != 'single_object':
            raise ValueError('Unknown classification_format')
        expected_score = 'score_' + normalized[str(positive)]
        if task.get('score_field') != expected_score:
            raise ValueError('score_field must be score_<positive label>')
        inputs = task.get('inputs')
        if not isinstance(inputs, dict) or len(inputs) != 1:
            raise ValueError('Single-object classification requires exactly one input')
        entry = next(iter(inputs.values()))
        filename = entry.get('file') if isinstance(entry, dict) else None
        if not isinstance(filename, str) or not filename or filename in ('.', '..') or Path(filename).name != filename:
            raise ValueError('Single-object input requires a staged filename')
        threshold = task.get('decision_threshold')
        if (len(normalized) != 2 or type(threshold) not in (int, float)
                or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError('decision_threshold requires two classes and a finite number in [0,1]')
        return task
    if output != 'segmentation':
        raise ValueError('Unknown task output type')
    labels = task.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("Task must specify labels as {integer_value: name}; none are assumed")
    normalized = {}
    for key, name in labels.items():
        value = int(key)
        if str(value) != str(key) or not isinstance(name, str) or not name:
            raise ValueError("Label keys must be canonical integers and names nonempty")
        normalized[str(value)] = name
    task["labels"] = normalized
    task["dtype"] = label_dtype(normalized, task.get("dtype")).name
    if "background_label" not in task or str(task["background_label"]) not in normalized:
        raise ValueError("Explicit valid background_label required")
    task["background_label"] = int(task["background_label"])
    for values in task.get("regions", {}).values():
        if not isinstance(values, list) or any(str(v) not in normalized for v in values):
            raise ValueError("Region contains undefined labels")
    return task
