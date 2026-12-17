"""Generic structural prediction validation; no inference or medical policy."""
import json
import math

from .config import normalize_task


def validate_prediction(prediction, task):
    task = normalize_task(task)
    if task.get('output') != 'classification':
        raise ValueError('Classification task required')
    return validate_single_object(prediction, task)


def validate_single_object(prediction, task):
    score_field = task['score_field']
    if not isinstance(prediction, dict) or set(prediction) != {'file', score_field, 'prediction', 'error'}:
        raise ValueError('Single-object prediction requires exactly file, declared score, prediction, error')
    if prediction['file'] != next(iter(task['inputs'].values()))['file']:
        raise ValueError('Prediction file differs from staged filename')
    error = prediction['error']
    score, label = prediction[score_field], prediction['prediction']
    if error is not None:
        if not isinstance(error, str) or not error.strip() or len(error) > 2000:
            raise ValueError('error must be null or a short nonempty reason')
        if score is not None or label is not None:
            raise ValueError('Error requires null score and prediction')
    else:
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Score must be a finite number in [0,1]')
        positive = task['classes'][str(task['positive_class'])]
        if label not in task['classes'].values() or (label == positive) != (score >= task['decision_threshold']):
            raise ValueError('Prediction inconsistent with declared labels or decision_threshold')
    return dict(valid=True, output='classification', classification_format='single_object',
                positive_class=task['positive_class'], score_field=score_field,
                decision_threshold=task['decision_threshold'], analysis_succeeded=error is None,
                scope='structural validation only; correctness and calibration untested')


def read_prediction(path, task):
    if path.stat().st_size > 16_384:
        raise ValueError('Prediction JSON exceeds 16 KiB')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate prediction JSON key')
            result[key] = value
        return result
    prediction = json.loads(path.read_text(), object_pairs_hook=unique)
    return prediction, validate_prediction(prediction, task)
