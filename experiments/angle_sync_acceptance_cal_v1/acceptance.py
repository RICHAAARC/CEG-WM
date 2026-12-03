"""One shared post-search CONTENT threshold. No geometry truth in acceptance."""
import math


def statistic(result):
    content = result.get('content')
    if content is None:
        return None
    value = float(content['margin'])
    if not math.isfinite(value):
        raise ValueError('Nonfinite content margin')
    if not isinstance(content['rank'], int) or content['rank'] < 1:
        raise ValueError('Invalid content rank')
    return value


def accept(result, threshold):
    value = statistic(result)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Invalid frozen threshold')
    return value is not None and result['content']['rank'] == 1 and value > threshold


def calibrate(records, expected_ids):
    ids = [r['case_id'] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError('Missing, duplicate or unexpected CAL cases')
    if any(r['status'] != 'completed' or r['split'] != 'calibration_null' for r in records):
        raise ValueError('All predefined independent CAL nulls must complete')
    values = [statistic(r['result']) for r in records]
    threshold = max([0.0] + [x for x in values if x is not None])
    return {'threshold': threshold, 'statistic': 'selected_pose_content_margin',
            'rule': 'content rank == 1 AND content margin > threshold',
            'selection': 'max(0, all predefined CAL null selected-content margins); shared across routes',
            'completed_cases': len(records), 'selected_content_reads': sum(x is not None for x in values),
            'calibration_accepts_by_construction': sum(accept(r['result'], threshold) for r in records),
            'claim': 'finite empirical null calibration; no target-FPR or population guarantee',
            'geometry_truth_used': False, 'positive_examples_used': False}
