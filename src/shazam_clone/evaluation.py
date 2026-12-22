"""Accuracy, runtime, and offset-error metrics for experiment results."""

import statistics


def calculate_accuracy(results):
    if not results:
        return 0.0

    correct = sum(
        result["actual_song"] == result["predicted_song"]
        for result in results
    )
    return correct / len(results)


def calculate_average_runtime(results, field="runtime"):
    if not results:
        return 0.0
    return sum(result[field] for result in results) / len(results)


def calculate_median_runtime(results, field="runtime"):
    if not results:
        return 0.0
    return statistics.median(result[field] for result in results)


def calculate_offset_metrics(results):
    """
    Summarize offset error, in frames, over correctly identified queries.

    Also records each query's error in its "offset_error" field.
    """
    errors = []

    for result in results:
        if result["actual_song"] != result["predicted_song"]:
            continue
        if result["predicted_offset"] is None:
            continue

        error = abs(result["expected_offset"] - result["predicted_offset"])
        result["offset_error"] = error
        errors.append(error)

    eligible_count = len(errors)
    return {
        "average_offset_error": (
            sum(errors) / eligible_count if eligible_count else None
        ),
        "offset_eligible_count": eligible_count,
        "offset_eligible_rate": (
            eligible_count / len(results) if results else 0.0
        ),
    }
