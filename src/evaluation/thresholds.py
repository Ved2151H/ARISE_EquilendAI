def check_fairness_threshold(di_ratio):
    """
    Evaluate fairness based on Disparate Impact (DI)

    Industry Standard:
    - 0.8 <= DI <= 1.25 → Fair
    - Otherwise → Potential Bias

    Returns:
        dict → {status, message}
    """

    if di_ratio == 0:
        return {
            "status": "INVALID",
            "message": "Insufficient data to compute fairness"
        }

    if 0.8 <= di_ratio <= 1.25:
        return {
            "status": "PASS",
            "message": "Model is fair (within acceptable DI range)"
        }

    elif di_ratio < 0.8:
        return {
            "status": "FAIL",
            "message": "Bias detected against unprivileged group"
        }

    else:
        return {
            "status": "FAIL",
            "message": "Bias detected against privileged group"
        }