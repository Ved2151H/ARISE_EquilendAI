
def check_fairness_threshold(di_ratio):
    """
    Returns PASS / FAIL based on DI
    """
    if 0.8 <= di_ratio <= 1.25:
        return "PASS"
    return "FAIL"