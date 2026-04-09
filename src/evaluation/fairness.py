import numpy as np


def compute_disparate_impact(y_pred, sensitive_feature):
    """
    Disparate Impact (DI)

    DI = P(Y=1 | unprivileged) / P(Y=1 | privileged)

    Args:
        y_pred (array-like): model predictions (0/1)
        sensitive_feature (array-like): 
            1 → privileged group
            0 → unprivileged group

    Returns:
        float: DI ratio
    """

    y_pred = np.asarray(y_pred).astype(float)
    sensitive_feature = np.asarray(sensitive_feature)

    # Masks
    privileged_mask = sensitive_feature == 1
    unprivileged_mask = sensitive_feature == 0

    # Edge case: no samples
    if privileged_mask.sum() == 0 or unprivileged_mask.sum() == 0:
        return 0.0

    # Probabilities
    p_priv = y_pred[privileged_mask].mean()
    p_unpriv = y_pred[unprivileged_mask].mean()

    # Numerical stability
    epsilon = 1e-8
    di = p_unpriv / (p_priv + epsilon)

    return float(di)