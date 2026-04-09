
import numpy as np

def compute_disparate_impact(y_pred, sensitive_feature):
    """
    DI = P(Y=1 | unprivileged) / P(Y=1 | privileged)

    sensitive_feature:
        1 → privileged
        0 → unprivileged
    """

    y_pred = np.array(y_pred)
    sensitive_feature = np.array(sensitive_feature)

    privileged_mask = sensitive_feature == 1
    unprivileged_mask = sensitive_feature == 0

    if privileged_mask.sum() == 0 or unprivileged_mask.sum() == 0:
        return 0.0

    p_priv = y_pred[privileged_mask].mean()
    p_unpriv = y_pred[unprivileged_mask].mean()

    if p_priv == 0:
        return 0.0

    return float(p_unpriv / p_priv)