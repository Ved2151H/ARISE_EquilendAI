
import shap

def get_shap_explainer(model, X):
    """
    Returns SHAP explainer for model
    Works for tree + general models
    """
    try:
        return shap.Explainer(model, X)
    except:
        return shap.KernelExplainer(model.predict, X)