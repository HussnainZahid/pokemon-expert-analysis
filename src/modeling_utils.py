import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Dict

def prepare_model_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix X and target y for modeling.
    Returns features and target ready for training.
    """
    feature_cols = [
        'hp', 'attack', 'defense', 'sp_attack', 'sp_defense', 'speed',
        'base_total', 'Dual_Type', 'Atk_Def_Ratio', 'SpAtk_SpDef_Ratio',
        'Physical_Bias', 'Avg_Weakness', 'Strongest_Defense',
        'Weakness_Variance', 'High_Power', 'Stat_Balance'
    ]
    
    X = df[feature_cols].copy()
    y = df['is_legendary'].copy()
    
    print(f"✅ Prepared modeling data → {X.shape[1]} features, {len(y)} samples")
    print(f"   • Target balance: {y.mean():.1%} legendary")
    
    return X, y


def train_legendary_model(X: pd.DataFrame, y: pd.Series, 
                         test_size: float = 0.2, random_state: int = 42) -> Tuple:
    """
    Train RandomForest with class weighting (handles imbalance perfectly).
    Returns: trained model, X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight='balanced',      # Critical for rare legendaries
        random_state=random_state,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    print("✅ RandomForest model trained successfully")
    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
    """
    Full evaluation: classification report + ROC-AUC + confusion matrix
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n=== MODEL EVALUATION ===")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Legendary']))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")
    
    return {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "report": classification_report(y_test, y_pred, output_dict=True)
    }


def explain_with_shap(model, X_test: pd.DataFrame, save_plot: bool = True):
    """
    SHAP explainability – shows which features drive Legendary predictions.
    Saves summary plot to reports/figures/
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Summary plot (bar)
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values[1], X_test, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance – What Makes a Pokémon Legendary?")
    
    if save_plot:
        Path("reports/figures").mkdir(parents=True, exist_ok=True)
        plt.savefig("reports/figures/shap_importance.png", dpi=300, bbox_inches='tight')
        print("✅ SHAP importance plot saved → reports/figures/shap_importance.png")
    
    plt.show()
    
    # Top 5 features
    shap_importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': np.abs(shap_values[1]).mean(0)
    }).sort_values('importance', ascending=False)
    
    print("\nTop 5 features driving Legendary predictions:")
    print(shap_importance.head(5))
    
    return shap_importance