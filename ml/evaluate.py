"""
Model Evaluation Module for YouTube Virality Prediction.

Provides comprehensive evaluation metrics and visualizations
for comparing model performance.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)
from sklearn.model_selection import cross_val_predict

from config.settings import settings
from utils.helpers import get_logger


logger = get_logger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualizations.
    
    Computes:
    - Classification metrics (accuracy, precision, recall, F1)
    - ROC-AUC score
    - Confusion matrix
    - Plots for visualization
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize the evaluator.
        
        Args:
            output_dir: Directory for saving plots
        """
        self.output_dir = output_dir or settings.project_root / "evaluation"
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Compute all evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (for ROC-AUC)
            model_name: Name for reporting
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'model_name': model_name,
            'n_samples': len(y_true),
            'n_positive': int(np.sum(y_true)),
            'n_negative': int(np.sum(~y_true.astype(bool)))
        }
        
        # Basic metrics
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics['f1_score'] = float(f1_score(y_true, y_pred, zero_division=0))
        
        # ROC-AUC (requires probabilities)
        if y_prob is not None and len(np.unique(y_true)) > 1:
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
            except ValueError:
                metrics['roc_auc'] = None
        else:
            metrics['roc_auc'] = None
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        if len(cm) == 2:
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            metrics['true_positives'] = int(tp)
            
            # Additional derived metrics
            metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0
            metrics['false_positive_rate'] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0
        
        return metrics
    
    def evaluate_model(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Evaluate a trained model on data.
        
        Args:
            model: Trained model with predict and predict_proba methods
            X: Feature matrix
            y: True labels
            model_name: Name for reporting
            
        Returns:
            Evaluation metrics
        """
        y_pred = model.predict(X)
        
        try:
            y_prob = model.predict_proba(X)
            y_prob = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
        except Exception:
            y_prob = None
        
        return self.evaluate(y, y_pred, y_prob, model_name)
    
    def compare_models(
        self,
        models: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compare multiple models on the same data.
        
        Args:
            models: Dictionary of model_name -> model
            X: Feature matrix
            y: True labels
            
        Returns:
            Dictionary of model_name -> metrics
        """
        results = {}
        
        for name, model in models.items():
            if model.is_trained:
                results[name] = self.evaluate_model(model, X, y, name)
            else:
                logger.warning(f"Skipping untrained model: {name}")
        
        return results
    
    def print_report(self, metrics: Dict[str, Any]) -> str:
        """
        Generate a formatted text report.
        
        Args:
            metrics: Evaluation metrics dictionary
            
        Returns:
            Formatted report string
        """
        lines = [
            f"\n{'='*50}",
            f"Model Evaluation Report: {metrics['model_name']}",
            f"{'='*50}",
            f"",
            f"Dataset:",
            f"  Total samples: {metrics['n_samples']}",
            f"  Positive (viral): {metrics['n_positive']}",
            f"  Negative (non-viral): {metrics['n_negative']}",
            f"",
            f"Classification Metrics:",
            f"  Accuracy:  {metrics['accuracy']:.4f}",
            f"  Precision: {metrics['precision']:.4f}",
            f"  Recall:    {metrics['recall']:.4f}",
            f"  F1-Score:  {metrics['f1_score']:.4f}",
        ]
        
        if metrics.get('roc_auc') is not None:
            lines.append(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        if 'specificity' in metrics:
            lines.extend([
                f"",
                f"Additional Metrics:",
                f"  Specificity: {metrics['specificity']:.4f}",
                f"  FPR:         {metrics['false_positive_rate']:.4f}",
            ])
        
        if 'confusion_matrix' in metrics:
            cm = np.array(metrics['confusion_matrix'])
            lines.extend([
                f"",
                f"Confusion Matrix:",
                f"  Predicted:  Non-Viral  Viral",
                f"  Actual NV:  {cm[0][0]:>8}  {cm[0][1]:>5}" if len(cm) > 0 else "",
                f"  Actual V:   {cm[1][0]:>8}  {cm[1][1]:>5}" if len(cm) > 1 else "",
            ])
        
        lines.append(f"{'='*50}\n")
        
        report = "\n".join(lines)
        logger.info(report)
        return report
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "model",
        save: bool = True
    ) -> Optional[Path]:
        """
        Plot confusion matrix heatmap.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name for title and filename
            save: Whether to save the plot
            
        Returns:
            Path to saved figure (if save=True)
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Non-Viral', 'Viral'],
            yticklabels=['Non-Viral', 'Viral']
        )
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        if save:
            path = self.output_dir / f"confusion_matrix_{model_name}.png"
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved confusion matrix to {path}")
            return path
        
        plt.close()
        return None
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        model_name: str = "model",
        save: bool = True
    ) -> Optional[Path]:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            model_name: Name for title and filename
            save: Whether to save the plot
            
        Returns:
            Path to saved figure (if save=True)
        """
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save:
            path = self.output_dir / f"roc_curve_{model_name}.png"
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved ROC curve to {path}")
            return path
        
        plt.close()
        return None
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        model_name: str = "model",
        save: bool = True
    ) -> Optional[Path]:
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            model_name: Name for title and filename
            save: Whether to save the plot
            
        Returns:
            Path to saved figure (if save=True)
        """
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, 'b-', linewidth=2)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.grid(True, alpha=0.3)
        
        if save:
            path = self.output_dir / f"pr_curve_{model_name}.png"
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved PR curve to {path}")
            return path
        
        plt.close()
        return None
    
    def plot_feature_importance(
        self,
        feature_importances: Dict[str, float],
        model_name: str = "model",
        top_n: int = 10,
        save: bool = True
    ) -> Optional[Path]:
        """
        Plot feature importance as horizontal bar chart.
        
        Args:
            feature_importances: Dictionary of feature -> importance
            model_name: Name for title and filename
            top_n: Number of top features to show
            save: Whether to save the plot
            
        Returns:
            Path to saved figure (if save=True)
        """
        # Sort by importance
        sorted_features = sorted(
            feature_importances.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]
        
        features, importances = zip(*sorted_features)
        
        plt.figure(figsize=(10, 6))
        y_pos = np.arange(len(features))
        
        plt.barh(y_pos, importances, align='center', color='steelblue')
        plt.yticks(y_pos, features)
        plt.xlabel('Importance')
        plt.title(f'Feature Importance - {model_name}')
        plt.gca().invert_yaxis()  # Top feature at top
        
        if save:
            path = self.output_dir / f"feature_importance_{model_name}.png"
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved feature importance to {path}")
            return path
        
        plt.close()
        return None
    
    def plot_model_comparison(
        self,
        results: Dict[str, Dict[str, Any]],
        metrics: List[str] = None,
        save: bool = True
    ) -> Optional[Path]:
        """
        Plot comparison of multiple models across metrics.
        
        Args:
            results: Dictionary of model_name -> metrics dict
            metrics: List of metrics to compare
            save: Whether to save the plot
            
        Returns:
            Path to saved figure (if save=True)
        """
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        models = list(results.keys())
        x = np.arange(len(models))
        width = 0.15
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, metric in enumerate(metrics):
            values = [results[m].get(metric, 0) for m in models]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_title('Model Comparison')
        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        if save:
            path = self.output_dir / "model_comparison.png"
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved model comparison to {path}")
            return path
        
        plt.close()
        return None
    
    def generate_full_report(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Generate complete evaluation with all metrics and plots.
        
        Args:
            model: Trained model
            X: Feature matrix
            y: True labels
            model_name: Name for reporting
            
        Returns:
            Dictionary with metrics and plot paths
        """
        # Get predictions
        y_pred = model.predict(X)
        
        try:
            y_prob = model.predict_proba(X)
            y_prob = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
        except Exception:
            y_prob = None
        
        # Compute metrics
        metrics = self.evaluate(y, y_pred, y_prob, model_name)
        
        # Print report
        self.print_report(metrics)
        
        # Generate plots
        plots = {}
        
        plots['confusion_matrix'] = self.plot_confusion_matrix(
            y, y_pred, model_name
        )
        
        if y_prob is not None and len(np.unique(y)) > 1:
            plots['roc_curve'] = self.plot_roc_curve(y, y_prob, model_name)
            plots['pr_curve'] = self.plot_precision_recall_curve(
                y, y_prob, model_name
            )
        
        try:
            importances = model.get_feature_importance()
            plots['feature_importance'] = self.plot_feature_importance(
                importances, model_name
            )
        except Exception:
            pass
        
        return {
            'metrics': metrics,
            'plots': plots
        }


# Convenience function
def evaluate_and_compare(
    models: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray
) -> Dict[str, Any]:
    """
    Evaluate and compare multiple models.
    
    Args:
        models: Dictionary of model_name -> model
        X: Feature matrix
        y: True labels
        
    Returns:
        Comparison results with metrics and plots
    """
    evaluator = ModelEvaluator()
    
    results = evaluator.compare_models(models, X, y)
    
    for name, metrics in results.items():
        evaluator.print_report(metrics)
    
    evaluator.plot_model_comparison(results)
    
    return results
