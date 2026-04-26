"""
Customer Churn Prediction
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, 
    classification_report, roc_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE

sns.set_style("whitegrid")

# =============================
# PREPROCESSING
# =============================
class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.selector = None
        
    def load_and_clean(self, path):
        """Load data and perform basic cleaning"""
        df = pd.read_csv(path)
        df = df.drop_duplicates()
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
        df.drop('customerID', axis=1, inplace=True)
        return df
    
    def encode_features(self, df):
        """Separate target and encode categorical variables"""
        y = df['Churn'].map({'Yes': 1, 'No': 0})
        X = df.drop('Churn', axis=1)
        
        self.encoders = {}

        for col in X.select_dtypes(include=['object', 'string']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.encoders[col] = le

        X.fillna(X.median(), inplace=True)
        return X.values, y.values
    
    def remove_outliers(self, X, y, threshold=3):
        """Remove outliers using Z-score method"""
        numeric_mask = np.isfinite(X).all(axis=1)
        z_scores = np.abs(stats.zscore(X[:, :]))  # ideally only numeric features
        mask = (z_scores < threshold).all(axis=1)
        return X[mask], y[mask]
    
    def scale_data(self, X_train, X_test):
        """Scale features using StandardScaler"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled
    
    def select_features(self, X_train, y_train, X_test, k=15):
        """Select top k features"""
        self.selector = SelectKBest(f_classif, k=k)
        X_train_selected = self.selector.fit_transform(X_train, y_train)
        X_test_selected = self.selector.transform(X_test)
        return X_train_selected, X_test_selected
    
    def balance_classes(self, X, y):
        """Handle class imbalance using SMOTE"""
        smote = SMOTE(random_state=42)
        return smote.fit_resample(X, y)

# =============================
# MODEL
# =============================
class ChurnModel:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
    
    def train(self, X_train, y_train):
        """Train the model"""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X_test):
        """Make predictions"""
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        return y_pred, y_pred_proba
    
    def evaluate(self, y_test, y_pred, y_pred_proba):
        """Calculate evaluation metrics"""
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print("\n=== Evaluation Metrics ===")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics

# =============================
# VISUALIZATION
# =============================
class Visualizer:
    @staticmethod
    def plot_results(y_test, y_pred, y_pred_proba, metrics):
        """Generate all visualizations"""
        fig = plt.figure(figsize=(16, 10))
        
        # Confusion Matrix
        ax1 = plt.subplot(2, 3, 1)
        sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', 
                   cmap='Blues', xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        plt.title('Confusion Matrix', fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # Predicted vs Actual
        ax2 = plt.subplot(2, 3, 2)
        comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
        comparison_counts = comparison.groupby(['Actual', 'Predicted']).size().unstack(fill_value=0)
        comparison_counts.plot(kind='bar', ax=ax2, color=['#2ecc71', '#e74c3c'])
        plt.title('Predicted vs Actual', fontweight='bold')
        plt.xlabel('Actual Class')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        plt.legend(['Predicted: No Churn', 'Predicted: Churn'])
        
        # ROC Curve
        ax3 = plt.subplot(2, 3, 3)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {metrics["roc_auc"]:.3f}')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve', fontweight='bold')
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Metrics Bar Chart
        ax4 = plt.subplot(2, 3, 4)
        metric_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        metric_values = [metrics[m] for m in metric_names]
        bars = plt.bar(metric_names, metric_values, 
                      color=['#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#e74c3c'])
        plt.ylim([0, 1.1])
        plt.title('Performance Metrics', fontweight='bold')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        # Distribution Comparison
        ax5 = plt.subplot(2, 3, 5)
        pred_dist = pd.Series(y_pred).value_counts()
        actual_dist = pd.Series(y_test).value_counts()
        x = np.arange(2)
        width = 0.35
        plt.bar(x - width/2, [actual_dist.get(0, 0), actual_dist.get(1, 0)], 
               width, label='Actual', color='#3498db', alpha=0.8)
        plt.bar(x + width/2, [pred_dist.get(0, 0), pred_dist.get(1, 0)], 
               width, label='Predicted', color='#e74c3c', alpha=0.8)
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.title('Distribution: Actual vs Predicted', fontweight='bold')
        plt.xticks(x, ['No Churn', 'Churn'])
        plt.legend()
        
        # Probability Distribution
        ax6 = plt.subplot(2, 3, 6)
        plt.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, 
                label='Actual: No Churn', color='#2ecc71')
        plt.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, 
                label='Actual: Churn', color='#e74c3c')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Probability Distribution', fontweight='bold')
        plt.legend()
        plt.axvline(x=0.5, color='k', linestyle='--', linewidth=1)
        
        plt.tight_layout()
        plt.savefig('results/churn_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualizations saved to 'churn_results.png'")
        plt.show()

# =============================
# MAIN PIPELINE
# =============================
def run_pipeline(data_path):
    """Execute complete pipeline"""
    print("Starting Customer Churn Prediction Pipeline...\n")
    
    # Initialize
    preprocessor = DataPreprocessor()
    model = ChurnModel()
    
    # Load and preprocess
    df = preprocessor.load_and_clean(data_path)
    X, y = preprocessor.encode_features(df)
    X, y = preprocessor.remove_outliers(X, y)
    
    # Train/Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    X_train, X_test = preprocessor.scale_data(X_train, X_test)
    
    # Feature selection
    X_train, X_test = preprocessor.select_features(X_train, y_train, X_test, k=15)
    
    # Handle imbalance
    X_train, y_train = preprocessor.balance_classes(X_train, y_train)
    
    # Train model
    model.train(X_train, y_train)
    
    # Predict on new values (test set)
    y_pred, y_pred_proba = model.predict(X_test)
    
    # Evaluate
    metrics = model.evaluate(y_test, y_pred, y_pred_proba)
    
    # Visualize
    Visualizer.plot_results(y_test, y_pred, y_pred_proba, metrics)
    
    print("\n✓ Pipeline completed successfully!")
    return model, metrics

# =============================
# RUN
# =============================
if __name__ == "__main__":
    model, metrics = run_pipeline("data/telco-custonmer-churn.csv")