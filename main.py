import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, PowerTransformer
from sklearn.feature_selection import SelectKBest, f_classif, RFE, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import category_encoders as ce
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineeringPipeline:
    def __init__(self):
        self.scaler = StandardScaler()
        self.power_transformer = PowerTransformer(method='box-cox')
        self.feature_importance_df = None

    def generate_dataset(self, n_samples=1000):
        """Generate synthetic dataset for feature engineering"""
        print("\n📊 Generating synthetic dataset...")

        np.random.seed(42)

        # Numerical features
        age = np.random.normal(40, 15, n_samples).clip(18, 80)
        income = np.random.lognormal(10.5, 0.8, n_samples)
        credit_score = np.random.normal(700, 100, n_samples).clip(300, 850)
        years_employed = np.random.exponential(5, n_samples).clip(0, 40)
        debt = np.random.gamma(2, 5000, n_samples)

        # Categorical features
        education = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples, 
                                    p=[0.3, 0.4, 0.2, 0.1])
        employment_type = np.random.choice(['Full-time', 'Part-time', 'Self-employed', 'Unemployed'], 
                                          n_samples, p=[0.6, 0.2, 0.15, 0.05])
        city_tier = np.random.choice(['Tier1', 'Tier2', 'Tier3'], n_samples, p=[0.3, 0.5, 0.2])

        # Target variable (loan approval)
        # Higher income, credit score, and education increase approval probability
        approval_prob = (
            0.3 * (income / income.max()) +
            0.3 * (credit_score / 850) +
            0.2 * (years_employed / 40) +
            0.1 * (age / 80) -
            0.1 * (debt / debt.max())
        )

        approval_prob = approval_prob.clip(0, 1)
        target = (np.random.random(n_samples) < approval_prob).astype(int)

        df = pd.DataFrame({
            'age': age,
            'income': income,
            'credit_score': credit_score,
            'years_employed': years_employed,
            'debt': debt,
            'education': education,
            'employment_type': employment_type,
            'city_tier': city_tier,
            'loan_approved': target
        })

        print(f"✓ Generated {len(df)} samples")
        print(f"✓ Features: {len(df.columns) - 1}")
        print(f"✓ Approval rate: {target.mean():.2%}")

        return df

    def create_interaction_features(self, df):
        """Create interaction features"""
        print("\n🔧 Creating interaction features...")

        df_new = df.copy()

        # Numerical interactions
        df_new['income_to_debt_ratio'] = df_new['income'] / (df_new['debt'] + 1)
        df_new['credit_per_age'] = df_new['credit_score'] / df_new['age']
        df_new['income_per_year_employed'] = df_new['income'] / (df_new['years_employed'] + 1)
        df_new['debt_to_income_ratio'] = df_new['debt'] / df_new['income']

        # Age bins
        df_new['age_group'] = pd.cut(df_new['age'], bins=[0, 25, 35, 50, 100], 
                                     labels=['Young', 'Mid', 'Senior', 'Elder'])

        # Income bins
        df_new['income_category'] = pd.qcut(df_new['income'], q=4, 
                                            labels=['Low', 'Medium', 'High', 'Very High'])

        print(f"✓ Created {len(df_new.columns) - len(df.columns)} new features")

        return df_new

    def apply_transformations(self, df, numerical_cols):
        """Apply various transformations to numerical features"""
        print("\n🔧 Applying feature transformations...")

        df_transformed = df.copy()

        for col in numerical_cols:
            if col in df_transformed.columns and df_transformed[col].min() > 0:
                # Log transformation
                df_transformed[f'{col}_log'] = np.log1p(df_transformed[col])

                # Square root transformation
                df_transformed[f'{col}_sqrt'] = np.sqrt(df_transformed[col])

                # Squared transformation
                df_transformed[f'{col}_squared'] = df_transformed[col] ** 2

        print(f"✓ Applied transformations to {len(numerical_cols)} numerical features")

        return df_transformed

    def encode_categorical_features(self, df, categorical_cols, target_col):
        """Apply various encoding techniques"""
        print("\n🔧 Encoding categorical features...")

        df_encoded = df.copy()

        # One-hot encoding
        df_encoded = pd.get_dummies(df_encoded, columns=['city_tier'], prefix='city')

        # Target encoding for education
        if 'education' in categorical_cols:
            target_encoder = ce.TargetEncoder(cols=['education'])
            df_encoded['education_target_encoded'] = target_encoder.fit_transform(
                df_encoded['education'], df_encoded[target_col]
            )

        # Frequency encoding for employment_type
        if 'employment_type' in categorical_cols:
            freq_encoding = df_encoded['employment_type'].value_counts(normalize=True).to_dict()
            df_encoded['employment_type_freq'] = df_encoded['employment_type'].map(freq_encoding)

        # Ordinal encoding for age_group
        if 'age_group' in df_encoded.columns:
            age_mapping = {'Young': 1, 'Mid': 2, 'Senior': 3, 'Elder': 4}
            df_encoded['age_group_ordinal'] = df_encoded['age_group'].map(age_mapping)

        # Ordinal encoding for income_category
        if 'income_category' in df_encoded.columns:
            income_mapping = {'Low': 1, 'Medium': 2, 'High': 3, 'Very High': 4}
            df_encoded['income_category_ordinal'] = df_encoded['income_category'].map(income_mapping)

        print(f"✓ Encoded categorical features")

        return df_encoded

    def select_features_statistical(self, X, y, k=10):
        """Statistical feature selection using SelectKBest"""
        print(f"\n📊 Selecting top {k} features using statistical tests...")

        selector = SelectKBest(score_func=f_classif, k=k)
        selector.fit(X, y)

        # Get feature scores
        scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_
        }).sort_values('score', ascending=False)

        selected_features = scores.head(k)['feature'].tolist()

        print(f"✓ Selected features: {', '.join(selected_features[:5])}...")

        return selected_features, scores

    def select_features_model_based(self, X, y):
        """Model-based feature selection using Random Forest"""
        print("\n🤖 Performing model-based feature selection...")

        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)

        # Feature importance
        self.feature_importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"✓ Top 5 important features:")
        for idx, row in self.feature_importance_df.head(5).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

        return self.feature_importance_df

    def recursive_feature_elimination(self, X, y, n_features=10):
        """Recursive Feature Elimination"""
        print(f"\n🔄 Running Recursive Feature Elimination (selecting {n_features} features)...")

        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        rfe = RFE(estimator=rf, n_features_to_select=n_features, step=1)
        rfe.fit(X, y)

        selected_features = X.columns[rfe.support_].tolist()

        print(f"✓ Selected features: {', '.join(selected_features[:5])}...")

        return selected_features

    def visualize_feature_importance(self, importance_df):
        """Visualize feature importance"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Top 15 features
        top_features = importance_df.head(15)
        axes[0].barh(range(len(top_features)), top_features['importance'], color='steelblue')
        axes[0].set_yticks(range(len(top_features)))
        axes[0].set_yticklabels(top_features['feature'])
        axes[0].set_xlabel('Importance Score')
        axes[0].set_title('Top 15 Feature Importances', fontsize=12, fontweight='bold')
        axes[0].invert_yaxis()

        # Cumulative importance
        importance_sorted = importance_df.sort_values('importance', ascending=False)
        cumulative_importance = np.cumsum(importance_sorted['importance'])
        axes[1].plot(range(1, len(cumulative_importance) + 1), cumulative_importance, 
                    linewidth=2, color='darkgreen')
        axes[1].axhline(y=0.95, color='red', linestyle='--', label='95% threshold')
        axes[1].set_xlabel('Number of Features')
        axes[1].set_ylabel('Cumulative Importance')
        axes[1].set_title('Cumulative Feature Importance', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n✓ Feature importance visualization saved")
        plt.show()

    def visualize_correlations(self, df, numerical_cols):
        """Visualize feature correlations"""
        # Select numerical columns that exist
        existing_numerical = [col for col in numerical_cols if col in df.columns]

        if len(existing_numerical) > 0:
            corr_matrix = df[existing_numerical].corr()

            plt.figure(figsize=(12, 10))
            sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, 
                       square=True, linewidths=0.5)
            plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
            print("✓ Correlation matrix saved")
            plt.show()

    def run_pipeline(self):
        """Execute feature engineering pipeline"""
        print("\n" + "="*60)
        print("Feature Engineering Pipeline")
        print("="*60)

        # Generate data
        df = self.generate_dataset(1000)

        # Save original data
        df.to_csv('original_data.csv', index=False)
        print("\n✓ Original data saved")

        # Create interaction features
        df_enhanced = self.create_interaction_features(df)

        # Apply transformations
        numerical_cols = ['age', 'income', 'credit_score', 'years_employed', 'debt']
        df_transformed = self.apply_transformations(df_enhanced, numerical_cols)

        # Encode categorical features
        categorical_cols = ['education', 'employment_type']
        df_encoded = self.encode_categorical_features(df_transformed, categorical_cols, 'loan_approved')

        # Prepare features for selection
        # Drop original categorical columns and target
        X = df_encoded.drop(['loan_approved', 'education', 'employment_type', 
                            'age_group', 'income_category'], axis=1, errors='ignore')
        y = df_encoded['loan_approved']

        # Handle any remaining non-numeric columns
        X = X.select_dtypes(include=[np.number])

        print(f"\n✓ Total engineered features: {len(X.columns)}")

        # Feature selection
        selected_features_stat, stat_scores = self.select_features_statistical(X, y, k=15)
        importance_df = self.select_features_model_based(X, y)
        selected_features_rfe = self.recursive_feature_elimination(X, y, n_features=15)

        # Visualizations
        print("\n📈 Generating visualizations...")
        self.visualize_feature_importance(importance_df)
        self.visualize_correlations(X, X.columns[:20])  # Top 20 for readability

        # Save engineered dataset
        df_encoded.to_csv('engineered_features.csv', index=False)
        print("\n✓ Engineered features saved to 'engineered_features.csv'")

        # Save feature selection results
        stat_scores.to_csv('feature_selection_scores.csv', index=False)
        importance_df.to_csv('feature_importance_scores.csv', index=False)
        print("✓ Feature selection results saved")

        # Model evaluation with selected features
        print("\n" + "="*60)
        print("Model Evaluation")
        print("="*60)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Train model with all features
        rf_all = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_all.fit(X_train, y_train)
        y_pred_all = rf_all.predict(X_test)
        acc_all = accuracy_score(y_test, y_pred_all)

        print(f"\nModel with ALL features ({len(X.columns)}):")
        print(f"  Accuracy: {acc_all:.4f}")

        # Train model with selected features (RFE)
        X_train_selected = X_train[selected_features_rfe]
        X_test_selected = X_test[selected_features_rfe]

        rf_selected = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_selected.fit(X_train_selected, y_train)
        y_pred_selected = rf_selected.predict(X_test_selected)
        acc_selected = accuracy_score(y_test, y_pred_selected)

        print(f"\nModel with SELECTED features ({len(selected_features_rfe)}):")
        print(f"  Accuracy: {acc_selected:.4f}")
        print(f"  Feature reduction: {(1 - len(selected_features_rfe) / len(X.columns)):.1%}")

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    pipeline = FeatureEngineeringPipeline()
    pipeline.run_pipeline()
