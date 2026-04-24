import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import ttest_ind, chi2_contingency
from statsmodels.stats.weightstats import ztest

class CropYieldModel:
    def __init__(self, data_path="data/agriculture_crop_yield_prediction.xlsx"):
        self.data_path = data_path
        self.df = None
        self.model = None
        self.label_encoders = {}
        
        # Features used for the machine learning model
        self.features = [
            'State', 'Crop_Name', 'Year', 'Area', 'Rainfall_mm', 
            'Temperature', 'Irrigation_%', 'Fertilizer_kg_per_hectare', 
            'Season', 'Crop_Category'
        ]
        
    def load_and_preprocess_data(self):
        """Loads data from Excel, removes nulls & duplicates, and performs feature engineering."""
        # 1. Load Data
        df = pd.read_excel(self.data_path)
        
        # Strip column names to avoid whitespace issues
        df.columns = df.columns.str.strip()
        
        # 2. Data Cleaning
        # Instead of dropping the 847 missing rows immediately, we can use fillna:
        # Fill the missing Area with the average area across the dataset
        if 'Area' in df.columns:
            df['Area'] = df['Area'].fillna(df['Area'].mean())
            
        # Drop the original Yield column since it had nulls. 
        # It will be recalculated in the Feature Engineering step below.
        if 'Yield' in df.columns:
            df.drop(columns=['Yield'], inplace=True)
        if 'Production_per_hectare' in df.columns:
            df.drop(columns=['Production_per_hectare'], inplace=True)
            
        # Now drop any stray nulls and remove exact duplicates
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        
        # 3. Feature Engineering
        if 'Production' in df.columns and 'Area' in df.columns:
             df['Yield'] = df['Production'] / df['Area']
             
        # Filter expected features to only those that actually exist
        self.features = [feat for feat in self.features if feat in df.columns]
        
        self.df = df
        
    def encode_categorical_variables(self):
        """Encodes string labels into numerical values for the model."""
        categorical_cols = ['State', 'Crop_Name', 'Season', 'Crop_Category']
        for col in categorical_cols:
            if col in self.df.columns:
                le = LabelEncoder()
                # Create a new encoded column for modeling
                self.df[col + '_encoded'] = le.fit_transform(self.df[col])
                self.label_encoders[col] = le
    
    def train_model(self):
        """Trains the Random Forest model and calculates evaluation metrics."""
        # Prepare Data for Modeling
        X = self.df[[col + '_encoded' if col in self.label_encoders else col for col in self.features]]
        y = self.df['Yield']
        
        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train Random Forest Regressor
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Predict and Evaluate Metrics
        y_pred = self.model.predict(X_test)
        self.metrics_results = {
            "mae": round(mean_absolute_error(y_test, y_pred), 3),
            "mse": round(mean_squared_error(y_test, y_pred), 3),
            "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
            "r2": round(r2_score(y_test, y_pred), 3)
        }
        
    def perform_hypothesis_testing(self):
        """Runs T-Test, Z-Test, and Chi-Square statistical tests."""
        df = self.df
        stats_results = {}
        
        try:
            # 1. T-Test (Comparing Yield between Kharif and Rabi seasons)
            k_y = df[df['Season'] == 'Kharif']['Yield']
            r_y = df[df['Season'] == 'Rabi']['Yield']
            t_stat, t_p = ttest_ind(k_y, r_y)
            stats_results['t_test'] = {"p": round(float(t_p), 4), "sig": "Significant" if t_p < 0.05 else "Not Significant"}
            
            # 2. Z-Test (Testing if sample mean is representative)
            z_stat, z_p = ztest(df['Yield'])
            stats_results['z_test'] = {"p": round(float(z_p), 4), "sig": "Significant" if z_p < 0.05 else "Not Significant"}
            
            # 3. Chi-Square (Testing relation between Crop Category/Name and Season)
            chisq_col = 'Crop_Category' if 'Crop_Category' in df.columns else 'Crop_Name'
            table = pd.crosstab(df[chisq_col], df['Season'])
            chi2, chi_p, _, _ = chi2_contingency(table)
            stats_results['chi_square'] = {"p": round(float(chi_p), 4), "sig": "Significant" if chi_p < 0.05 else "Not Significant"}
        except Exception:
            pass # Failsafes if any subset returns empty
            
        self.stats_results = stats_results
        
    def get_summary_and_options(self):
        """Returns dataset shape and unique categorical options for frontend dropdowns."""
        # Dashboard Summary
        summary = {
            "rows": self.df.shape[0],
            "cols": self.df.shape[1],
        }
        
        # Dropdown Options
        options = {}
        for col in self.label_encoders:
            options[col] = sorted(list(self.df[col].unique()))
            
        return summary, options
        
    def get_visualization_data(self):
        """Prepares data required for all frontend Chart.js visualizations."""
        df = self.df
        
        # Sample for scatter plots to prevent browser freezing
        sample_df = df.sample(min(200, len(df)))
        
        # 1. Rainfall vs Yield
        rainfall_yield = [{"x": float(r), "y": float(y)} for r, y in zip(sample_df['Rainfall_mm'], sample_df['Yield'])]
        
        # 2. Temperature vs Yield
        temp_yield = [{"x": float(t), "y": float(y)} for t, y in zip(sample_df['Temperature'], sample_df['Yield'])]
        
        # 3. Yield Distribution
        yield_counts, yield_bins = np.histogram(df['Yield'], bins=15)
        yield_distribution = {
            "labels": [f"{round(yield_bins[i],1)}" for i in range(len(yield_counts))],
            "values": yield_counts.tolist()
        }
        
        # 4. Season vs Yield
        season_yield = df.groupby('Season')['Yield'].mean().to_dict()
        
        # 5. Top Crops
        top_crops = df.groupby('Crop_Name')['Yield'].mean().sort_values(ascending=False).head(10).to_dict()
        
        # 6. Top States (By Production)
        top_states = df.groupby('State')['Production'].sum().sort_values(ascending=False).head(10).to_dict()
        
        # 7. Yearly Production Trend
        yearly_group = df.groupby('Year')['Production'].sum()
        yearly_trend = {
            "labels": [str(k) for k in yearly_group.keys()],
            "values": list(yearly_group.values)
        }
        
        # 8. Feature Importance
        importance = self.model.feature_importances_
        feature_importance = {f: round(float(i), 4) for f, i in zip(self.features, importance)}
        
        # 9. Correlation Matrix (Numeric Only)
        num_df = df.select_dtypes(include=[np.number])
        corr_matrix = num_df.corr().round(2)
        correlation = {
            "cols": corr_matrix.columns.tolist(),
            "values": corr_matrix.values.tolist()
        }
        
        return {
            "rainfall_yield": rainfall_yield,
            "temp_yield": temp_yield,
            "yield_distribution": yield_distribution,
            "season_yield": season_yield,
            "top_crops": top_crops,
            "top_states": top_states,
            "yearly_trend": yearly_trend,
            "feature_importance": feature_importance,
            "correlation": correlation
        }
        
    def predict(self, user_input):
        """Takes user inputs and returns predicted yield."""
        processed_features = []
        
        for feat in self.features:
            val = user_input.get(feat)
            
            # Handle multiple selections by placing them in a list
            if not val:
                val = [0]
            if not isinstance(val, list):
                val = [val]
                
            # If feature is categorical, encode it
            if feat in self.label_encoders:
                encoded_vals = []
                for v in val:
                    try:
                        encoded_vals.append(self.label_encoders[feat].transform([v])[0])
                    except ValueError:
                        encoded_vals.append(0)  # Default fallback
                processed_features.append(encoded_vals)
            else:
                # If feature is numerical, cast to float
                processed_features.append([float(v) for v in val])
                
        # Generate all combinations via a custom recursive function
        def get_combinations(lists):
            if not lists:
                return [[]]
            result = []
            for item in lists[0]:
                for subset in get_combinations(lists[1:]):
                    result.append([item] + subset)
            return result
        
        # Generate all combinations in case of multiple selections in UI
        combinations = get_combinations(processed_features)
        
        if not combinations or not combinations[0]:
            return 0.0
            
        # Predict and return the average across selected options
        predictions = self.model.predict(combinations)
        return round(float(np.mean(predictions)), 2)


# Easy-to-explain global initializer
def init_model():
    print("Initializing Crop Yield Model...")
    model = CropYieldModel()
    model.load_and_preprocess_data()
    model.encode_categorical_variables()
    model.perform_hypothesis_testing()
    model.train_model()
    print("Model is ready!")
    return model
