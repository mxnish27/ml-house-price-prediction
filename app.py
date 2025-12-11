import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
    }
    .feature-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_or_train_model():
    """Load existing model or train a new one"""
    model_path = 'models/house_price_model.joblib'
    
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        return model
    
    # Train new model if not exists
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'SquareFeet': np.random.randint(800, 4000, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.randint(1, 4, n_samples),
        'Age': np.random.randint(0, 50, n_samples),
        'Garage': np.random.randint(0, 3, n_samples),
        'Location_Score': np.random.uniform(1, 10, n_samples).round(1),
        'Has_Pool': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'Has_Garden': np.random.choice([0, 1], n_samples, p=[0.5, 0.5]),
    }
    
    df = pd.DataFrame(data)
    df['Price'] = (
        df['SquareFeet'] * 150 +
        df['Bedrooms'] * 15000 +
        df['Bathrooms'] * 10000 +
        df['Location_Score'] * 20000 -
        df['Age'] * 1000 +
        df['Garage'] * 20000 +
        df['Has_Pool'] * 30000 +
        df['Has_Garden'] * 15000 +
        np.random.normal(0, 25000, n_samples)
    ).astype(int).clip(lower=50000)
    
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, model_path)
    
    return model

def main():
    # Header
    st.markdown('<p class="main-header">🏠 House Price Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter house features to get an instant price prediction</p>', unsafe_allow_html=True)
    
    # Load model
    model = load_or_train_model()
    
    # Create two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📝 House Features")
        
        # Input fields
        square_feet = st.slider(
            "Square Feet",
            min_value=500,
            max_value=5000,
            value=2000,
            step=50,
            help="Total living area in square feet"
        )
        
        bedrooms = st.selectbox(
            "Bedrooms",
            options=[1, 2, 3, 4, 5, 6],
            index=2,
            help="Number of bedrooms"
        )
        
        bathrooms = st.selectbox(
            "Bathrooms",
            options=[1, 2, 3, 4],
            index=1,
            help="Number of bathrooms"
        )
        
        age = st.slider(
            "House Age (years)",
            min_value=0,
            max_value=100,
            value=10,
            help="Age of the house in years"
        )
        
        garage = st.selectbox(
            "Garage Spaces",
            options=[0, 1, 2, 3],
            index=1,
            help="Number of garage spaces"
        )
        
        location_score = st.slider(
            "Location Score",
            min_value=1.0,
            max_value=10.0,
            value=7.0,
            step=0.5,
            help="Location rating (1=Poor, 10=Excellent)"
        )
        
        col_pool, col_garden = st.columns(2)
        with col_pool:
            has_pool = st.checkbox("Has Pool 🏊", value=False)
        with col_garden:
            has_garden = st.checkbox("Has Garden 🌳", value=True)
    
    with col2:
        st.markdown("### 💰 Price Prediction")
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'SquareFeet': [square_feet],
            'Bedrooms': [bedrooms],
            'Bathrooms': [bathrooms],
            'Age': [age],
            'Garage': [garage],
            'Location_Score': [location_score],
            'Has_Pool': [1 if has_pool else 0],
            'Has_Garden': [1 if has_garden else 0]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Display prediction
        st.markdown(f"""
        <div class="prediction-box">
            <p style="margin: 0; font-size: 1.2rem;">Estimated Price</p>
            <p class="prediction-value">${prediction:,.0f}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature summary
        st.markdown("### 📊 Your House Summary")
        
        summary_col1, summary_col2 = st.columns(2)
        
        with summary_col1:
            st.metric("Square Feet", f"{square_feet:,}")
            st.metric("Bedrooms", bedrooms)
            st.metric("Bathrooms", bathrooms)
            st.metric("Age", f"{age} years")
        
        with summary_col2:
            st.metric("Garage Spaces", garage)
            st.metric("Location Score", f"{location_score}/10")
            st.metric("Pool", "Yes ✓" if has_pool else "No")
            st.metric("Garden", "Yes ✓" if has_garden else "No")
        
        # Price per square foot
        price_per_sqft = prediction / square_feet
        st.markdown(f"**Price per sq ft:** ${price_per_sqft:,.2f}")
    
    # Feature importance section
    st.markdown("---")
    st.markdown("### 🔍 What Affects House Prices?")
    
    feature_importance = pd.DataFrame({
        'Feature': ['SquareFeet', 'Bedrooms', 'Bathrooms', 'Age', 'Garage', 'Location_Score', 'Has_Pool', 'Has_Garden'],
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    import plotly.express as px
    fig = px.bar(
        feature_importance,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Feature Importance',
        color='Importance',
        color_continuous_scale='Blues'
    )
    fig.update_layout(
        showlegend=False,
        height=400,
        xaxis_title="Importance Score",
        yaxis_title=""
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #888;'>Built with Streamlit | ML Learning Project</p>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
