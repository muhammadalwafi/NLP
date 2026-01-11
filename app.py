import streamlit as st
import pickle
import re
import pandas as pd
import numpy as np

# ============================
# PAGE CONFIGURATION
# ============================
st.set_page_config(
    page_title="Amazon Sentiment Analyzer",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================
# CUSTOM CSS
# ============================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF9900;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .positive-box {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .negative-box {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    .neutral-box {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #FF9900;
    }
</style>
""", unsafe_allow_html=True)

# ============================
# LOAD MODELS
# ============================
@st.cache_resource
def load_models():
    """Load pre-trained models and vectorizer"""
    try:
        with open('svm_model.pkl', 'rb') as f:
            svm_model = pickle.load(f)
        with open('rf_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        return svm_model, rf_model, tfidf, None
    except FileNotFoundError as e:
        return None, None, None, str(e)
    except Exception as e:
        return None, None, None, f"Error loading models: {str(e)}"

# ============================
# TEXT PREPROCESSING
# ============================
def preprocess_text(text):
    """Clean and preprocess review text (same as training)"""
    text = str(text).lower()  # Convert to lowercase
    text = re.sub(r'[^a-z\s]', '', text)  # Remove special characters and numbers
    return text

# ============================
# LOAD MODELS ON STARTUP
# ============================
svm_model, rf_model, tfidf, error_msg = load_models()

# ============================
# HEADER
# ============================
st.markdown('<p class="main-header">📦 Amazon Review Sentiment Analyzer</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyze customer sentiment using Machine Learning</p>', unsafe_allow_html=True)

# Check if models loaded successfully
if error_msg:
    st.error(f"⚠️ {error_msg}")
    st.info("""
    **Missing model files!** Please ensure these files are in the same directory as app.py:
    - `svm_model.pkl`
    - `rf_model.pkl`
    - `tfidf_vectorizer.pkl`
    
    Run the Jupyter Notebook first to train and save the models.
    """)
    st.stop()

# ============================
# SIDEBAR - INFO & SETTINGS
# ============================
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app uses **Machine Learning** models trained on Amazon reviews to predict sentiment.
    
    **Models Used:**
    - 🔵 Support Vector Machine (SVM)
    - 🟢 Random Forest Classifier
    
    **Sentiment Categories:**
    - 🟢 **Positive** (4-5 stars)
    - 🟡 **Neutral** (3 stars)
    - 🔴 **Negative** (1-2 stars)
    """)
    
    st.markdown("---")
    
    st.header("⚙️ Settings")
    model_choice = st.radio(
        "Select Model:",
        ["Both Models", "SVM Only", "Random Forest Only"],
        index=0
    )
    
    show_confidence = st.checkbox("Show preprocessing steps", value=False)
    
    st.markdown("---")
    st.markdown("**📊 Model Performance**")
    st.metric("SVM Accuracy", "~76%")
    st.metric("Random Forest Accuracy", "~77%")

# ============================
# MAIN CONTENT - TABS
# ============================
tab1, tab2 = st.tabs(["🔍 Single Review", "📊 Batch Analysis"])

# ============================
# TAB 1: SINGLE REVIEW ANALYSIS
# ============================
with tab1:
    st.subheader("Analyze a Single Review")
    
    # Example buttons
    col1, col2, col3 = st.columns(3)
    
    example_positive = "This product is amazing! High quality and works perfectly. Highly recommend!"
    example_neutral = "The item is okay, but I expected better for the price. Average quality."
    example_negative = "Terrible experience! The device broke after 2 days. Complete waste of money."
    
    with col1:
        if st.button("📗 Try Positive Example", width='stretch'):
            st.session_state['review_text'] = example_positive
    
    with col2:
        if st.button("📙 Try Neutral Example", width='stretch'):
            st.session_state['review_text'] = example_neutral
    
    with col3:
        if st.button("📕 Try Negative Example", width='stretch'):
            st.session_state['review_text'] = example_negative
    
    # Text input
    review_input = st.text_area(
        "Enter your review:",
        placeholder="e.g., Great product! Fast shipping and excellent quality.",
        height=150,
        key="review_text"
    )
    
    # Analyze button
    col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
    
    with col_btn1:
        analyze_button = st.button("🔍 Analyze Sentiment", type="primary", width='stretch')
    
    with col_btn2:
        if st.button("🗑️ Clear", width='stretch'):
            st.session_state['review_text'] = ''
            st.rerun()
    
    # Analysis logic
    if analyze_button and review_input.strip():
        with st.spinner("Analyzing..."):
            # Preprocess
            clean_review = preprocess_text(review_input)
            vectorized_review = tfidf.transform([clean_review])
            
            # Show preprocessing if enabled
            if show_confidence:
                with st.expander("🔧 Preprocessing Steps"):
                    st.write("**Original Review:**")
                    st.code(review_input)
                    st.write("**After Cleaning:**")
                    st.code(clean_review)
                    st.write("**TF-IDF Features:** Vector shape:", vectorized_review.shape)
            
            st.markdown("---")
            st.subheader("📊 Prediction Results")
            
            # Predictions
            results_col1, results_col2 = st.columns(2)
            
            if model_choice in ["Both Models", "SVM Only"]:
                with results_col1:
                    svm_pred = svm_model.predict(vectorized_review)[0]
                    
                    st.markdown("### 🔵 SVM Model")
                    
                    if svm_pred == "Positive":
                        st.markdown(f'<div class="result-box positive-box"><h2>🟢 {svm_pred}</h2></div>', unsafe_allow_html=True)
                    elif svm_pred == "Neutral":
                        st.markdown(f'<div class="result-box neutral-box"><h2>🟡 {svm_pred}</h2></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="result-box negative-box"><h2>🔴 {svm_pred}</h2></div>', unsafe_allow_html=True)
            
            if model_choice in ["Both Models", "Random Forest Only"]:
                with results_col2:
                    rf_pred = rf_model.predict(vectorized_review)[0]
                    
                    st.markdown("### 🟢 Random Forest")
                    
                    if rf_pred == "Positive":
                        st.markdown(f'<div class="result-box positive-box"><h2>🟢 {rf_pred}</h2></div>', unsafe_allow_html=True)
                    elif rf_pred == "Neutral":
                        st.markdown(f'<div class="result-box neutral-box"><h2>🟡 {rf_pred}</h2></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="result-box negative-box"><h2>🔴 {rf_pred}</h2></div>', unsafe_allow_html=True)
            
            # Agreement check
            if model_choice == "Both Models":
                if svm_pred == rf_pred:
                    st.success(f"✅ Both models agree: **{svm_pred}**")
                else:
                    st.warning(f"⚠️ Models disagree: SVM says **{svm_pred}**, RF says **{rf_pred}**")
    
    elif analyze_button:
        st.warning("⚠️ Please enter a review to analyze.")

# ============================
# TAB 2: BATCH ANALYSIS
# ============================
with tab2:
    st.subheader("Batch Analysis from CSV")
    st.markdown("Upload a CSV file with a column named **`review_content`** to analyze multiple reviews at once.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            
            if 'review_content' not in df_batch.columns:
                st.error("❌ CSV must contain a column named 'review_content'")
            else:
                st.success(f"✅ Loaded **{len(df_batch)}** reviews")
                
                # Show preview
                with st.expander("👀 Preview Data (first 5 rows)"):
                    st.dataframe(df_batch.head(), width='stretch')
                
                if st.button("🔍 Analyze All Reviews", type="primary"):
                    with st.spinner("Analyzing all reviews..."):
                        # Preprocess
                        df_batch['clean_text'] = df_batch['review_content'].apply(preprocess_text)
                        vectorized_batch = tfidf.transform(df_batch['clean_text'])
                        
                        # Predict
                        df_batch['SVM_Prediction'] = svm_model.predict(vectorized_batch)
                        df_batch['RF_Prediction'] = rf_model.predict(vectorized_batch)
                        
                        # Summary statistics
                        st.markdown("---")
                        st.subheader("📊 Summary Statistics")
                        
                        col_stat1, col_stat2, col_stat3 = st.columns(3)
                        
                        with col_stat1:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Total Reviews", len(df_batch))
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col_stat2:
                            svm_positive = (df_batch['SVM_Prediction'] == 'Positive').sum()
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("SVM: Positive", f"{svm_positive} ({svm_positive/len(df_batch)*100:.1f}%)")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col_stat3:
                            rf_positive = (df_batch['RF_Prediction'] == 'Positive').sum()
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("RF: Positive", f"{rf_positive} ({rf_positive/len(df_batch)*100:.1f}%)")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Distribution charts
                        st.markdown("---")
                        st.subheader("📈 Sentiment Distribution")
                        
                        chart_col1, chart_col2 = st.columns(2)
                        
                        with chart_col1:
                            st.markdown("**SVM Predictions**")
                            svm_counts = df_batch['SVM_Prediction'].value_counts()
                            st.bar_chart(svm_counts)
                        
                        with chart_col2:
                            st.markdown("**Random Forest Predictions**")
                            rf_counts = df_batch['RF_Prediction'].value_counts()
                            st.bar_chart(rf_counts)
                        
                        # Detailed results table
                        st.markdown("---")
                        st.subheader("📋 Detailed Results")
                        
                        display_cols = ['review_content', 'SVM_Prediction', 'RF_Prediction']
                        st.dataframe(df_batch[display_cols], width='stretch', height=400)
                        
                        # Download button
                        csv = df_batch.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="sentiment_analysis_results.csv",
                            mime="text/csv",
                            width='stretch'
                        )
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

# ============================
# FOOTER
# ============================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Amazon Review Sentiment Analyzer</strong></p>
    <p>Built with Streamlit • Powered by Scikit-learn • NLP Project 2026</p>
</div>
""", unsafe_allow_html=True)
