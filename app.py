import streamlit as st
import pickle
import re
import nltk
import PyPDF2
import time

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# --- 1. SETUP & STYLING ---
st.set_page_config(page_title="Smart Resume AI", page_icon="📄", layout="wide")

# Custom CSS for a clean, modern look
st.markdown("""
    <style>
    /* Center the main title */
    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        color: #4A90E2;
        margin-bottom: 10px;
    }
    
    /* Subtitle style */
    .sub-title {
        text-align: center;
        color: #666;
        margin-bottom: 30px;
    }
    
    /* Custom button style */
    div.stButton > button {
        background-color: #4CAF50;
        color: white;
        font-size: 20px;
        font-weight: bold;
        border-radius: 10px;
        border: none;
        padding: 10px 24px;
        width: 100%;
        transition: all 0.3s;
    }
    div.stButton > button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    
    /* Result card styling */
    .result-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. LOAD MODELS ---
try:
    clf = pickle.load(open('clf.pkl', 'rb'))
    tfidf = pickle.load(open('tfidf.pkl', 'rb'))
    le = pickle.load(open('encoder.pkl', 'rb'))
except FileNotFoundError:
    st.error("⚠️ System Error: Model files not found. Please run 'train_model.py' first.")
    st.stop()

# --- 3. HELPER FUNCTIONS ---
def clean_resume(text):
    text = re.sub('http\S+\s*', ' ', text)
    text = re.sub('RT|cc', ' ', text)
    text = re.sub('#\S+', '', text)
    text = re.sub('@\S+', '  ', text)
    text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', r' ', text)
    text = re.sub('\s+', ' ', text)
    return text

def input_pdf_text(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in range(len(reader.pages)):
        page = reader.pages[page]
        text += str(page.extract_text())
    return text

# --- 4. SIDEBAR ---
with st.sidebar:
    st.title("ℹ️ Instructions")
    st.info("""
    1. **Upload a Resume**: Supports PDF or Text files.
    2. **Paste Job Description**: Copy from LinkedIn/Indeed.
    3. **Click Analyze**: Get a match score and category prediction.
    """)
    st.write("---")
    st.write("Developed with ❤️ using Python By   Dinesh Ghimire")

# --- 5. MAIN APP LAYOUT ---

# Title Section
st.markdown('<div class="main-title"> Smart Resume Scanner</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Optimize your hiring process with AI-powered analysis</div>', unsafe_allow_html=True)

# Input Section (2 Columns)
col1, col2 = st.columns(2, gap="medium")

with col1:
    st.markdown("### 📄 Upload Resume")
    uploaded_file = st.file_uploader("Choose a file", type=['pdf', 'txt'], label_visibility="collapsed")
    
    resume_text = ""
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            resume_text = input_pdf_text(uploaded_file)
        else:
            resume_text = str(uploaded_file.read(), "utf-8")
        st.success("✅ File uploaded successfully")
    else:
        resume_text = st.text_area("Or paste resume text here", height=300)

with col2:
    st.markdown("### 💼 Job Description")
    job_description = st.text_area("Paste JD here", height=300, label_visibility="collapsed", placeholder="Paste the job description here...")

# Analyze Button
st.write("###") # Spacer
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    analyze_button = st.button("🔍 Analyze Resume")

# --- 6. ANALYSIS LOGIC ---
if analyze_button:
    if resume_text and job_description:
        
        # Spinner animation
        with st.spinner("🤖 AI is analyzing profile matches..."):
            time.sleep(1) # Visual effect
            
            # Processing
            cleaned_resume = clean_resume(resume_text)
            cleaned_job = clean_resume(job_description)
            
            input_features = tfidf.transform([cleaned_resume])
            job_features = tfidf.transform([cleaned_job])
            
            prediction_id = clf.predict(input_features)[0]
            category_name = le.inverse_transform([prediction_id])[0]
            
            from sklearn.metrics.pairwise import cosine_similarity
            similarity = cosine_similarity(input_features, job_features)[0][0]
            match_percentage = round(similarity * 100, 2)

        # --- 7. DISPLAY RESULTS ---
        
        # Custom Result Section
        st.markdown("---")
        st.subheader("📊 Analysis Report")
        
        # Result Columns
        r1, r2 = st.columns(2)
        
        with r1:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f"**Predicted Category:**")
            st.markdown(f"## {category_name}")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with r2:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f"**Match Compatibility:**")
            
            # Color logic
            if match_percentage >= 75:
                color_code = "green"
                msg = "🌟 Excellent Match!"
                st.balloons()
            elif match_percentage >= 50:
                color_code = "orange"
                msg = "⚠️ Potential Match"
            else:
                color_code = "red"
                msg = "❌ Low Match"
                
            st.markdown(f"<h2 style='color:{color_code}'>{match_percentage}%</h2>", unsafe_allow_html=True)
            st.markdown(f"*{msg}*")
            st.progress(int(match_percentage))
            st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("⚠️ Please upload a resume and paste a job description first.")