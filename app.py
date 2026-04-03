import streamlit as st
import requests

# Page Config
st.set_page_config(page_title="Support AI", page_icon="🎫")

st.title("🎫 Smart Support Ticket Classifier")
st.markdown("---")

st.write("Enter the customer's message below to automatically detect the **Ticket Type**.")

# User Input
ticket_text = st.text_area("Ticket Content:", height=150, placeholder="e.g., I need a refund for my last order...")

if st.button("Analyze Ticket"):
    if not ticket_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Classifying..."):
            try:
                # Call the Backend API
                payload = {"text": ticket_text}
                response = requests.post("http://127.0.0.1:8000/predict", json=payload)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display Results
                    st.success("Classification Complete!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Detected Category", result['category'])
                    with col2:
                        st.metric("Confidence Score", result['confidence'])
                        
                    st.info(f"**Cleaned text used for AI:** {result['processed_text']}")
                else:
                    st.error(f"Backend Error: {response.text}")
            except Exception as e:
                st.error(f"Connection Failed: Ensure the backend is running on port 8000. Error: {e}")

st.sidebar.title("Project Info")
st.sidebar.info("This system uses a **Random Forest** model with **TF-IDF** vectorization to categorize support requests with high precision.")