import streamlit as st
from main import app

st.title("Diet Agent(Gemini + LangGraph)")

user_input = st.text_area("Enter your details")

if st.button("Generate"):
    if not user_input.strip():
        st.error("Please enter a prompt.")
    else:
        result = app.invoke({"input": user_input, "output": ""})
        st.subheader("Diet Response")
        st.write(result["output"])