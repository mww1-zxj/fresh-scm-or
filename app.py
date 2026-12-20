"""Optional Streamlit viewer: streamlit run app.py (reads outputs/metrics.json)."""
import json
try:
    import streamlit as st
except ImportError:
    raise SystemExit("pip install streamlit")
m=json.load(open('outputs/metrics.json'))
st.title('生鲜即时零售 OR 决策系统')
st.json(m['data']); st.json(m['backtest']['overall'])
