"""MOT Advisor web page. Each entry of the top menu is one module in app_pages."""

import streamlit as st

import api
from app_pages import about, advisor, ask, calculator, cases

st.set_page_config(page_title="MOT Advisor", page_icon=":material/directions_car:", layout="centered")
st.logo("logo.svg", size="large")

page = st.navigation([
    st.Page(advisor.render, title="Advisor", icon=":material/chat:", url_path="advisor", default=True),
    st.Page(ask.render, title="Ask the manual", icon=":material/menu_book:", url_path="ask"),
    st.Page(calculator.render, title="Risk calculator", icon=":material/speed:", url_path="calculator"),
    st.Page(cases.render, title="Saved cases", icon=":material/assignment:", url_path="cases"),
    st.Page(about.render, title="About", icon=":material/info:", url_path="about"),
], position="top")

health, _ = api.service_status()
if not health:
    st.warning(api.OFFLINE, icon=":material/cloud_off:")

page.run()
