"""
LogiAI - Login Portal Module
"""
import streamlit as st
import os
from PIL import Image
from utils.config import THEME, LOGO_PATH
from modules.auth import authenticate_user, register_user

def render_login_page():
    """Renders the Enterprise Login Portal."""
    
    # Outer layout container for centering
    _, col_center, _ = st.columns([1, 2.2, 1])

    with col_center:
        st.write("")
        
        # Brand Card Header
        if os.path.exists(LOGO_PATH):
            st.image(str(LOGO_PATH), width=240)
        else:
            st.markdown("# Logi**AI**")
            st.caption("AI-POWERED SUPPLY CHAIN RISK MANAGEMENT")

        with st.container(border=True):
            st.markdown("### Supply Chain Operations Portal")
            st.caption("Authenticate with your credentials to access live risk intelligence")
            st.divider()

            tab_login, tab_register = st.tabs(["🔐 Sign In", "📝 Create Operator Account"])

            # --- TAB 1: SIGN IN ---
            with tab_login:
                # Handle demo quick-fill state
                if "login_user_input" not in st.session_state:
                    st.session_state["login_user_input"] = ""
                if "login_pwd_input" not in st.session_state:
                    st.session_state["login_pwd_input"] = ""

                with st.form("login_form"):
                    uname = st.text_input("Username", value=st.session_state["login_user_input"], placeholder="e.g. admin or dispatcher")
                    pwd = st.text_input("Password", value=st.session_state["login_pwd_input"], type="password", placeholder="Enter your password")
                    
                    remember_me = st.checkbox("Keep me signed in for this session", value=True)
                    login_btn = st.form_submit_button("🚀 Secure Sign In", use_container_width=True)

                if login_btn:
                    if not uname or not pwd:
                        st.error("Please provide both username and password.")
                    else:
                        user_data = authenticate_user(uname, pwd)
                        if user_data:
                            st.session_state["authenticated"] = True
                            st.session_state["user"] = user_data
                            st.success(f"✓ Welcome back, {user_data['full_name']}!")
                            st.rerun()
                        else:
                            st.error("❌ Invalid username or password. Please try again.")

                # Quick Demo Credentials Box
                st.write("")
                st.info("🔑 **Demo Credentials (1-Click Fill):**")

                c_d1, c_d2, c_d3 = st.columns(3)
                with c_d1:
                    if st.button("👤 Admin\n(admin / admin)", use_container_width=True):
                        st.session_state["login_user_input"] = "admin"
                        st.session_state["login_pwd_input"] = "admin"
                        st.rerun()
                with c_d2:
                    if st.button("🚛 Dispatcher\n(dispatcher / dispatch123)", use_container_width=True):
                        st.session_state["login_user_input"] = "dispatcher"
                        st.session_state["login_pwd_input"] = "dispatch123"
                        st.rerun()
                with c_d3:
                    if st.button("📈 Analyst\n(analyst / analyst123)", use_container_width=True):
                        st.session_state["login_user_input"] = "analyst"
                        st.session_state["login_pwd_input"] = "analyst123"
                        st.rerun()

            # --- TAB 2: REGISTER ---
            with tab_register:
                with st.form("register_form"):
                    r_full_name = st.text_input("Full Name", placeholder="e.g. John Doe")
                    r_uname = st.text_input("Desired Username", placeholder="e.g. jdoe")
                    r_email = st.text_input("Work Email", placeholder="e.g. jdoe@company.com")
                    r_role = st.selectbox("Operational Role", [
                        "Supply Chain Ops Director",
                        "Senior Dispatch Officer",
                        "Risk & Compliance Analyst",
                        "Regional Hub Manager",
                        "Freight Logistics Coordinator"
                    ])
                    r_pwd = st.text_input("Password", type="password", placeholder="At least 4 characters")
                    r_pwd_conf = st.text_input("Confirm Password", type="password", placeholder="Repeat password")

                    reg_submit = st.form_submit_button("Register New Operator", use_container_width=True)

                if reg_submit:
                    if r_pwd != r_pwd_conf:
                        st.error("Passwords do not match.")
                    else:
                        success, msg = register_user(r_uname, r_pwd, r_full_name, r_email, r_role)
                        if success:
                            st.success(f"{msg} You can now sign in using the 'Sign In' tab.")
                        else:
                            st.error(msg)

            st.divider()
            st.caption("🔒 AES-256 / SHA-256 Cryptographic Salted Storage • Local Secure Flat-File Store")
