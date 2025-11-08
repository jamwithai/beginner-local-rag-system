import logging
import os

import streamlit as st

from src.utils import setup_logging

# Initialize logger
setup_logging()  # Set up logging configuration
logger = logging.getLogger(__name__)

# Set page config with title, icon, and layout
st.set_page_config(
    page_title="MariQ AI- Your Conversational Platform", page_icon="🤖"
)


# Custom CSS to style the page and sidebar
def apply_custom_css() -> None:
    """Applies custom CSS styling to the Streamlit page and sidebar."""
    st.markdown(
        """
        <style>
    /* Main background and text colors */
    body { background-color: #f8fafc; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial; }
    .sidebar .sidebar-content { background-color: #0f172a; color: #ffffff; padding: 20px; border-right: 2px solid rgba(15,23,42,0.06); }
    .sidebar h2, .sidebar h4 { color: #ffffff; }
    .block-container { background-color: #ffffff; border-radius: 12px; padding: 22px; box-shadow: 0 8px 24px rgba(2,6,23,0.06); border: 1px solid rgba(2,6,23,0.04); }
    /* Center content inside columns */
    .stColumn { text-align: center; }
    /* Footer styling */
    .footer-text { font-size: 1rem; font-weight: 600; color: #475569; text-align: center; margin-top: 12px; }
    /* Modern button styles */
    .stButton button { background-color: #0ea5a0; color: #ffffff; border-radius: 8px; padding: 10px 18px; font-size: 15px; border: none; box-shadow: 0 6px 18px rgba(14,165,160,0.08); }
    .stButton button:hover { background-color: #089e95; color: #ffffff; }
    .stButton button:focus { outline: 2px solid rgba(14,165,160,0.22); }
    /* Headings */
    h1, h2, h3, h4 { color: #0f172a; }
    /* Chat message / content accents */
    .stChatMessage { background-color: #eef2ff; color: #3730a3; padding: 12px; border-radius: 8px; margin-bottom: 10px; }
    .stChatMessage.user { background-color: #0ea5a0; color: #ffffff; }
    /* Links and inline code */
    .stMarkdown a { color: #0ea5a0; text-decoration: none; }
    .stMarkdown a:hover { text-decoration: underline; }
    .stMarkdown code { background: rgba(2,6,23,0.04); padding: 2px 6px; border-radius: 4px; color: #0f172a; }
    </style>
        """,
        unsafe_allow_html=True,
    )
    logger.info("Applied custom CSS styling.")


# Function to display logo or placeholder
def display_logo(logo_path: str) -> None:
    """Displays the logo in the sidebar or a placeholder if the logo is not found.

    Args:
        logo_path (str): The file path for the logo image.
    """
    if os.path.exists(logo_path):
        st.sidebar.image(logo_path, width=250)
        logger.info("Logo displayed.")
    else:
        st.sidebar.markdown("### Logo Placeholder")
        logger.warning("Logo not found, displaying placeholder.")


# Function to display main content
def display_main_content() -> None:
    """Displays the main welcome content on the page."""
    st.title("Personal Document Assistant 📄")
    st.markdown(
        """
        Welcome to the AI-Powered Document Retrieval Assistant 👋
                
        This app allows you to interact with an AI-powered assistant and upload documents for processing and retrieval.
        
        **Features:**
        - **Chatbot**: Have a conversation with the AI using the latest LLM model.
        - **Document Upload**: Upload PDFs and retrieve data from them using OpenSearch as a Hybrid RAG System.
        
        **Choose a page from the sidebar to begin!**
        """
    )
    logger.info("Displayed main welcome content.")


# Function to display sidebar content
def display_sidebar_content() -> None:
    """Displays headers and footer content in the sidebar."""
    st.sidebar.markdown(
        "<h2 style='text-align: center;'>MariQ AI</h2>", unsafe_allow_html=True
    )
    st.sidebar.markdown(
        "<h4 style='text-align: center;'>Your Conversational Platform</h4>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        """
        <div class="footer-text">
            © 2025 MariQ AI
        </div>
        """,
        unsafe_allow_html=True,
    )
    logger.info("Displayed sidebar content.")


# Main execution
if __name__ == "__main__":
    apply_custom_css()
    display_logo("images/mariqai_logo.png")
    display_sidebar_content()
    display_main_content()
