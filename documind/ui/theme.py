"""Visual theme for the DocuMind AI Streamlit interface.

The base colours come from .streamlit/config.toml (official Streamlit theme
settings). The CSS below only styles our own helper classes (.dm-*), so it
does not depend on fragile internal Streamlit selectors.
"""

APP_NAME = "DocuMind AI"
APP_SUBTITLE = (
    "Intelligent RAG Pipeline with Chunking Strategy Evaluation and Recommendation"
)

THEME_CSS = """
<style>
.dm-hero {
    background: linear-gradient(135deg, #111A36 0%, #1B2452 55%, #2A1F55 100%);
    border: 1px solid #2B3A66;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.1rem;
}
.dm-hero h1 {
    color: #F3F6FF;
    font-size: 2rem;
    margin: 0 0 0.35rem 0;
    letter-spacing: 0.2px;
}
.dm-hero p {
    color: #B9C4E2;
    margin: 0;
    font-size: 0.98rem;
}
.dm-badge {
    display: inline-block;
    background: #2A2358;
    color: #CFC6FF;
    border: 1px solid #4A3F8F;
    border-radius: 999px;
    padding: 0.15rem 0.65rem;
    font-size: 0.78rem;
    margin-top: 0.55rem;
}
.dm-card {
    background: #131B32;
    border: 1px solid #263253;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.8rem;
}
.dm-card h4 {
    color: #E7ECFA;
    margin: 0 0 0.35rem 0;
}
.dm-muted {
    color: #9AA8CB;
    font-size: 0.86rem;
}
.dm-answer {
    background: #141E3A;
    border-left: 4px solid #8B7CF6;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin: 0.4rem 0 0.6rem 0;
}
.dm-extractive {
    border-left-color: #5B8DEF;
}
.dm-insufficient {
    border-left-color: #E0A64B;
}
</style>
"""


def hero_html(title: str, subtitle: str, badge: str | None = None) -> str:
    """HTML for the page header block."""
    badge_html = f'<span class="dm-badge">{badge}</span>' if badge else ""
    return (
        f'<div class="dm-hero"><h1>{title}</h1>'
        f"<p>{subtitle}</p>{badge_html}</div>"
    )


__all__ = ["APP_NAME", "APP_SUBTITLE", "THEME_CSS", "hero_html"]
