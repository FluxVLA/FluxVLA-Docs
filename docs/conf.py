import os

project = "FluxVLA"
author = "Wayne Mao"
release = "0.1.0"
version = "latest"
locale = os.environ["DOC_LANG"]
language = {"zh": "zh_CN", "en": "en"}[locale]
extensions = ["myst_parser", "sphinx.ext.mathjax", "sphinx_copybutton"]
html_search_language = locale
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_nav_level": 2,
    "navigation_depth": 4,
    "header_links_before_dropdown": 12,
    "github_url": "https://github.com/FluxVLA/FluxVLA",
}
html_sidebars = {"**": ["sidebar-nav-bs.html"]}
html_copy_source = False
html_show_sourcelink = False
assets = f"source-{locale}/_static"
html_static_path = [assets, "shared"]
html_logo = f"{assets}/svg/FluxVLA-Engine-logo-RGB.png"
html_favicon = f"{assets}/svg/html_logo.svg"
html_css_files = ["css/custom.css", "css/lang-switcher.css"]
html_js_files = ["lang-switcher.js"]