# Configuration file for the Sphinx documentation builder.

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import tmmax

# -- Project information

project = 'TMMax'
copyright = '2025, Bahrem S. Danis'
author = 'Bahrem S. Danis'

release = tmmax.__version__
version = ".".join(release.split(".")[:2])

# -- General configuration

extensions = [
    'sphinx.ext.duration',
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx_favicon',
    'sphinxcontrib.bibtex',
    'nbsphinx',
]

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'sphinx': ('https://www.sphinx-doc.org/en/master/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'jax': ('https://docs.jax.dev/en/latest/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}
intersphinx_disabled_domains = ['std']

autodoc_member_order = 'bysource'
autodoc_typehints = 'signature'
python_use_unqualified_type_names = True
maximum_signature_line_length = 100

templates_path = ['_templates']

# -- Options for HTML output

html_theme = 'furo'

# -- Options for EPUB output
epub_show_urls = 'footnote'


html_static_path = ["_static"]

html_extra_path = ["_extra"]  # llms.txt: the index for language models

html_css_files = ["custom.css"]

favicons = [
    {"rel": "icon", "sizes": "16x16", "href": "favicon_16_16.png"},
    {"rel": "icon", "sizes": "32x32", "href": "favicon_32_32.png"},
    {"rel": "apple-touch-icon", "sizes": "180x180", "href": "favicon_180_180.png"},
]

html_title = "TMMax: transfer matrix method with jax"

html_logo = "_static/logo_tmmax.png"

bibtex_bibfiles = ["refs.bib"]

math_number_all = True

nbsphinx_execute = "always"
nbsphinx_timeout = 600
nbsphinx_allow_errors = False

# annotations such as ``R: Array`` point at several classes with a field of that name
suppress_warnings = ["ref.python"]

LEGACY = ("tmm", "data", "analysis", "plots", "angle", "fresnel", "wavevector", "reflect_transmit", "cascaded_matmul")


def _literal_legacy_docstring(app, what, name, obj, options, lines):
    """The docstrings of version 1.0 are plain text, not reStructuredText: show them as they are."""
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "tmmax" and parts[1] in LEGACY and any(line.strip() for line in lines):
        lines[:] = ["::", ""] + ["   " + line for line in lines] + [""]


def _llms_full(app, exception):
    """Join the guide for coding agents into one file next to ``llms.txt``."""
    if exception is None and app.builder.format == "html":
        guide = Path(tmmax.__file__).parent / ".agents" / "skills" / "tmmax"
        files = [guide / "SKILL.md", *(guide / "references" / f"{name}.md" for name in ("recipes", "materials", "material_table", "api"))]
        Path(app.outdir, "llms-full.txt").write_text("\n\n".join(f.read_text(encoding="utf-8") for f in files), encoding="utf-8", newline="\n")


def setup(app):
    app.connect("autodoc-process-docstring", _literal_legacy_docstring, priority=400)
    app.connect("build-finished", _llms_full)
