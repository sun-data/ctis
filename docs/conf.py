# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import glob
import os
import subprocess
import sys

package_path = os.path.abspath('../')
sys.path.insert(0, package_path)
os.environ['PYTHONPATH'] = ';'.join((package_path, os.environ.get('PYTHONPATH', '')))

# -- Project information -----------------------------------------------------

project = 'ctis'
copyright = '2024, Roy T. Smart, Jacob D. Parker, Charles C. Kankelborg'
author = 'Roy T. Smart, Jacob D. Parker, Charles C. Kankelborg'

numfig = True

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.napoleon',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.inheritance_diagram',
    'sphinx.ext.viewcode',
    'sphinxcontrib.bibtex',
    'jupyter_sphinx',
    'nbsphinx',
    'sphinx_codeautolink',
]
autosummary_generate = True  # Turn on sphinx.ext.autosummary
autosummary_imported_members = True
autosummary_ignore_module_all = False

autodoc_typehints = "description"

# Put a link to download the notebook at the top of each tutorial page.
# nbsphinx copies each notebook, with the outputs from executing it,
# into the build next to its page, so the link is relative to the page.
# The link is raw HTML because nbsphinx turns a reST link to a notebook into
# a link to that notebook's page.
nbsphinx_prolog = r"""
{% set notebook = env.docname.split('/')[-1] + '.ipynb' %}

.. note::

    Download this tutorial as a Jupyter notebook: |notebook|

.. |notebook| raw:: html

    <a href="{{ notebook|e }}" download>{{ notebook|e }}</a>
"""

graphviz_output_format = 'png'
inheritance_graph_attrs = dict(rankdir='TB')

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# This pattern also affects html_static_path and html_extra_path.
# directories to ignore when looking for source files.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.

html_theme = 'pydata_sphinx_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# Copy the slide decks in `_extra/talks/` into the build unchanged.
html_extra_path = ['_extra']

# Regenerate the figures for each talk so that they always match the current
# version of this package.
# The figures are made in a subprocess because the agg backend they need
# would break the jupyter-sphinx figures if it were set in this process.
talks = os.path.join(os.path.dirname(__file__), '_extra', 'talks')
for script in sorted(glob.glob(os.path.join(talks, '*', 'make_figures.py'))):
    subprocess.run(
        [sys.executable, script],
        check=True,
        env=dict(os.environ, MPLBACKEND='agg'),
    )

html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/sun-data/ctis",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/ctis/",
            "icon": "fa-brands fa-python",
        },
    ],
    "analytics": {
        "google_analytics_id": "G-29NL9HVHYG",
    },
    # Put the links to the pages in one dropdown in the header.
    # Side by side, their long titles wrap the header onto three rows,
    # which take up a fifth of a laptop screen on every page.
    "header_links_before_dropdown": 0,
    "header_dropdown_text": "Contents",
}

# https://github.com/readthedocs/readthedocs.org/issues/2569
master_doc = 'index'

bibtex_bibfiles = ['refs.bib']
bibtex_default_style = 'plain'
bibtex_reference_style = 'author_year'

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'matplotlib': ('https://matplotlib.org/stable', None),
    'astropy': ('https://docs.astropy.org/en/stable/', None),
    'named_arrays': ('https://named-arrays.readthedocs.io/en/stable/', None),
    'optika': ('https://optika.readthedocs.io/en/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'h5py': ('https://docs.h5py.org/en/stable/', None),
}
