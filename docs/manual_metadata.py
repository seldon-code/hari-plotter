"""Search and sharing metadata for the HTML manual."""

import html
import json
import re
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

BASE = "https://seldon-code.github.io/hari-plotter/"
PREVIEW = BASE + "_static/preview.png"
SUMMARIES = {
    "index": (
        "Explore a Seldon simulation in Python. Plot how opinions change over "
        "time and compare the groups that form in the network."
    ),
    "installation": (
        "Install Hari Plotter and its Python dependencies before working "
        "through the examples for Seldon output."
    ),
    "examples_page": (
        "Choose a network or plotting example to work through in a notebook "
        "with Hari Plotter."
    ),
    "examples/graph": (
        "Read a network into Hari Plotter, inspect its nodes and connections "
        "and work through the graph example."
    ),
    "examples/plotter": (
        "Build a figure from a Seldon simulation and see how Hari Plotter lays "
        "out the panels in the notebook example."
    ),
}


def describe(app, pagename, templatename, context, doctree):
    """Use the page title without any HTML from a code or math role."""
    text = context.get("title") or pagename.rsplit("/", 1)[-1]
    title = " ".join(html.unescape(re.sub(r"<[^>]*>", "", text)).split())
    label = title if pagename == "index" else f"{title} | Hari Plotter"
    summary = SUMMARIES.get(pagename)
    if not summary:
        summary = f"{title} in the Hari Plotter manual for plotting Seldon simulations in Python."
    url = context.get("pageurl") or BASE + app.builder.get_target_uri(pagename)
    fields = {
        "description": summary,
        "og:url": url,
        "og:title": label,
        "og:type": "website",
        "og:description": summary,
        "og:image": PREVIEW,
        "og:image:width": "1200",
        "og:image:height": "630",
        "og:image:alt": "Opinion trajectories in Hari Plotter",
        "twitter:card": "summary_large_image",
        "twitter:title": label,
        "twitter:description": summary,
        "twitter:image": PREVIEW,
    }
    tags = [
        context.get("metatags", ""),
        '<meta name="color-scheme" content="light dark">',
        '<link rel="service-doc" href="https://seldon-code.github.io/hari-plotter/llms.txt">',
    ]
    for key, value in fields.items():
        attr = "property" if key.startswith("og:") else "name"
        tags.append(f'<meta {attr}="{key}" content="{html.escape(value, quote=True)}">')
    if pagename == "index":
        record = {
            "@context": "https://schema.org",
            "@type": "SoftwareSourceCode",
            "name": "Hari Plotter",
            "url": BASE,
            "image": PREVIEW,
            "description": SUMMARIES["index"],
            "programmingLanguage": "Python",
            "codeRepository": "https://github.com/seldon-code/hari-plotter",
        }
        tags.append(f'<script type="application/ld+json">{json.dumps(record)}</script>')
    context["metatags"] = "\n".join(tags)


def sitemap(app, exception):
    """Only advertise pages in the current manual, even on incremental builds."""
    if exception is not None or app.builder.name != "html":
        return
    tree = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for name in sorted(app.env.found_docs):
        uri = app.builder.get_target_uri(name)
        if (Path(app.outdir) / uri).is_file():
            ET.SubElement(ET.SubElement(tree, "url"), "loc").text = BASE + uri
    ET.ElementTree(tree).write(
        Path(app.outdir) / "sitemap.xml", encoding="utf-8", xml_declaration=True
    )
    wk_src = Path(app.confdir) / ".well-known"
    if wk_src.is_dir():
        shutil.copytree(wk_src, Path(app.outdir) / ".well-known", dirs_exist_ok=True)
    (Path(app.outdir) / ".nojekyll").touch()


def setup(app):
    app.connect("html-page-context", describe)
    app.connect("build-finished", sitemap)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
