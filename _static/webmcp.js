/* Client-side WebMCP tool registration for Sphinx documentation sites.
 * Registers read-only documentation discovery tools whenever a browser
 * exposes navigator.modelContext, document.modelContext, or window.toolManager.
 */
(function () {
  "use strict";

  function detectHost(win) {
    if (!win) return null;
    var nav = win.navigator;
    if (nav && nav.modelContext && typeof nav.modelContext.registerTool === "function") {
      return nav.modelContext;
    }
    var doc = win.document;
    if (doc && doc.modelContext && typeof doc.modelContext.registerTool === "function") {
      return doc.modelContext;
    }
    if (win.toolManager && typeof win.toolManager.registerTool === "function") {
      return win.toolManager;
    }
    return null;
  }

  function parseJsonLd(doc) {
    var nodes = [];
    if (!doc || typeof doc.querySelectorAll !== "function") return nodes;
    var scripts = doc.querySelectorAll('script[type="application/ld+json"]');
    for (var i = 0; i < scripts.length; i++) {
      try {
        var parsed = JSON.parse(scripts[i].textContent || "");
        if (parsed && Array.isArray(parsed["@graph"])) {
          nodes = nodes.concat(parsed["@graph"]);
        } else if (parsed && typeof parsed === "object") {
          nodes.push(parsed);
        }
      } catch (_err) {
        // Ignore malformed blocks.
      }
    }
    return nodes;
  }

  function resolveDocRoot(win, graph) {
    for (var i = 0; i < graph.length; i++) {
      var node = graph[i];
      if (node && node["@type"] === "SoftwareSourceCode" && typeof node.url === "string" && node.url) {
        return node.url.endsWith("/") ? node.url : node.url + "/";
      }
      if (node && node["@type"] === "WebPage" && node.isPartOf && typeof node.isPartOf.url === "string" && node.isPartOf.url) {
        var u = node.isPartOf.url;
        return u.endsWith("/") ? u : u + "/";
      }
    }
    var opts = win && win.DOCUMENTATION_OPTIONS;
    var rootRel = (opts && typeof opts.URL_ROOT === "string") ? opts.URL_ROOT : "./";
    try {
      var resolved = new URL(rootRel, win.location.href).href;
      return resolved.endsWith("/") ? resolved : resolved + "/";
    } catch (_err) {
      return "/";
    }
  }

  function readOverview(win) {
    var doc = win && win.document;
    var graph = parseJsonLd(doc);
    var software = null;
    var article = null;
    for (var i = 0; i < graph.length; i++) {
      var n = graph[i];
      if (!n || typeof n !== "object") continue;
      if (n["@type"] === "SoftwareSourceCode" && !software) software = n;
      if (n["@type"] === "ScholarlyArticle" && !article) article = n;
    }
    var descEl = doc && doc.querySelector ? doc.querySelector('meta[name="description"]') : null;
    var canonEl = doc && doc.querySelector ? doc.querySelector('link[rel="canonical"]') : null;
    var rootUrl = resolveDocRoot(win, graph);
    var canonicalUrl = (canonEl && canonEl.getAttribute("href")) || (win && win.location ? win.location.href : "");
    return {
      project: (software && software.name) || (doc ? doc.title : ""),
      title: doc ? doc.title : "",
      description: (descEl && descEl.getAttribute("content")) || (software && software.description) || "",
      canonicalUrl: canonicalUrl,
      siteUrl: rootUrl,
      version: (software && software.version) || "",
      license: (software && software.license) || "",
      repository: (software && software.codeRepository) || "",
      llmsTxtUrl: rootUrl + "llms.txt",
      llmsFullTxtUrl: rootUrl + "llms-full.txt",
      agentSkillsUrl: rootUrl + ".well-known/agent-skills/index.json",
      citation: article
        ? {
            title: article.headline || article.name || "",
            doi: article.identifier || article.url || "",
            year: article.datePublished || "",
          }
        : null,
    };
  }

  function parseLlmsPages(text) {
    var pages = [];
    var lines = String(text || "").split(/\r?\n/);
    var itemRe = /^\s*-\s+\[([^\]]+)\]\(([^)]+)\)(?::\s*(.*))?$/;
    for (var i = 0; i < lines.length; i++) {
      var match = lines[i].match(itemRe);
      if (match) {
        pages.push({
          title: match[1].trim(),
          url: match[2].trim(),
          summary: (match[3] || "").trim(),
        });
      }
    }
    return pages;
  }

  function readSections(win) {
    var doc = win && win.document;
    if (!doc || typeof doc.querySelector !== "function") return [];
    var container = doc.querySelector('article, main, [role="main"]') || doc.body;
    if (!container || typeof container.querySelectorAll !== "function") return [];
    var headings = container.querySelectorAll("h1, h2, h3, h4");
    var baseHref = win && win.location ? win.location.href.split("#")[0] : "";
    var out = [];
    for (var i = 0; i < headings.length; i++) {
      var el = headings[i];
      var clone = el.cloneNode(true);
      var anchors = clone.querySelectorAll("a.headerlink");
      for (var j = 0; j < anchors.length; j++) {
        anchors[j].remove();
      }
      var text = (clone.textContent || "").replace(/\s+/g, " ").trim();
      var section = el.closest ? el.closest("section[id]") : null;
      var id = el.id || (section && section.id) || "";
      if (text) {
        out.push({
          level: Number(el.tagName.slice(1)),
          id: id,
          text: text,
          href: id && baseHref ? baseHref + "#" + id : baseHref,
        });
      }
    }
    return out;
  }

  function createTools(win) {
    var fetchImpl = win && typeof win.fetch === "function" ? win.fetch.bind(win) : null;
    var cachedPages = null;

    async function loadPages() {
      if (cachedPages !== null) return cachedPages;
      if (!fetchImpl) return [];
      var overview = readOverview(win);
      try {
        var resp = await fetchImpl(overview.llmsTxtUrl, {
          headers: { Accept: "text/markdown, text/plain;q=0.9, */*;q=0.1" },
        });
        if (!resp.ok) return [];
        cachedPages = parseLlmsPages(await resp.text());
        return cachedPages;
      } catch (_err) {
        return [];
      }
    }

    return [
      {
        name: "get_documentation_overview",
        description:
          "Return project metadata, canonical URL, repository, citation metadata, and machine-readable discovery endpoints for this documentation site.",
        inputSchema: {
          type: "object",
          properties: {},
          additionalProperties: false,
        },
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          openWorldHint: false,
        },
        async execute() {
          return readOverview(win);
        },
      },
      {
        name: "list_documentation_pages",
        description:
          "List or search pages indexed in this documentation site's llms.txt by keyword.",
        inputSchema: {
          type: "object",
          properties: {
            query: {
              type: "string",
              description: "Optional keyword filter across page titles, URLs, and summaries.",
            },
            limit: {
              type: "integer",
              minimum: 1,
              maximum: 50,
              description: "Maximum number of pages to return (default 20).",
            },
          },
          additionalProperties: false,
        },
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          openWorldHint: false,
        },
        async execute(args) {
          var opts = args && typeof args === "object" ? args : {};
          var q = String(opts.query || "").trim().toLowerCase();
          var limit = Math.min(50, Math.max(1, Number(opts.limit) || 20));
          var all = await loadPages();
          var terms = q ? q.split(/\s+/).filter(Boolean) : [];
          var matched = terms.length
            ? all.filter(function (page) {
                var hay = (page.title + " " + page.url + " " + page.summary).toLowerCase();
                return terms.every(function (t) {
                  return hay.indexOf(t) !== -1;
                });
              })
            : all;
          return {
            query: q,
            total: matched.length,
            pages: matched.slice(0, limit),
          };
        },
      },
      {
        name: "get_current_page_sections",
        description:
          "Return the heading outline (levels 1 to 4 with anchor URLs) of the currently open documentation page.",
        inputSchema: {
          type: "object",
          properties: {},
          additionalProperties: false,
        },
        annotations: {
          readOnlyHint: true,
          idempotentHint: true,
          openWorldHint: false,
        },
        async execute() {
          var overview = readOverview(win);
          return {
            title: overview.title,
            canonicalUrl: overview.canonicalUrl,
            sections: readSections(win),
          };
        },
      },
    ];
  }

  function register(win) {
    var host = detectHost(win);
    if (!host) return null;
    var controller = typeof AbortController === "function" ? new AbortController() : null;
    var tools = createTools(win);
    var cleanups = [];

    for (var i = 0; i < tools.length; i++) {
      var tool = tools[i];
      try {
        var handle = controller
          ? host.registerTool(tool, { signal: controller.signal })
          : host.registerTool(tool);
        if (handle && typeof handle.unregister === "function") {
          cleanups.push((function (h) { return function () { h.unregister(); }; })(handle));
        } else if (typeof handle === "function") {
          cleanups.push(handle);
        } else if (typeof host.unregisterTool === "function") {
          cleanups.push((function (name) { return function () { host.unregisterTool(name); }; })(tool.name));
        }
      } catch (_err) {
        // Never disrupt documentation rendering if a host rejects registration.
      }
    }

    var cleanup = function () {
      if (controller) controller.abort();
      while (cleanups.length) {
        var fn = cleanups.shift();
        try {
          fn();
        } catch (_err) {
          // Ignore teardown errors.
        }
      }
    };

    if (win && typeof win.addEventListener === "function") {
      win.addEventListener("pagehide", cleanup, { once: true });
    }
    return cleanup;
  }

  if (typeof globalThis !== "undefined") {
    globalThis.meerkatWebMcp = {
      detectHost: detectHost,
      createTools: createTools,
      parseLlmsPages: parseLlmsPages,
      register: register,
    };
  }

  if (typeof window !== "undefined") {
    register(window);
  }
})();
