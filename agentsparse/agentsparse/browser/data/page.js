// asp doc: one view at a time, chosen by the URL hash; without script every view shows and
// every diagram is drawn fitted to the column. With script, diagrams pan and zoom.
(function () {
  var root = document.documentElement;
  root.classList.remove("nojs");
  try {
    var saved = localStorage.getItem("asp-doc-theme");
    if (saved) root.setAttribute("data-theme", saved);
  } catch (e) { /* storage may be unavailable on file:// */ }

  function views() { return document.querySelectorAll(".view"); }
  function show(hash) {
    var id = decodeURIComponent((hash || "").replace(/^#/, ""));
    var args = null;
    if (id.indexOf("/") > 0) { args = id.split("/"); id = args.shift(); }
    var target = id ? document.getElementById(id) : null;
    var view = target ? (target.classList.contains("view") ? target : target.closest(".view")) : null;
    if (!view) view = document.getElementById(TOUR ? "tour" : "overview");
    if (TOUR && view.id !== "tour") TOUR.leave();
    document.querySelectorAll(".wv.docked").forEach(function (o) {
      if (o.closest(".view") !== view) {
        o.classList.remove("docked");
        var db = o.querySelector('[data-w="dock"]'); if (db) db.setAttribute("aria-pressed", "false");
      }
    });
    document.body.classList.toggle("wv-docked", !!document.querySelector(".wv.docked"));
    views().forEach(function (v) { v.classList.toggle("active", v === view); });
    document.querySelectorAll(".side a[data-view]").forEach(function (a) {
      a.classList.toggle("here", a.getAttribute("data-view") === view.id);
    });
    if (view.id !== "tour") {
      document.querySelectorAll(".side a[data-step].here").forEach(function (a) { a.classList.remove("here"); });
    }
    document.querySelectorAll(".flash").forEach(function (e) { e.classList.remove("flash"); });
    view.querySelectorAll(".figure").forEach(fitFigure);
    if (target && target !== view) {
      target.classList.add("flash");
      if (target.closest("details")) target.closest("details").open = true;
      target.scrollIntoView({ block: "center" });
    } else {
      window.scrollTo(0, 0);
    }
    var title = view.getAttribute("data-title");
    if (title) document.title = title;
    document.body.classList.toggle("on-tour", view.id === "tour");
    var side = document.getElementById("side"), nb = document.getElementById("nav-btn");
    if (side && side.classList.contains("open")) { side.classList.remove("open"); if (nb) nb.setAttribute("aria-expanded", "false"); }
    if (TOUR) {
      if (view.id === "tour") TOUR.show(args ? args[0] : null);
      else TOUR.backPill(view);
    }
    if (args && target && /^wave-/.test(id)) {
      var wv = view.querySelector(".wv");
      if (wv && wv._viewer) wv._viewer.fromHash(args);
    }
    if (target && /^ops-/.test(id) && target._logic) {
      if (args) target._logic.fromHash(args); else target._logic.tab("ops");
    }
  }

  // A view the tour borrowed stays its module's: lookups in a module section also search
  // the element the tour moved out of it.
  var TOUR = null;
  function borrowedFrom(sec) { return TOUR && TOUR.home === sec && TOUR.el ? TOUR.el : null; }
  function qa(sec, sel) {
    var out = Array.prototype.slice.call(sec.querySelectorAll(sel)), b = borrowedFrom(sec);
    if (b) out = out.concat(b.matches(sel) ? [b] : [], Array.prototype.slice.call(b.querySelectorAll(sel)));
    return out;
  }
  function q1(sec, sel) { return qa(sec, sel)[0] || null; }

  // ── pan and zoom: the SVG viewBox is the camera ──────────────────────────────────────
  function box(svg) {
    var v = svg.getAttribute("viewBox").split(/\s+/).map(Number);
    return { x: v[0], y: v[1], w: v[2], h: v[3] };
  }
  function setBox(fig, b) {
    var svg = fig._svg, o = fig._full;
    var minW = o.w / 25;
    if (b.w > o.w * 1.02) { b = { x: o.x, y: o.y, w: o.w, h: o.h }; }
    if (b.w < minW) { var k = minW / b.w; b.x -= (b.w * k - b.w) / 2; b.y -= (b.h * k - b.h) / 2; b.w *= k; b.h *= k; }
    b.x = Math.max(o.x - b.w * 0.25, Math.min(b.x, o.x + o.w - b.w * 0.75));
    b.y = Math.max(o.y - b.h * 0.25, Math.min(b.y, o.y + o.h - b.h * 0.75));
    svg.setAttribute("viewBox", [b.x, b.y, b.w, b.h].map(function (n) { return n.toFixed(1); }).join(" "));
    fig._scroll.classList.toggle("zoomed", b.w < o.w * 0.98);
  }
  function fitFigure(fig) {
    if (!fig._svg) return;
    var o = fig._full, cw = fig._scroll.clientWidth || 600;
    if ((fig._svg.classList.contains("logic") || fig._svg.classList.contains("heat")) && cw / o.w < 0.45 && window.innerWidth < 700) {
      // a wide schematic on a phone: open it at a readable scale at its left edge (inputs);
      // drag pans, "fit" in the toolbar still shows all of it
      var sc = 0.62, hh = Math.round(Math.min(window.innerHeight * 0.62, o.h * sc + 12));
      fig._scroll.style.height = hh + "px";
      setBox(fig, { x: o.x, y: o.y + Math.max(0, (o.h - hh / sc) / 2), w: cw / sc, h: hh / sc });
      return;
    }
    var h = Math.min(Math.max(cw * o.h / o.w, 220), window.innerHeight * 0.75, o.h * 1.0 + 20);
    fig._scroll.style.height = Math.round(Math.max(h, Math.min(220, o.h))) + "px";
    setBox(fig, { x: o.x, y: o.y, w: o.w, h: o.h });
  }
  function fitAll(fig) {
    var o = fig._full, cw = fig._scroll.clientWidth || 600;
    fig._scroll.style.height = Math.round(Math.max(Math.min(cw * o.h / o.w, window.innerHeight * 0.75), 160)) + "px";
    setBox(fig, { x: o.x, y: o.y, w: o.w, h: o.h });
  }
  function toUser(fig, cx, cy) {
    var pt = fig._svg.createSVGPoint(); pt.x = cx; pt.y = cy;
    return pt.matrixTransform(fig._svg.getScreenCTM().inverse());
  }
  function zoomAt(fig, factor, cx, cy) {
    var b = box(fig._svg), p = toUser(fig, cx, cy);
    setBox(fig, { x: p.x - (p.x - b.x) / factor, y: p.y - (p.y - b.y) / factor,
                  w: b.w / factor, h: b.h / factor });
  }
  function oneToOne(fig) {
    var s = fig._scroll, o = fig._full;
    var cw = s.clientWidth, ch = s.clientHeight;
    var w = Math.max(cw, 1), h = Math.max(ch, 1);
    setBox(fig, { x: o.x, y: o.y + Math.max(0, (o.h - h) / 2), w: w, h: h });
  }
  function initFigure(fig) {
    var scroll = fig.querySelector(".scroll"), svg = scroll && scroll.querySelector("svg");
    if (!svg || !svg.getAttribute("viewBox")) return;
    fig._svg = svg; fig._scroll = scroll; fig._full = box(svg);
    scroll.classList.add("pz");
    var pointers = {}, last = null, moved = 0, pinch = null;
    scroll.addEventListener("wheel", function (ev) {
      if (!(ev.ctrlKey || ev.metaKey)) return; // plain wheel scrolls the page
      ev.preventDefault();
      zoomAt(fig, Math.exp(-ev.deltaY * 0.0025), ev.clientX, ev.clientY);
    }, { passive: false });
    scroll.addEventListener("pointerdown", function (ev) {
      pointers[ev.pointerId] = { x: ev.clientX, y: ev.clientY };
      var ids = Object.keys(pointers);
      if (ids.length === 2) {
        var a = pointers[ids[0]], b = pointers[ids[1]];
        pinch = { d: Math.hypot(a.x - b.x, a.y - b.y) };
      } else { last = { x: ev.clientX, y: ev.clientY }; moved = 0; }
    });
    scroll.addEventListener("pointermove", function (ev) {
      if (!pointers[ev.pointerId]) return;
      pointers[ev.pointerId] = { x: ev.clientX, y: ev.clientY };
      var ids = Object.keys(pointers);
      if (ids.length === 2 && pinch) {
        var a = pointers[ids[0]], b = pointers[ids[1]];
        var d = Math.hypot(a.x - b.x, a.y - b.y);
        if (pinch.d > 0) zoomAt(fig, d / pinch.d, (a.x + b.x) / 2, (a.y + b.y) / 2);
        pinch.d = d; moved = 99; ev.preventDefault(); return;
      }
      if (!last || !scroll.classList.contains("zoomed")) return;
      var dx = ev.clientX - last.x, dy = ev.clientY - last.y;
      moved += Math.abs(dx) + Math.abs(dy);
      if (moved > 4) {
        scroll.classList.add("dragging");
        var m = svg.getScreenCTM(), bx = box(svg);
        setBox(fig, { x: bx.x - dx / m.a, y: bx.y - dy / m.d, w: bx.w, h: bx.h });
        ev.preventDefault();
      }
      last = { x: ev.clientX, y: ev.clientY };
    });
    function up(ev) {
      delete pointers[ev.pointerId];
      if (Object.keys(pointers).length < 2) pinch = null;
      if (!Object.keys(pointers).length) { last = null; scroll.classList.remove("dragging"); }
    }
    scroll.addEventListener("pointerup", up);
    scroll.addEventListener("pointercancel", up);
    scroll.addEventListener("click", function (ev) {
      if (moved > 4) { ev.preventDefault(); ev.stopPropagation(); moved = 0; }
    }, true);
    fig.querySelectorAll("[data-act]").forEach(function (btn) {
      var count = (/ \(\d+\/\d+\)$/.exec(btn.textContent) || [""])[0]; // the control button's (n/total)
      btn.addEventListener("click", function () {
        var act = btn.getAttribute("data-act"), r = scroll.getBoundingClientRect();
        if (act === "in") zoomAt(fig, 1.5, r.left + r.width / 2, r.top + r.height / 2);
        else if (act === "out") zoomAt(fig, 1 / 1.5, r.left + r.width / 2, r.top + r.height / 2);
        else if (act === "fit") { fitAll(fig); }
        else if (act === "one") oneToOne(fig);
        else if (act === "ctl") {
          var modes = ["ctl-dim", "", "ctl-hide"], names = ["dimmed", "shown", "hidden"];
          var k = (Number(fig.getAttribute("data-ctl") || 0) + 1) % 3;
          fig.classList.remove("ctl-dim", "ctl-hide");
          if (modes[k]) fig.classList.add(modes[k]);
          fig.setAttribute("data-ctl", k);
          btn.textContent = "control: " + names[k] + count;
        }
      });
    });
    // focus: a box and its connections, the rest dimmed
    svg.querySelectorAll(".node[data-node]").forEach(function (node) {
      var id = node.getAttribute("data-node");
      function on() {
        svg.classList.add("focus");
        node.classList.add("hl");
        svg.querySelectorAll(".edge[data-ends]").forEach(function (e) {
          var ends = e.getAttribute("data-ends").split(" ");
          if (ends.indexOf(id) >= 0) {
            e.classList.add("hl");
            ends.forEach(function (o) {
              var n = svg.querySelector('.node[data-node="' + o.replace(/"/g, '\\"') + '"]');
              if (n) n.classList.add("hl");
            });
          }
        });
      }
      function off() {
        svg.classList.remove("focus");
        svg.querySelectorAll(".hl").forEach(function (e) { e.classList.remove("hl"); });
      }
      node.addEventListener("mouseenter", on);
      node.addEventListener("mouseleave", off);
      node.addEventListener("focusin", on);
      node.addEventListener("focusout", off);
    });
    // a bundle expands in place
    svg.querySelectorAll(".edge[data-bundle]").forEach(function (e) {
      function toggle() {
        var m = svg.querySelector('.members[data-of="' + e.getAttribute("data-bundle") + '"]');
        if (!m) return;
        m.classList.toggle("open");
        e.classList.toggle("open", m.classList.contains("open"));
      }
      e.addEventListener("click", function (ev) { if (moved <= 4) toggle(); ev.stopPropagation(); });
      e.addEventListener("keydown", function (ev) { if (ev.key === "Enter") toggle(); });
    });
  }

  window.addEventListener("hashchange", function () { show(location.hash); });
  // ── waveform viewer: one per module, all tests of its testbench ─────────────────────
  // The data (wave.py) holds, per test, kept windows ("segs") of value changes and, for
  // the gaps between them, how often each signal changed. The x axis runs over kept
  // cycles; a gap is a narrow hatched column.
  var RH = 20, AXIS = 24, GAPU = 3;
  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
  }
  function bsearch(ks, k) { // index of the last entry <= k
    var lo = 0, hi = ks.length - 1, ans = -1;
    while (lo <= hi) { var m = (lo + hi) >> 1; if (ks[m] <= k) { ans = m; lo = m + 1; } else hi = m - 1; }
    return ans;
  }
  function big(v) { return typeof v === "string" && v.slice(0, 2) === "0x" ? BigInt(v) : null; }
  function fmtVal(v, s, radix) {
    if (v === undefined || v === null) return "";
    if (v === "x") return "x";
    if (s.st) {
      var n = typeof v === "number" ? v : Number(big(v));
      var code = n.toString(2); while (code.length < s.w) code = "0" + code;
      return s.st[code] || String(n);
    }
    if (s.w === 1) return String(v);
    var b = typeof v === "number" ? BigInt(v) : big(v);
    if (b === null) return "x";
    if (radix === "bin") {
      var bs = b.toString(2);
      while (bs.length < s.w) bs = "0" + bs;
      return "0b" + bs;
    }
    if (radix === "sdec") {
      var half = 1n << BigInt(s.w - 1);
      return String(b >= half ? b - (1n << BigInt(s.w)) : b);
    }
    if (radix === "dec") return String(b);
    return b.toString(16);
  }
  var RADIX_TAG = { hex: "hex", dec: "dec", sdec: "sgn", bin: "bin" };
  function fmtPlotVal(v, s, radix, isOverride) {
    var txt = fmtVal(v, s, radix);
    if (!isOverride || v === "x" || v === undefined || v === null || s.st || s.w <= 1) return txt;
    if (radix === "hex") return "0x" + txt;
    if (radix === "dec") return "d:" + txt;
    if (radix === "sdec") return "s:" + txt;
    return txt; // bin already carries 0b
  }

  function Viewer(el) {
    var self = this;
    this.el = el;
    this.data = JSON.parse(el.querySelector("script.wv-data").textContent);
    this.mod = this.data.module;
    this.section = el.closest(".view");
    this.canvas = el.querySelector("canvas");
    this.names = el.querySelector(".wv-names");
    this.plot = el.querySelector(".wv-plot");
    this.read = el.querySelector(".wv-read");
    this.at = el.querySelector(".wv-at");
    this.radix = "hex";
    this.sigRadix = {};
    this.pinned = {};
    this.filter = "";
    this.selectedSig = null;
    this.open = this.data.groups.map(function (g) { return !!g.o; });
    this.cursor = null;
    this.refCursor = null;
    this.linked = false;
    this.unit = this.data.unit;
    this.hs = this.handshakes();
    el.classList.add("live");
    el.querySelectorAll(".wv-tests [data-t]").forEach(function (b) {
      b.addEventListener("click", function () { self.setTest(Number(b.getAttribute("data-t"))); });
      b.addEventListener("keydown", function (ev) {
        var tabs = el.querySelectorAll(".wv-tests [data-t]"), i = Number(b.getAttribute("data-t"));
        if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          var j = (i + (ev.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
          tabs[j].focus(); self.setTest(j); ev.preventDefault();
        }
      });
    });
    el.querySelectorAll("[data-w]").forEach(function (b) {
      b.addEventListener("click", function () { self.act(b.getAttribute("data-w"), b); });
    });
    var flt = el.querySelector(".wv-filter");
    if (flt) flt.addEventListener("input", function () {
      self.filter = flt.value.trim().toLowerCase();
      self.buildNames(); self.update();
    });
    var gt = el.querySelector(".wv-goto");
    if (gt) gt.addEventListener("keydown", function (ev) {
      if (ev.key !== "Enter") return;
      var raw = gt.value.trim();
      if (!/^\d+$/.test(raw)) { gt.classList.add("bad"); ev.preventDefault(); return; }
      gt.classList.remove("bad");
      var req = Number(raw), k = req, snapped = false;
      if (!self.kept(k)) {
        var best = null, bd = Infinity;
        self.test.segs.forEach(function (s) {
          var c = k < s[0] ? s[0] : k >= s[1] ? s[1] - 1 : k;
          var d = Math.abs(c - k);
          if (d < bd) { bd = d; best = c; }
        });
        if (best !== null) { k = best; snapped = true; }
      }
      self.setCursor(k);
      if (snapped && self.read) {
        var snap = document.createElement("span");
        snap.className = "wv-snap"; snap.textContent = "(snapped from " + req.toLocaleString() + ")";
        self.read.appendChild(document.createTextNode(" · ")); self.read.appendChild(snap);
      }
      gt.value = "";
      self.canvas.focus({ preventScroll: true });
      ev.preventDefault();
    });
    this.bindPointer();
    this.el.addEventListener("keydown", function (ev) {
      if (/input|textarea|select/i.test((ev.target || {}).tagName || "")) return;
      if (ev.target && ev.target.closest && ev.target.closest(".wv-tests")) return; // the tabs' own keys
      self.key(ev);
    });
    window.addEventListener("resize", function () { if (self.visible()) self.draw(); });
    this.setTest(0);
  }
  Viewer.prototype.visible = function () { return this.section.classList.contains("active") || document.documentElement.classList.contains("nojs"); };
  Viewer.prototype.handshakes = function () { // [valid index, ready index, group] pairs of the module
    var sigs = this.data.sigs, out = [], idx = {};
    sigs.forEach(function (s, i) { idx[s.p] = i; });
    sigs.forEach(function (s, i) {
      if (s.w === 1 && /valid$/.test(s.p)) {
        var r = idx[s.p.slice(0, -5) + "ready"];
        if (r !== undefined) out.push([i, r, s.g]);
      }
    });
    return out;
  };
  Viewer.prototype.setTest = function (t) {
    var d = this.data, test = d.tests[t];
    if (!test) return;
    this.t = t; this.test = test;
    this.el.querySelectorAll(".wv-tests [data-t]").forEach(function (b) {
      b.setAttribute("aria-selected", Number(b.getAttribute("data-t")) === t ? "true" : "false");
      b.tabIndex = Number(b.getAttribute("data-t")) === t ? 0 : -1;
    });
    // decode value changes
    this.ks = []; this.vs = [];
    for (var i = 0; i < test.vals.length; i++) {
      var flat = test.vals[i], ks = [], vs = [], k = 0;
      for (var j = 0; j < flat.length; j += 2) { k += flat[j]; ks.push(k); vs.push(flat[j + 1]); }
      this.ks.push(ks); this.vs.push(vs);
    }
    // columns: kept segments, a narrow column per gap
    var x = 0, segs = [], gaps = {};
    test.gaps.forEach(function (g) { gaps[g[0]] = g; });
    if (gaps[0] && test.segs.length && test.segs[0][0] > 0) { segs.push({ gap: gaps[0], x0: x }); x += GAPU; }
    test.segs.forEach(function (s) {
      segs.push({ a: s[0], b: s[1], x0: x }); x += s[1] - s[0];
      var g = gaps[s[1]];
      if (g) { segs.push({ gap: g, x0: x }); x += GAPU; }
    });
    this.cols = segs; this.units = x;
    this.evs = (test.events || []).concat((test.marks || []).map(function (m) { return [m[0], m[1], "mark"]; }));
    this.evs.sort(function (a, b) { return a[0] - b[0]; });
    var doc = this.el.querySelector(".wv-doc");
    doc.textContent = test.doc ? test.doc.split(/\n\s*\n/)[0].replace(/\s+/g, " ") : "";
    doc.hidden = !test.doc;
    this.cursor = null;
    this.refCursor = null;
    var mb = this.el.querySelector('[data-w="mark"]'); if (mb) mb.setAttribute("aria-pressed", "false");
    this.fitTo(0, Math.min(this.units, this.defaultSpan()));
    this.latency();
    this.buildNames();
    this.update();
  };
  Viewer.prototype.defaultSpan = function () {
    var w = this.plot.clientWidth || 600;
    return Math.max(12, Math.floor(w / 30));
  };
  Viewer.prototype.maxOff = function () {
    var W = this.plot.clientWidth || 600;
    return Math.max(0, this.units - W / this.scale);
  };
  Viewer.prototype.fitTo = function (u0, u1) {
    var w = this.plot.clientWidth || 600;
    this.scale = Math.max(0.2, Math.min(80, w / Math.max(1, u1 - u0)));
    this.off = Math.min(this.maxOff(), Math.max(0, u0));
  };
  Viewer.prototype.xOf = function (k) { // unit x of cycle k (null in a gap)
    for (var i = 0; i < this.cols.length; i++) {
      var c = this.cols[i];
      if (!c.gap && k >= c.a && k < c.b) return c.x0 + k - c.a;
      if (!c.gap && k === c.b) return c.x0 + k - c.a;
    }
    return null;
  };
  Viewer.prototype.kOf = function (u) { // cycle at unit x (snapped out of gaps)
    var best = null, bd = Infinity;
    for (var i = 0; i < this.cols.length; i++) {
      var c = this.cols[i];
      if (c.gap) continue;
      if (u >= c.x0 && u < c.x0 + (c.b - c.a)) return c.a + Math.floor(u - c.x0);
      var d = u < c.x0 ? c.x0 - u : u - (c.x0 + c.b - c.a - 1);
      if (d < bd) { bd = d; best = u < c.x0 ? c.a : c.b - 1; }
    }
    return best;
  };
  Viewer.prototype.kept = function (k) {
    return this.cols.some(function (c) { return !c.gap && k >= c.a && k < c.b; });
  };
  Viewer.prototype.val = function (i, k) {
    var j = bsearch(this.ks[i], k);
    return j < 0 ? "x" : this.vs[i][j];
  };
  Viewer.prototype.radixOf = function (i) {
    return this.sigRadix[i] || this.radix;
  };
  Viewer.prototype.matchFilter = function (s) {
    if (!this.filter) return true;
    var name = s.p.toLowerCase();
    var terms = this.filter.split("|").map(function (t) { return t.trim(); }).filter(Boolean);
    return !terms.length || terms.some(function (t) { return name.indexOf(t) >= 0; });
  };
  Viewer.prototype.rows = function () {
    var out = [], self = this, d = this.data;
    var pins = [];
    d.sigs.forEach(function (s, i) { if (self.pinned[i] && self.matchFilter(s)) pins.push(i); });
    if (pins.length) {
      out.push({ pinned: true, n: pins.length });
      pins.forEach(function (i) { out.push({ i: i, pinRow: true }); });
    }
    var matchedTotal = 0;
    d.groups.forEach(function (g, gi) {
      var matching = [], total = 0;
      d.sigs.forEach(function (s, i) { if (s.g === gi) { total++; if (self.matchFilter(s)) matching.push(i); } });
      matchedTotal += matching.length;
      if (self.filter && !matching.length) return;
      out.push({ g: gi, n: matching.length, total: total });
      if (!self.open[gi] && !self.filter) return;
      matching.forEach(function (i) { out.push({ i: i }); });
    });
    if (self.filter && !matchedTotal) out.push({ empty: true });
    return out;
  };
  Viewer.prototype.buildNames = function () {
    var self = this, d = this.data;
    var hasCol = !!this.el.querySelector(".wv-names-col");
    var html = hasCol ? [] : ['<div class="wv-axis-name">' + (this.unit === "step" ? "step" : "cycle") + "</div>"];
    this.rowList = this.rows();
    this.rowList.forEach(function (r) {
      if (r.empty) {
        html.push('<div class="wv-empty">no signals match filter</div>');
      } else if (r.pinned) {
        html.push('<div class="wv-g wv-pin-hdr"><span class="tw">★</span>Pinned <span class="gn">' + r.n + "</span></div>");
      } else if (r.i === undefined) {
        var g = d.groups[r.g], n = self.filter ? r.n + "/" + r.total : r.n, isOpen = self.open[r.g] || !!self.filter;
        html.push('<button type="button" class="wv-g" data-g="' + r.g + '" aria-expanded="' + isOpen + '">' +
          '<span class="tw">' + (isOpen ? "▾" : "▸") + "</span>" + esc(g.l) +
          (g.k && ["reset", "state", "reg", "child", "net", "param"].indexOf(g.k) < 0 ? ' <span class="gk">' + esc(g.k) + "</span>" : "") +
          ' <span class="gn">' + n + "</span></button>");
      } else {
        var s = d.sigs[r.i], isPin = !!self.pinned[r.i], isSel = self.selectedSig === r.i;
        var ovr = self.sigRadix[r.i];
        var tag = ovr ? '<span class="rtag" title="radix override: ' + esc(ovr) + '">' + esc(RADIX_TAG[ovr] || ovr) + "</span>" : "";
        html.push('<div class="wv-s' + (isSel ? " sel" : "") + (self.spot ? (self.spot[r.i] ? " tour-spot" : " tour-dim") : "") + '" data-i="' + r.i + '">' +
          '<button type="button" class="pin' + (isPin ? " on" : "") + '" data-pin="' + r.i + '" title="' + (isPin ? "unpin signal" : "pin signal to top") + '">' + (isPin ? "★" : "☆") + "</button>" +
          '<button type="button" class="sig" title="' + esc(s.p) + (s.w > 1 ? " [" + (s.w - 1) + ":0]" : "") + ' (click to select for n/p change jump)">' + esc(s.p) + "</button>" +
          '<button type="button" class="sig-i" data-sig="' + esc(s.p) + '" title="signal details for ' + esc(s.p) + '" aria-label="details for ' + esc(s.p) + '">i</button>' +
          tag +
          '<button type="button" class="v' + (ovr ? " ovr" : "") + '" data-rv="' + r.i + '" title="click to cycle radix for ' + esc(s.p) + '"></button></div>');
      }
    });
    this.names.innerHTML = html.join("");
    this.names.querySelectorAll("button.wv-g").forEach(function (b) {
      b.addEventListener("click", function () {
        var g = Number(b.getAttribute("data-g"));
        self.open[g] = !self.open[g];
        self.buildNames(); self.update();
      });
    });
    this.names.querySelectorAll(".wv-s .pin").forEach(function (b) {
      b.addEventListener("click", function (ev) {
        ev.stopPropagation();
        var i = Number(b.getAttribute("data-pin"));
        if (self.pinned[i]) delete self.pinned[i]; else self.pinned[i] = true;
        self.buildNames(); self.update();
      });
    });
    this.names.querySelectorAll(".wv-s .v").forEach(function (b) {
      b.addEventListener("click", function (ev) {
        ev.stopPropagation();
        var i = Number(b.getAttribute("data-rv")), s = d.sigs[i];
        if (s.w <= 1 || s.st) return;
        var order = [null, "hex", "dec", "sdec", "bin"];
        var cur = self.sigRadix[i] || null;
        var nxt = order[(order.indexOf(cur) + 1) % order.length];
        if (nxt) self.sigRadix[i] = nxt; else delete self.sigRadix[i];
        self.buildNames(); self.update();
      });
    });
    this.names.querySelectorAll(".wv-s").forEach(function (row) {
      row.addEventListener("click", function (ev) {
        if (ev.target.closest(".sig-i")) return;
        var i = Number(row.getAttribute("data-i"));
        self.selectedSig = i;
        self.names.querySelectorAll(".wv-s").forEach(function (r2) {
          r2.classList.toggle("sel", Number(r2.getAttribute("data-i")) === i);
        });
        self.syncButtons();
        self.canvas.focus({ preventScroll: true });
      });
    });
    this.syncButtons();
  };
  Viewer.prototype.syncButtons = function () {
    var hasSel = this.selectedSig !== null && this.selectedSig !== undefined;
    var hasCur = this.cursor !== null;
    this.el.querySelectorAll('[data-w="prev-chg"],[data-w="next-chg"]').forEach(function (b) { b.disabled = !hasSel; });
    var mb = this.el.querySelector('[data-w="mark"]'); if (mb) mb.disabled = !hasCur && this.refCursor === null;
    var cb = this.el.querySelector('[data-w="clear"]'); if (cb) cb.hidden = !hasCur;
  };
  function esc(t) { return String(t).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  Viewer.prototype.draw = function () {
    var cv = this.canvas, dpr = window.devicePixelRatio || 1;
    var W = this.plot.clientWidth || 600, H = AXIS + this.rowList.length * RH + 4;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      cv.style.width = W + "px"; cv.style.height = H + "px";
    }
    var g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    var col = { fg: css("--fg"), muted: css("--muted"), faint: css("--faint"), line: css("--line"),
      acc: css("--accent"), accSoft: css("--accent-soft"), warn: css("--warn"), warnSoft: css("--warn-soft"),
      ok: css("--ok"), okSoft: css("--ok-soft"), panel2: css("--panel-2"), reg: css("--reg-stroke") };
    var self = this, sc = this.scale, off = this.off;
    function X(u) { return (u - off) * sc; }
    var u0 = off, u1 = off + W / sc;
    var mono = getComputedStyle(document.body).getPropertyValue("--mono") || "monospace";
    g.font = "10.5px " + mono;
    g.textBaseline = "middle";
    // gaps, axis
    var step = sc >= 40 ? 1 : sc >= 18 ? 2 : sc >= 8 ? 5 : sc >= 3 ? 10 : sc >= 1.2 ? 50 : 100;
    this.cols.forEach(function (c) {
      var len = c.gap ? GAPU : c.b - c.a;
      if (c.x0 + len < u0 || c.x0 > u1) return;
      if (c.gap) {
        var xa = X(c.x0), xb = X(c.x0 + GAPU);
        g.save(); g.beginPath(); g.rect(xa, 0, xb - xa, H); g.clip();
        g.strokeStyle = col.line; g.lineWidth = 1;
        for (var hx = xa - H; hx < xb; hx += 6) { g.beginPath(); g.moveTo(hx, H); g.lineTo(hx + H, 0); g.stroke(); }
        g.restore();
        g.fillStyle = col.muted; g.textAlign = "center";
        var n = c.gap[1] - c.gap[0];
        if (xb - xa > 26) g.fillText("⋯" + (n >= 1000 ? Math.round(n / 1000) + "k" : n), (xa + xb) / 2, 11);
        else g.fillText("⋯", (xa + xb) / 2, 11);
        var counts = {};
        for (var q = 0; q < c.gap[2].length; q += 2) counts[c.gap[2][q]] = c.gap[2][q + 1];
        self.rowList.forEach(function (r, ri) {
          if (r.i === undefined || !counts[r.i]) return;
          var y = AXIS + ri * RH + RH / 2;
          g.fillStyle = col.faint; g.fillText(xb - xa > 26 ? "~" + counts[r.i] : "~", (xa + xb) / 2, y);
        });
        return;
      }
      g.strokeStyle = col.line; g.lineWidth = 1;
      var ka = Math.max(c.a, Math.floor(u0 - c.x0 + c.a)), kb = Math.min(c.b, Math.ceil(u1 - c.x0 + c.a) + 1);
      for (var k = ka; k <= kb; k++) {
        var x = X(c.x0 + k - c.a);
        if (sc >= 6 || k % step === 0) { g.globalAlpha = k % step === 0 ? 0.9 : 0.35; g.beginPath(); g.moveTo(x + 0.5, AXIS - 4); g.lineTo(x + 0.5, H); g.stroke(); }
        if (k % step === 0 && k < c.b) { g.globalAlpha = 1; g.fillStyle = col.muted; g.textAlign = "left"; g.fillText(String(k), x + 2, 10); }
      }
      g.globalAlpha = 1;
    });
    // events on the axis
    this.evs.forEach(function (e) {
      var u = self.xOf(e[0]); if (u === null || u < u0 - 1 || u > u1) return;
      var x = X(u + 0.5);
      g.fillStyle = e[2] === "mark" ? col.warn : e[2] === "state" ? col.reg : e[2] === "in" ? col.ok : col.acc;
      g.beginPath(); g.moveTo(x - 3.5, AXIS - 7); g.lineTo(x + 3.5, AXIS - 7); g.lineTo(x, AXIS - 2); g.fill();
      if (e[2] === "mark" && sc > 4) { g.textAlign = "left"; g.fillText(e[1], x + 5, AXIS - 8); }
    });
    // reference cursor span & cursor
    if (this.refCursor !== null && this.cursor !== null) {
      var ru = this.xOf(this.refCursor), cu0 = this.xOf(this.cursor);
      if (ru !== null && cu0 !== null) {
        var xa0 = Math.min(X(ru), X(cu0)), xb0 = Math.max(X(ru + 1), X(cu0 + 1));
        g.fillStyle = col.warnSoft; g.globalAlpha = 0.35; g.fillRect(xa0, AXIS - 2, xb0 - xa0, H); g.globalAlpha = 1;
      }
    }
    if (this.cursor !== null) {
      var cu = this.xOf(this.cursor);
      if (cu !== null) { g.fillStyle = col.accSoft; g.fillRect(X(cu), AXIS - 2, Math.max(2, sc), H); }
    }
    // rows
    var spotActive = self.spot && !self.el.closest(".spot-off");
    this.rowList.forEach(function (r, ri) {
      var y = AXIS + ri * RH;
      if (r.empty) return;
      if (r.pinned) { g.fillStyle = col.panel2; g.globalAlpha = 0.7; g.fillRect(0, y + 1, W, RH - 2); g.globalAlpha = 1; return; }
      if (r.i === undefined) { self.drawGroup(g, r.g, y, col, X, u0, u1, W); return; }
      g.globalAlpha = spotActive && !self.spot[r.i] ? 0.32 : 1;
      self.drawSig(g, r.i, y, col, X, u0, u1);
      g.globalAlpha = 1;
    });
    if (this.refCursor !== null) {
      var rx = this.xOf(this.refCursor);
      if (rx !== null) {
        g.save(); g.strokeStyle = col.warn; g.lineWidth = 1.4; g.setLineDash([4, 3]);
        g.beginPath(); g.moveTo(X(rx) + 0.5, AXIS - 2); g.lineTo(X(rx) + 0.5, H); g.stroke();
        g.restore();
      }
    }
    if (this.cursor !== null) {
      var cx = this.xOf(this.cursor);
      if (cx !== null) {
        g.strokeStyle = col.acc; g.lineWidth = 1.2;
        g.beginPath(); g.moveTo(X(cx) + 0.5, AXIS - 2); g.lineTo(X(cx) + 0.5, H); g.moveTo(X(cx + 1) - 0.5, AXIS - 2); g.lineTo(X(cx + 1) - 0.5, H); g.stroke();
      }
    }
  };
  Viewer.prototype.drawGroup = function (g, gi, y, col, X, u0, u1, W) {
    g.fillStyle = col.panel2; g.globalAlpha = 0.7; g.fillRect(0, y + 1, W, RH - 2); g.globalAlpha = 1;
    var self = this;
    this.hs.forEach(function (h) { // transfers (green ticks) and stalls (amber) of this group's streams
      if (h[2] !== gi) return;
      self.runs(h[0], u0, u1, function (ka, kb, v) {
        if (v !== 1) return;
        for (var k = ka; k < kb; k++) {
          var u = self.xOf(k); if (u === null) continue;
          var rdy = self.val(h[1], k) === 1;
          g.fillStyle = rdy ? col.ok : col.warn;
          g.globalAlpha = rdy ? 0.85 : 0.45;
          g.fillRect(X(u) + 1, y + 4, Math.max(1.5, self.scale - 2), RH - 8);
        }
      });
      g.globalAlpha = 1;
    });
  };
  Viewer.prototype.runs = function (i, u0, u1, fn) { // value runs of signal i within kept columns in view
    var self = this;
    this.cols.forEach(function (c) {
      if (c.gap) return;
      var len = c.b - c.a;
      if (c.x0 + len < u0 || c.x0 > u1) return;
      var ka = Math.max(c.a, c.a + Math.floor(u0 - c.x0)), kb = Math.min(c.b, c.a + Math.ceil(u1 - c.x0) + 1);
      var ks = self.ks[i], vs = self.vs[i], j = bsearch(ks, ka), k = ka;
      while (k < kb) {
        var nxt = j + 1 < ks.length ? Math.min(ks[j + 1], kb) : kb;
        if (nxt <= k) { j++; continue; }
        fn(k, nxt, j < 0 ? "x" : vs[j], j);
        k = nxt; j++;
      }
    });
  };
  Viewer.prototype.drawSig = function (g, i, y, col, X, u0, u1) {
    var s = this.data.sigs[i], self = this, hi = y + 4, lo = y + RH - 4, mid = y + RH / 2;
    if (s.w === 1 && !s.st) {
      g.strokeStyle = s.k === "reset" ? col.muted : col.acc; g.lineWidth = 1.4;
      var last = null;
      this.runs(i, u0, u1, function (ka, kb, v) {
        var xa = X(self.xOf(ka)), xb = X(self.xOf(ka) + (kb - ka));
        if (v === "x") { g.fillStyle = col.warnSoft; g.fillRect(xa, hi, xb - xa, lo - hi); last = null; return; }
        var yy = v === 1 ? hi : lo;
        g.beginPath();
        if (last !== null && Math.abs(last.x - xa) < 0.5) g.moveTo(xa, last.y); else g.moveTo(xa, yy);
        g.lineTo(xa, yy); g.lineTo(xb, yy); g.stroke();
        if (v === 1) { g.fillStyle = col.accSoft; g.globalAlpha = 0.6; g.fillRect(xa, hi, xb - xa, lo - hi); g.globalAlpha = 1; }
        last = { x: xb, y: yy };
      });
      return;
    }
    g.lineWidth = 1;
    this.runs(i, u0, u1, function (ka, kb, v) {
      var xa = X(self.xOf(ka)) + 1, xb = X(self.xOf(ka) + (kb - ka)) - 1, e = Math.min(3, (xb - xa) / 2);
      var isx = v === "x";
      g.fillStyle = isx ? col.warnSoft : s.st ? col.panel2 : col.accSoft;
      g.strokeStyle = isx ? col.warn : s.st ? col.reg : col.acc;
      g.beginPath(); g.moveTo(xa, mid); g.lineTo(xa + e, hi); g.lineTo(xb - e, hi); g.lineTo(xb, mid); g.lineTo(xb - e, lo); g.lineTo(xa + e, lo); g.closePath();
      g.fill(); g.stroke();
      var text = fmtPlotVal(v, s, self.radixOf(i), !!self.sigRadix[i]);
      var tw = g.measureText(text).width;
      if (xb - xa > tw + 6) { g.fillStyle = col.fg; g.textAlign = "center"; g.fillText(text, (xa + xb) / 2, mid + 0.5); }
      else if (xb - xa > 14) { g.fillStyle = col.fg; g.textAlign = "center"; g.fillText("…", (xa + xb) / 2, mid); }
    });
  };

  Viewer.prototype.update = function () {
    this.draw();
    var d = this.data, self = this, k = this.cursor;
    this.names.querySelectorAll(".wv-s").forEach(function (row) {
      var i = Number(row.getAttribute("data-i")), vb = row.querySelector(".v");
      var r = self.radixOf(i);
      vb.textContent = k === null ? "" : fmtVal(self.val(i, k), d.sigs[i], r);
      vb.title = (self.sigRadix[i] ? "format: " + r + " (override) — " : "format: " + r + " — ") + "click to cycle radix";
    });
    var unit = this.unit;
    if (k === null) {
      this.at.textContent = this.test.n.toLocaleString() + " " + unit + "s";
      this.read.textContent = "No " + unit + " selected: click the waveform or press → to start at the first event.";
    } else {
      var t = this.test, ns = t.period ? " · " + Math.round(t.t0 + k * t.period).toLocaleString() + " ns" : "";
      this.at.textContent = unit + " " + k.toLocaleString() + " / " + t.n.toLocaleString();
      var here = this.evs.filter(function (e) { return e[0] === k; }).map(function (e) { return e[1]; });
      var st = d.sigs.map(function (s, i) { return [s, i]; }).filter(function (x) { return x[0].k === "state"; })
        .map(function (x) { return x[0].p + " = " + fmtVal(self.val(x[1], k), x[0], "hex"); });
      var delta = "";
      if (this.refCursor !== null) {
        var dk = k - this.refCursor, sign = dk >= 0 ? "+" : "";
        var dns = t.period ? " (" + sign + Math.round(dk * t.period).toLocaleString() + " ns)" : "";
        delta = ' · <span class="wv-delta">Δ = ' + sign + dk.toLocaleString() + " " + unit + "s" + esc(dns) +
          " from A (" + this.refCursor.toLocaleString() + ")</span>";
      }
      this.read.innerHTML = "<b>" + unit + " " + k.toLocaleString() + "</b>" + esc(ns) + delta +
        (st.length ? " · " + esc(st.join(", ")) : "") + (here.length ? ' · <span class="ev">' + esc(here.join("; ")) + "</span>" : "");
    }
    this.syncButtons();
    if (this.linked) this.applyStructure();
  };

  // what the diagrams show at the cursor (bind.py's rules)
  Viewer.prototype.edgeState = function (rule, k) {
    var self = this;
    function v(i, kk) { return self.val(i, kk); }
    if (rule[0] === "h") { var a = v(rule[1], k), b = v(rule[2], k); return a === 1 && b === 1 ? "xfer" : a === 1 ? "stall" : ""; }
    if (rule[0] === "q" || rule[0] === "c") return v(rule[1], k) === 1 ? "on" : "";
    if (!this.kept(k - 1)) return "";
    for (var j = 1; j < rule.length; j++) if (v(rule[j], k) !== v(rule[j], k - 1)) return "chg";
    return "";
  };
  Viewer.prototype.applyStructure = function () {
    var sec = this.section, b = this.data.bind, k = this.cursor, self = this, d = this.data;
    var figs = qa(sec, ".figure");
    var blk = q1(sec, ".figure svg.blk:not(.fsm):not(.logic):not(.heat)");
    var acts = ["act-xfer", "act-stall", "act-on", "act-chg"];
    qa(sec, ".act-xfer,.act-stall,.act-on,.act-chg,.now,.taken").forEach(function (e) {
      e.classList.remove("act-xfer", "act-stall", "act-on", "act-chg", "now", "taken");
    });
    if (k === null) {
      var lv0 = q1(sec, ".lviews");
      if (lv0 && lv0._logic) lv0._logic.fromViewer(this, null);
      sec.classList.remove("has-cycle");
      qa(sec, "svg.timed").forEach(function (s) { s.classList.remove("timed"); });
      qa(sec, "[data-live]").forEach(function (e) { e.textContent = ""; });
      qa(sec, ".has-live").forEach(function (e) { e.classList.remove("has-live"); });
      qa(sec, ".cyclebadge").forEach(function (e) { e.remove(); });
      return;
    }
    sec.classList.add("has-cycle");
    if (blk) {
      blk.classList.add("timed");
      Object.keys(b.edges).forEach(function (id) {
        var st = self.edgeState(b.edges[id], k);
        if (!st) return;
        blk.querySelectorAll('.edge[data-e="' + id + '"]').forEach(function (e) { e.classList.add("act-" + st); });
      });
      blk.querySelectorAll("text.live[data-live]").forEach(function (t) {
        var n = t.getAttribute("data-live"), i = b.regs[n] !== undefined ? b.regs[n] : b.ports[n];
        var txt = i === undefined ? "" : fmtVal(self.val(i, k), d.sigs[i], self.radixOf(i));
        if (txt.length > 12) txt = txt.slice(0, 5) + "…" + txt.slice(-5); // a wide bus: the waveform has it all
        t.textContent = i === undefined ? "" : "= " + txt;
        var node = t.closest(".node");
        if (node) node.classList.toggle("has-live", i !== undefined);
      });
    }
    qa(sec, "svg.fsm[data-reg]").forEach(function (svg) {
      var i = b.fsm[svg.getAttribute("data-reg")];
      if (i === undefined) return;
      svg.classList.add("timed");
      var s = d.sigs[i], cur = fmtVal(self.val(i, k), s), nxt = self.kept(k + 1) ? fmtVal(self.val(i, k + 1), s) : null;
      svg.querySelectorAll('.node.state[data-state="' + cur + '"]').forEach(function (n) { n.classList.add("now"); });
      if (nxt) svg.querySelectorAll('.edge.tr[data-tr="' + cur + ">" + nxt + '"]').forEach(function (e) { e.classList.add("taken"); });
    });
    qa(sec, "td.livecol[data-live]").forEach(function (td) {
      var n = td.getAttribute("data-live"), i = b.regs[n] !== undefined ? b.regs[n] : b.ports[n];
      td.textContent = i === undefined ? "" : fmtVal(self.val(i, k), d.sigs[i], self.radixOf(i));
    });
    var lv = q1(sec, ".lviews");
    if (lv && lv._logic) lv._logic.fromViewer(this, k);
    var label = this.unit + " " + k.toLocaleString() + " of " + this.test.name;
    figs.forEach(function (f) {
      if (!f.querySelector("svg.timed")) return;
      var bd = f.querySelector(".cyclebadge");
      if (!bd) {
        bd = document.createElement("button"); bd.type = "button"; bd.className = "cyclebadge noprint";
        bd.title = "go to the waveform";
        bd.addEventListener("click", function () {
          if (bd.closest("#tour-stage")) { location.hash = "#wave-" + self.mod; return; }
          self.el.scrollIntoView({ block: "center" });
        });
        var tools = f.querySelector(".legend .tools");
        if (tools) tools.insertBefore(bd, tools.firstChild); else f.appendChild(bd);
      }
      bd.textContent = "⏱ " + label;
    });
  };

  Viewer.prototype.setCursor = function (k, reveal) {
    if (k === null || k === undefined) return;
    this.cursor = k; this.linked = true;
    if (reveal !== false) this.reveal(k);
    this.update();
  };
  Viewer.prototype.reveal = function (k) {
    var u = this.xOf(k); if (u === null) return;
    var W = this.plot.clientWidth || 600, span = W / this.scale;
    if (u < this.off + 1 || u + 1 > this.off + span - 1) this.off = Math.max(0, u - span * 0.3);
  };
  Viewer.prototype.step = function (dir) {
    var k = this.cursor;
    if (k === null) { this.setCursor(this.evs.length ? this.evs[0][0] : this.test.segs[0][0]); return; }
    var nk = k + dir;
    if (!this.kept(nk)) { // jump over a gap to the next kept window
      var segs = this.test.segs, i;
      if (dir > 0) { for (i = 0; i < segs.length; i++) if (segs[i][0] > k) { nk = segs[i][0]; break; } }
      else { for (i = segs.length - 1; i >= 0; i--) if (segs[i][1] - 1 < k) { nk = segs[i][1] - 1; break; } }
      if (!this.kept(nk)) return;
    }
    this.setCursor(nk);
  };
  Viewer.prototype.stepEvent = function (dir) {
    var k = this.cursor === null ? (dir > 0 ? -1 : Infinity) : this.cursor, self = this;
    var evs = this.evs.filter(function (e) { return self.kept(e[0]) && (dir > 0 ? e[0] > k : e[0] < k); });
    if (!evs.length) return;
    this.setCursor(dir > 0 ? evs[0][0] : evs[evs.length - 1][0]);
  };
  Viewer.prototype.stepChange = function (dir) {
    var i = this.selectedSig;
    if (i === null || i === undefined) { this.stepEvent(dir); return; }
    var ks = this.ks[i] || [], vs = this.vs[i] || [], k = this.cursor === null ? (dir > 0 ? -1 : Infinity) : this.cursor, self = this;
    var cand = [];
    for (var j = 1; j < ks.length; j++) {
      if (vs[j] === vs[j - 1]) continue;
      var c = ks[j];
      if (self.kept(c) && (dir > 0 ? c > k : c < k)) cand.push(c);
    }
    if (!cand.length) return;
    this.setCursor(dir > 0 ? cand[0] : cand[cand.length - 1]);
  };
  Viewer.prototype.setRef = function (k) {
    this.refCursor = (k === null || k === this.refCursor) ? null : k;
    var mb = this.el.querySelector('[data-w="mark"]');
    if (mb) mb.setAttribute("aria-pressed", String(this.refCursor !== null));
    this.update();
  };
  Viewer.prototype.act = function (a, btn) {
    var W = this.plot.clientWidth || 600, mid = this.off + W / this.scale / 2;
    if (a === "next") this.step(1);
    else if (a === "prev") this.step(-1);
    else if (a === "next-ev") this.stepEvent(1);
    else if (a === "prev-ev") this.stepEvent(-1);
    else if (a === "next-chg") this.stepChange(1);
    else if (a === "prev-chg") this.stepChange(-1);
    else if (a === "in" || a === "out") {
      var f = a === "in" ? 1.6 : 1 / 1.6, c = this.cursor !== null ? this.xOf(this.cursor) : mid;
      this.zoom(f, c === null ? mid : c + 0.5);
    } else if (a === "fit") { this.fitTo(0, this.units); this.update(); }
    else if (a === "radix") {
      var order = ["hex", "dec", "sdec", "bin"], names = { hex: "hex", dec: "dec", sdec: "signed", bin: "bin" };
      this.radix = order[(order.indexOf(this.radix) + 1) % 4]; btn.textContent = names[this.radix]; this.update();
    } else if (a === "mark") {
      if (this.refCursor !== null) this.setRef(null);
      else if (this.cursor !== null) this.setRef(this.cursor);
    } else if (a === "dock") {
      var on = !this.el.classList.contains("docked");
      document.querySelectorAll(".wv.docked").forEach(function (o) { o.classList.remove("docked"); var b = o.querySelector('[data-w="dock"]'); if (b) b.setAttribute("aria-pressed", "false"); });
      this.el.classList.toggle("docked", on); btn.setAttribute("aria-pressed", String(on));
      document.body.classList.toggle("wv-docked", on);
      this.draw();
    } else if (a === "clear") {
      this.cursor = null; this.refCursor = null; this.linked = false;
      var mb = this.el.querySelector('[data-w="mark"]'); if (mb) mb.setAttribute("aria-pressed", "false");
      this.applyStructure(); this.update();
    }
  };
  Viewer.prototype.zoom = function (f, aboutU) {
    var ns = Math.max(0.2, Math.min(80, this.scale * f));
    var nextOff = aboutU - (aboutU - this.off) * this.scale / ns;
    this.scale = ns;
    this.off = Math.min(this.maxOff(), Math.max(0, nextOff));
    this.draw();
  };
  Viewer.prototype.key = function (ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    var k = ev.key;
    if (k === "ArrowRight") { ev.shiftKey ? this.stepEvent(1) : this.step(1); }
    else if (k === "ArrowLeft") { ev.shiftKey ? this.stepEvent(-1) : this.step(-1); }
    else if (k === "n") this.stepChange(1);
    else if (k === "p") this.stepChange(-1);
    else if (k === "+" || k === "=") this.act("in");
    else if (k === "-") this.act("out");
    else if (k === "Home") this.setCursor(this.test.segs[0][0]);
    else if (k === "End") { var s = this.test.segs; this.setCursor(s[s.length - 1][1] - 1); }
    else if (k === "Escape") this.act("clear");
    else return;
    ev.preventDefault();
  };
  Viewer.prototype.bindPointer = function () {
    var self = this, cv = this.canvas, pts = {}, start = null, moved = 0, pinch = null;
    function uAt(cx) { var r = cv.getBoundingClientRect(); return self.off + (cx - r.left) / self.scale; }
    cv.addEventListener("pointerdown", function (ev) {
      pts[ev.pointerId] = ev.clientX;
      var ids = Object.keys(pts);
      if (ids.length === 2) { pinch = Math.abs(pts[ids[0]] - pts[ids[1]]); }
      else { start = { x: ev.clientX, off: self.off }; moved = 0; }
    });
    cv.addEventListener("pointermove", function (ev) {
      if (pts[ev.pointerId] === undefined) return;
      pts[ev.pointerId] = ev.clientX;
      var ids = Object.keys(pts);
      if (ids.length === 2 && pinch) {
        var d = Math.abs(pts[ids[0]] - pts[ids[1]]);
        if (pinch > 4 && d > 4) self.zoom(d / pinch, uAt((pts[ids[0]] + pts[ids[1]]) / 2));
        pinch = d; moved = 99; return;
      }
      if (!start) return;
      var dx = ev.clientX - start.x;
      moved = Math.max(moved, Math.abs(dx));
      if (moved > 4) { self.off = Math.min(self.maxOff(), Math.max(0, start.off - dx / self.scale)); self.draw(); }
    });
    function up(ev) {
      var was = pts[ev.pointerId] !== undefined;
      delete pts[ev.pointerId];
      if (Object.keys(pts).length < 2) pinch = null;
      if (was && moved <= 4 && ev.type === "pointerup") {
        var r = cv.getBoundingClientRect();
        var kk = self.kOf(uAt(ev.clientX));
        if (kk !== null) {
          if (ev.shiftKey) self.setRef(kk);
          else self.setCursor(kk, false);
        }
        cv.focus({ preventScroll: true });
      }
      if (!Object.keys(pts).length) start = null;
    }
    cv.addEventListener("pointerup", up);
    cv.addEventListener("pointercancel", up);
    cv.addEventListener("wheel", function (ev) {
      if (ev.ctrlKey || ev.metaKey) { ev.preventDefault(); self.zoom(Math.exp(-ev.deltaY * 0.003), uAt(ev.clientX)); }
      else if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
        ev.preventDefault(); self.off = Math.min(self.maxOff(), Math.max(0, self.off + (ev.deltaX || ev.deltaY) / self.scale)); self.draw();
      }
    }, { passive: false });
  };
  Viewer.prototype.latency = function () {
    var box = this.el.querySelector(".wv-lat"), L = this.test.latency || {}, self = this, out = [];
    if (!L.text && L.measured === undefined) { box.innerHTML = ""; return; }
    var expect = "";
    if (L.expected !== undefined) expect = "gives <b>" + L.expected.toLocaleString() + "</b> " + this.unit + "s at this point";
    else if (L.expr) expect = "is an expression (<code>" + esc(L.expr) + "</code>) but not evaluable here: " + esc(L.why || "").replace(/`([^`]+)`/g, "<code>$1</code>");
    else expect = "is prose (no leading expression), so no expected value is computed";
    out.push('<div><span class="lk">expected</span> <code>Latency:</code> “' + esc(L.text) + "” " + expect + ".</div>");
    if (L.measured !== undefined) {
      out.push('<div><span class="lk">measured</span> first transaction of this test: <b>' + L.measured.toLocaleString() + "</b> " + this.unit +
        's, from <button type="button" class="jump" data-k="' + L.from[0] + '">' + esc(L.from[1]) + " at " + L.from[0] + "</button> to " +
        '<button type="button" class="jump" data-k="' + L.to[0] + '">' + esc(L.to[1]) + " at " + L.to[0] + "</button>" +
        (L.named ? " (the endpoints the tag names)" : " (the first input event to the first output valid or done)") + ".</div>");
    } else out.push('<div><span class="lk">measured</span> no input and output event pair was found in this test.</div>');
    if (L.agree === true) out.push('<div class="agree">✓ the trace agrees with the tag</div>');
    if (L.agree === false) out.push('<div class="warnbox">The trace disagrees with the tag: expected ' + L.expected + ", measured " + L.measured + ". <code>asp doc --check --waves</code> lists it.</div>");
    box.innerHTML = out.join("");
    box.querySelectorAll(".jump").forEach(function (b) {
      b.addEventListener("click", function () { self.setCursor(Number(b.getAttribute("data-k"))); });
    });
  };
  Viewer.prototype.suspendForTour = function () {
    if (this._tourSaved) return;
    this._tourSaved = {
      filter: this.filter,
      pinned: Object.assign({}, this.pinned),
      sigRadix: Object.assign({}, this.sigRadix),
      radix: this.radix,
    };
    this.filter = "";
    this.pinned = {};
    this.sigRadix = {};
    var flt = this.el.querySelector(".wv-filter");
    if (flt) flt.value = "";
    this.buildNames();
    this.update();
  };
  Viewer.prototype.restoreFromTour = function () {
    if (!this._tourSaved) return;
    var s = this._tourSaved;
    this._tourSaved = null;
    this.filter = s.filter;
    this.pinned = s.pinned;
    this.sigRadix = s.sigRadix;
    this.radix = s.radix;
    var rb = this.el.querySelector('[data-w="radix"]');
    var names = { hex: "hex", dec: "dec", sdec: "signed", bin: "bin" };
    if (rb) rb.textContent = names[this.radix] || this.radix;
    var flt = this.el.querySelector(".wv-filter");
    if (flt) flt.value = this.filter;
    this.buildNames();
    this.update();
  };
  Viewer.prototype.setSpot = function (names) { // the tour's signals: other rows dimmed
    var d = this.data, self = this;
    if (!names || !names.length) { this.spot = null; this.buildNames(); this.update(); return; }
    var want = {}; names.forEach(function (n) { want[n] = 1; want[n + "_q"] = 1; });
    this.spot = {};
    var any = false;
    d.sigs.forEach(function (s, i) {
      if (want[s.p] || want[s.p.replace(/\[\d+\]$/, "")]) { self.spot[i] = true; self.open[s.g] = true; any = true; }
    });
    if (!any) this.spot = null;
    this.buildNames(); this.update();
  };
  Viewer.prototype.window = function (k, before, after) { // show cycles k-before .. k+after
    var u = this.xOf(k); if (u === null) return;
    this.fitTo(Math.max(0, u - before), u + after + 1);
    this.setCursor(k, false);
  };
  Viewer.prototype.fromHash = function (args) { // [test, cycle, "dock"]
    var t = Number(args[0] || 0);
    if (t !== this.t) this.setTest(t);
    if (args.indexOf("dock") >= 0 && !this.el.classList.contains("docked")) this.act("dock", this.el.querySelector('[data-w="dock"]'));
    if (args[1] !== undefined && args[1] !== "" && args[1] !== "dock") {
      var k = Number(args[1]);
      if (args.indexOf("zoom") >= 0) { var u = this.xOf(k); if (u !== null) this.fitTo(Math.max(0, u - 8), u + 24); }
      this.setCursor(k);
    } else this.draw();
    if (this.el.classList.contains("docked")) { // docked: the diagram is what to look at
      var fig = this.section.querySelector(".figure");
      if (fig) setTimeout(function () { fig.scrollIntoView({ block: "start" }); window.scrollBy(0, -60); }, 0);
    }
  };

  // ── logic views: tabs, the evaluator, values on the wires, cones ─────────────────────
  // The evaluator computes yosys's word-level cells (logic.py has the same semantics and
  // the tests compare the two): operands extended by their signedness when both are
  // signed, results truncated to the output width; unknown inputs give no value.
  function lmask(w) { return (1n << BigInt(w)) - 1n; }
  function lword(vals, bits) {
    var v = 0n;
    for (var i = 0; i < bits.length; i++) {
      var b = bits[i];
      if (typeof b === "number") { var x = vals.get(b); if (x === undefined) return null; if (x) v |= 1n << BigInt(i); }
      else if (b === "1") v |= 1n << BigInt(i);
      else if (b !== "0") return null;
    }
    return v;
  }
  function lput(vals, bits, v) {
    for (var i = 0; i < bits.length; i++) {
      var b = bits[i];
      if (typeof b !== "number") continue;
      if (v === null || v === undefined) vals.delete(b); else vals.set(b, Number((v >> BigInt(i)) & 1n));
    }
  }
  function lsx(v, w, s) {
    if (w <= 0) return 0n;
    v &= lmask(w);
    if (s && ((v >> BigInt(w - 1)) & 1n)) v -= 1n << BigInt(w);
    return v;
  }
  function lmin(a, b) { return a < b ? a : b; }
  function lcell(c, vals) {
    var t = c[0], p = c[1], ins = c[2], outs = c[3];
    var yw = outs.Y ? outs.Y.length : 0, ym = lmask(yw);
    function fin(v) { return { Y: v & ym }; }
    function w(pin) { return ins[pin] ? lword(vals, ins[pin]) : null; }
    var A = ins.A ? w("A") : null, B = ins.B ? w("B") : null;
    if (/^\$_/.test(t)) { // generic gates
      if (A === null || (ins.B && B === null)) return null;
      var S = ins.S ? w("S") : null;
      switch (t) {
        case "$_AND_": return { Y: A & B }; case "$_OR_": return { Y: A | B };
        case "$_XOR_": return { Y: A ^ B }; case "$_XNOR_": return { Y: 1n ^ (A ^ B) };
        case "$_NAND_": return { Y: 1n ^ (A & B) }; case "$_NOR_": return { Y: 1n ^ (A | B) };
        case "$_ANDNOT_": return { Y: A & (1n ^ B) }; case "$_ORNOT_": return { Y: A | (1n ^ B) };
        case "$_NOT_": return { Y: 1n ^ A }; case "$_BUF_": return { Y: A };
        case "$_MUX_": return S === null ? null : { Y: S ? B : A };
        case "$_NMUX_": return S === null ? null : { Y: 1n ^ (S ? B : A) };
      }
      return null;
    }
    var aw = ins.A ? ins.A.length : 0, bw = ins.B ? ins.B.length : 0;
    var sa = !!p.A_SIGNED, sb = !!p.B_SIGNED, both = sa && sb;
    switch (t) {
      case "$not": return A === null ? null : fin(~lsx(A, aw, sa));
      case "$pos": return A === null ? null : fin(lsx(A, aw, sa));
      case "$neg": return A === null ? null : fin(-lsx(A, aw, sa));
      case "$reduce_and": return A === null ? null : fin(A === lmask(aw) ? 1n : 0n);
      case "$reduce_or": case "$reduce_bool": return A === null ? null : fin(A !== 0n ? 1n : 0n);
      case "$reduce_xor": case "$reduce_xnor": {
        if (A === null) return null;
        var par = 0n; for (var i = 0; i < aw; i++) par ^= (A >> BigInt(i)) & 1n;
        return fin(t === "$reduce_xor" ? par : par ^ 1n);
      }
      case "$logic_not": return A === null ? null : fin(A === 0n ? 1n : 0n);
    }
    if (t === "$mux" || t === "$pmux" || t === "$bmux" || t === "$demux" || t === "$bwmux") {
      var s = w("S"); if (s === null) return null;
      var W = p.WIDTH !== undefined ? p.WIDTH : yw;
      if (t === "$mux") { var pick = s !== 0n ? B : A; return pick === null ? null : { Y: pick }; } // only the selected input needs a value
      if (t === "$bwmux") { if (A === null || B === null) return null; return { Y: (A & ~s) | (B & s) }; }
      if (t === "$pmux") {
        if (A === null) return null;
        var sw = ins.S.length;
        for (var k = 0; k < sw; k++) if ((s >> BigInt(k)) & 1n) { var word = lword(vals, ins.B.slice(k * W, (k + 1) * W)); return word === null ? null : { Y: word }; }
        return { Y: A };
      }
      if (t === "$bmux") { if (A === null) return null; return { Y: (A >> (s * BigInt(W))) & lmask(W) }; }
      if (A === null) return null;
      return { Y: (A & lmask(W)) << (s * BigInt(W)) };
    }
    if (A === null || B === null) return null;
    if (t === "$logic_and") return fin(A !== 0n && B !== 0n ? 1n : 0n);
    if (t === "$logic_or") return fin(A !== 0n || B !== 0n ? 1n : 0n);
    var cw = Math.max(aw, yw), lim = BigInt(cw + 1);
    if (t === "$shiftx") {
      var bo = (sb ? lsx(B, bw, true) : B);
      if (bo < 0n || bo + BigInt(yw) > BigInt(aw)) return null;
      return { Y: (A >> bo) & ym };
    }
    if (t === "$shl" || t === "$sshl") return { Y: (lsx(A, aw, sa) << lmin(B, lim)) & ym };
    if (t === "$sshr" && sa) return { Y: (lsx(A, aw, true) >> lmin(B, lim)) & ym };
    if (t === "$shr" || t === "$sshr") return { Y: ((lsx(A, aw, sa) & lmask(cw)) >> lmin(B, lim)) & ym };
    if (t === "$shift") {
      var bs = sb ? lsx(B, bw, true) : B, ax = lsx(A, aw, sa);
      return { Y: bs < 0n ? (ax << lmin(-bs, lim)) & ym : ((ax & lmask(cw)) >> lmin(bs, lim)) & ym };
    }
    var x = lsx(A, aw, both), y = lsx(B, bw, both);
    switch (t) {
      case "$and": return fin(x & y); case "$or": return fin(x | y); case "$xor": return fin(x ^ y);
      case "$xnor": return fin(~(x ^ y)); case "$add": return fin(x + y); case "$sub": return fin(x - y);
      case "$mul": return fin(x * y);
      case "$div": case "$mod": case "$divfloor": case "$modfloor": {
        if (y === 0n) return null;
        var q = x / y; // BigInt division truncates toward zero
        if ((t === "$divfloor" || t === "$modfloor") && (x % y !== 0n) && ((x < 0n) !== (y < 0n))) q -= 1n;
        return fin(t === "$div" || t === "$divfloor" ? q : x - y * q);
      }
      case "$eq": case "$eqx": return fin(x === y ? 1n : 0n);
      case "$ne": case "$nex": return fin(x !== y ? 1n : 0n);
      case "$lt": return fin(x < y ? 1n : 0n); case "$le": return fin(x <= y ? 1n : 0n);
      case "$gt": return fin(x > y ? 1n : 0n); case "$ge": return fin(x >= y ? 1n : 0n);
      case "$lut": { var L = BigInt(p.LUT || 0); return { Y: (L >> A) & 1n }; }
    }
    return null;
  }
  function levaluate(data, srcVals) { // srcVals: BigInt or null per source
    var vals = new Map();
    data.srcs.forEach(function (s, i) { var v = srcVals[i]; if (v !== null && v !== undefined) lput(vals, s[1], v & lmask(s[1].length)); });
    data.cells.forEach(function (c) {
      var out = null;
      try { out = lcell(c, vals); } catch (e) { out = null; }
      Object.keys(c[3]).forEach(function (pin) { lput(vals, c[3][pin], out ? out[pin] : null); });
    });
    return vals;
  }
  window.aspLogic = { evaluate: levaluate, word: lword };

  function lfmt(v, w, radix) {
    if (v === null || v === undefined) return "";
    if (w === 1) return String(v);
    if (radix === "hex") return "0x" + v.toString(16);
    if (radix === "signed") return String(lsx(v, w, true));
    return v.toString();
  }
  function lparse(text, w) {
    var t = String(text).trim().replace(/_/g, "");
    if (!t) return null;
    var v;
    try {
      if (/^-?\d+$/.test(t)) v = BigInt(t);
      else if (/^-?0[xX][0-9a-fA-F]+$/.test(t) || /^-?0[bB][01]+$/.test(t)) v = t[0] === "-" ? -BigInt(t.slice(1)) : BigInt(t);
      else return undefined;
    } catch (e) { return undefined; }
    if (v < -(1n << BigInt(w)) || v >= (1n << BigInt(w))) return undefined;
    return v & lmask(w);
  }

  function lunpack(p) { // [5, -3, "0"] -> [5, 6, 7, 8, "0"] (opview.pack)
    var out = [];
    for (var i = 0; i < p.length; i++) {
      var x = p[i];
      if (typeof x === "number" && x < 0) { var f = out[out.length - 1]; for (var k = 1; k <= -x; k++) out.push(f + k); }
      else out.push(x);
    }
    return out;
  }
  function lunpackAll(o) {
    if (Array.isArray(o)) {
      if (o.length && o.every(function (x) { return typeof x === "number" || typeof x === "string"; })) return lunpack(o);
      return o.map(lunpackAll);
    }
    if (o && typeof o === "object") { var r = {}; Object.keys(o).forEach(function (k) { r[k] = lunpackAll(o[k]); }); return r; }
    return o;
  }
  function lload(raw) {
    if (!raw.packed) return raw;
    var d = {}; Object.keys(raw).forEach(function (k) { d[k] = raw[k]; });
    d.cells = raw.cells.map(function (c) { return [c[0], c[1], lunpackAll(c[2]), lunpackAll(c[3])]; });
    d.srcs = raw.srcs.map(function (s) { return [s[0], lunpack(s[1]), s[2], s[3]]; });
    ["pins", "upins", "edges", "nets"].forEach(function (k) { if (raw[k]) d[k] = lunpackAll(raw[k]); });
    return d;
  }
  window.aspLogic.load = lload;

  function LogicView(el) {
    var self = this;
    this.el = el; this.mod = el.getAttribute("data-mod");
    this.section = el.closest(".view");
    this.data = lload(JSON.parse(el.querySelector("script.lg-data").textContent));
    this.radix = this.data.radix || "dec";
    this.srcIdx = {};
    this.data.srcs.forEach(function (s, i) { self.srcIdx[s[0]] = i; });
    el.id = "ops-" + this.mod;
    el.querySelectorAll(".ltabs [data-lt]").forEach(function (b) {
      b.addEventListener("click", function () { self.tab(b.getAttribute("data-lt")); });
    });
    el.querySelectorAll(".lsrc input[data-src]").forEach(function (inp) {
      inp.addEventListener("input", function () { self.typed = true; self.fromInputs(); });
    });
    el.querySelectorAll("[data-l]").forEach(function (b) {
      b.addEventListener("click", function () {
        var a = b.getAttribute("data-l");
        if (a === "radix") {
          var order = ["dec", "hex", "signed"];
          self.radix = order[(order.indexOf(self.radix) + 1) % 3]; b.textContent = self.radix;
          self.render();
        } else if (a === "clear") {
          el.querySelectorAll(".lsrc input").forEach(function (i) { i.value = ""; i.classList.remove("bad"); });
          self.vals = null; self.render();
        }
      });
    });
    el.querySelectorAll('[data-act="unfold"]').forEach(function (b) {
      b.addEventListener("click", function () { self.unfold(b); });
    });
    // a wire: the gates that compute it
    el.querySelectorAll("svg.logic.ops .edge[data-e]").forEach(function (e) {
      e.addEventListener("click", function (ev) {
        var nets = self.data.edgeNets[e.getAttribute("data-e")] || [];
        if (!nets.length) return;
        ev.stopPropagation(); ev.preventDefault();
        self.showCone(nets);
      });
    });
    var csel = el.querySelector(".lcone-sel");
    if (csel) csel.addEventListener("change", function () { self.pickCone(csel.value); });
    var psel = el.querySelector(".lprof-sel");
    if (psel) psel.addEventListener("change", function () {
      el.querySelectorAll(".lprof[data-net]").forEach(function (d) { d.toggleAttribute("data-off", d.getAttribute("data-net") !== psel.value); });
      self.fit("cols");
    });
    this.initErr();
    this.render();
  }
  LogicView.prototype.tab = function (k) {
    this.el.querySelectorAll(".ltabs [data-lt]").forEach(function (b) { b.setAttribute("aria-selected", b.getAttribute("data-lt") === k ? "true" : "false"); });
    this.el.querySelectorAll(".lpanel[data-lp]").forEach(function (p) { p.toggleAttribute("data-off", p.getAttribute("data-lp") !== k); });
    this.fit(k);
  };
  LogicView.prototype.fit = function (k) {
    var p = this.el.querySelector('.lpanel[data-lp="' + k + '"]');
    if (p) p.querySelectorAll(".figure").forEach(function (f) { if (f.offsetParent !== null) fitFigure(f); });
  };
  LogicView.prototype.unfold = function (btn) {
    var panel = this.el.querySelector('.lpanel[data-lp="ops"]');
    var figs = panel.querySelectorAll(".lfold");
    var showUn = btn.closest(".lfold").getAttribute("data-f") === "folded";
    figs.forEach(function (f) { f.toggleAttribute("data-off", (f.getAttribute("data-f") === "unfolded") !== showUn); });
    this.fit("ops"); this.render();
  };
  LogicView.prototype.showCone = function (nets) {
    var have = this.data.cones, sel = this.el.querySelector(".lcone-sel");
    var opts = sel ? Array.prototype.map.call(sel.options, function (o) { return o.value; }) : [];
    var pick = nets.filter(function (n) { return have.indexOf(n) >= 0; })[0] || nets.filter(function (n) { return opts.indexOf(n) >= 0; })[0];
    if (!pick) return;
    this.tab("gates");
    if (sel) sel.value = pick;
    this.pickCone(pick);
    var pane = this.el.querySelector('.lcone[data-net="' + pick.replace(/"/g, '\\"') + '"]');
    if (pane) pane.scrollIntoView({ block: "start" });
  };
  LogicView.prototype.pickCone = function (net) {
    this.el.querySelectorAll(".lcone[data-net]").forEach(function (d) { d.toggleAttribute("data-off", d.getAttribute("data-net") !== net); });
    this.fit("gates");
  };
  LogicView.prototype.fromInputs = function () {
    var self = this, vals = this.data.srcs.map(function () { return null; }), any = false;
    this.el.querySelectorAll(".lsrc input[data-src]").forEach(function (inp) {
      var i = Number(inp.getAttribute("data-src")), s = self.data.srcs[i];
      var v = lparse(inp.value, s[1].length);
      inp.classList.toggle("bad", v === undefined);
      if (v !== undefined && v !== null) { vals[i] = v; any = true; }
    });
    this.origin = "typed"; this.cycle = null;
    this.vals = any ? levaluate(this.data, vals) : null;
    this.render();
  };
  LogicView.prototype.fromHash = function (args) { // [name=value ..., tab=gates, net=low_or]
    var self = this, tab = "ops", net = null, prof = null;
    args.forEach(function (a) {
      var m = /^([^=]+)=(.*)$/.exec(a); if (!m) return;
      if (m[1] === "tab") { tab = m[2]; return; }
      if (m[1] === "net") { net = m[2]; return; }
      if (m[1] === "profile") { prof = m[2]; return; }
      var i = self.srcIdx[m[1]]; if (i === undefined) return;
      var inp = self.el.querySelector('.lsrc input[data-src="' + i + '"]'); if (inp) inp.value = m[2];
    });
    this.fromInputs();
    this.tab(tab);
    if (net) { var sel = this.el.querySelector(".lcone-sel"); if (sel) sel.value = net; this.pickCone(net); }
    if (prof) {
      var ps = this.el.querySelector(".lprof-sel"); if (ps) ps.value = prof;
      this.el.querySelectorAll(".lprof[data-net]").forEach(function (d) { d.toggleAttribute("data-off", d.getAttribute("data-net") !== prof); });
      this.fit("cols");
    }
  };
  LogicView.prototype.fromViewer = function (viewer, k) {
    if (k === null) { if (this.origin === "trace") { this.vals = null; this.render(); } return; }
    var self = this, idx = {};
    viewer.data.sigs.forEach(function (s, i) { idx[s.p] = i; });
    function tv(path) {
      var i = idx[path]; if (i === undefined) return null;
      var v = viewer.val(i, k);
      if (v === "x" || v === null || v === undefined) return null;
      return typeof v === "number" ? BigInt(v) : BigInt(v);
    }
    var vals = this.data.srcs.map(function (s) { return s[3] ? tv(s[3]) : null; });
    this.el.querySelectorAll(".lsrc input[data-src]").forEach(function (inp) {
      var v = vals[Number(inp.getAttribute("data-src"))]; inp.value = v === null ? "" : lfmt(v, self.data.srcs[Number(inp.getAttribute("data-src"))][1].length, self.radix); inp.classList.remove("bad");
    });
    this.vals = levaluate(this.data, vals);
    this.origin = "trace"; this.cycle = k; this.viewer = viewer;
    // the evaluator against every traced net the netlist names
    var bad = [], ok = 0, srcNames = {};
    this.data.srcs.forEach(function (s) { srcNames[s[3]] = 1; });
    Object.keys(this.data.nets).forEach(function (n) {
      if (srcNames[n] || idx[n] === undefined) return;
      var traced = tv(n); if (traced === null) return;
      var bits = self.data.nets[n], mask = 0n, val = 0n;
      for (var i = 0; i < bits.length; i++) {
        var b = bits[i], x = typeof b === "number" ? self.vals.get(b) : (b === "0" ? 0 : b === "1" ? 1 : undefined);
        if (x === undefined) continue;
        mask |= 1n << BigInt(i); if (x) val |= 1n << BigInt(i);
      }
      if (!mask) return;
      if ((traced & mask) !== val) bad.push([n, val, traced & mask]); else ok++;
    });
    this.checked = { ok: ok, bad: bad };
    this.render();
  };
  LogicView.prototype.render = function () {
    var self = this, vals = this.vals, d = this.data, radix = this.radix;
    var st = this.el.querySelector(".lsrc-st");
    this.el.querySelectorAll("svg.logic.ops").forEach(function (svg) {
      var unf = svg.classList.contains("unfolded"), pins = unf && d.upins ? d.upins : d.pins;
      svg.classList.toggle("valued", !!vals);
      svg.querySelectorAll(".node[data-node]").forEach(function (node) {
        var id = node.getAttribute("data-node"), np = pins[id];
        if (!np) return;
        if (node.classList.contains("port")) {
          var t = node.querySelector("text.live");
          var bits = np._[0];
          var v = vals ? lword(vals, bits) : null;
          if (t) t.textContent = v === null ? "" : "= " + lfmt(v, bits.length, radix);
          node.classList.toggle("has-live", v !== null);
          return;
        }
        node.querySelectorAll(".opv[data-pin]").forEach(function (t) {
          var lists = np[t.getAttribute("data-pin")] || [];
          var ir = radix === "signed" ? "dec" : radix; // signed applies to the ports only
          var vs = lists.map(function (b) { var v = vals ? lword(vals, b) : null; return v === null ? null : lfmt(v, b.length, ir); });
          var known = vs.filter(function (v) { return v !== null; });
          var text = !known.length ? "" : vs.length === 1 ? vs[0] : (vs.length <= 3 ? vs.join(", ") : vs[0] + ", " + vs[1] + " … " + vs[vs.length - 1]);
          if (text.length > 22) text = text.slice(0, 10) + "…" + text.slice(-8);
          t.textContent = text;
          var tip = node.querySelector("title");
          if (tip) {
            if (tip._base === undefined) tip._base = tip.textContent;
            tip.textContent = tip._base + (known.length ? "\nvalue" + (vs.length > 1 ? "s" : "") + ": " + vs.map(function (v) { return v === null ? "?" : v; }).join(", ") : "");
          }
        });
      });
      svg.querySelectorAll(".edge[data-e]").forEach(function (e) {
        var lists = (unf ? null : d.edges[e.getAttribute("data-e")]) || [], tip = e.querySelector("title");
        if (!tip) return;
        if (tip._base === undefined) tip._base = tip.textContent;
        var vs = lists.map(function (b) { var v = vals ? lword(vals, b) : null; return v === null ? "?" : lfmt(v, b.length, radix === "signed" ? "dec" : radix); });
        tip.textContent = tip._base + (vals && lists.length ? "\nvalue" + (vs.length > 1 ? "s" : "") + ": " + vs.join(", ") : "");
      });
    });
    if (!st) return;
    if (!vals) { st.textContent = ""; return; }
    var unknown = 0;
    d.cells.forEach(function (c) { Object.keys(c[3]).forEach(function (p) { var b = c[3][p].find(function (x) { return typeof x === "number"; }); if (b !== undefined && !vals.has(b)) unknown++; }); });
    var msg = this.origin === "trace" ? "Values at " + (this.viewer ? this.viewer.unit : "cycle") + " " + this.cycle + " of " + (this.viewer ? this.viewer.test.name : "") + ", from the waveform's inputs and registers." : "Values from the operands typed above.";
    if (unknown) msg += " " + unknown + " cell output(s) have no value (an input unknown, or a cell type not evaluated).";
    var html = esc(msg);
    if (this.origin === "trace" && this.checked) {
      var c = this.checked;
      if (c.bad.length) html += ' <span class="bad">The evaluator disagrees with the trace: ' + c.bad.slice(0, 3).map(function (b) { return "<code>" + esc(b[0]) + "</code> evaluated " + lfmt(b[1], 64, "hex") + ", traced " + lfmt(b[2], 64, "hex"); }).join("; ") + "</span>";
      else if (c.ok) html += ' <span class="ok">' + c.ok + " traced net(s) agree with the evaluator.</span>";
    }
    st.innerHTML = html;
  };
  LogicView.prototype.initErr = function () {
    var self = this, plot = this.el.querySelector(".lerr-plot"), d = this.data.err;
    if (!plot || !d) return;
    var img = plot.querySelector("img"), read = this.el.querySelector(".lerr-read");
    var ia = this.srcIdx[d.a], ib = this.srcIdx[d.b];
    var yb = null;
    Object.keys(this.data.pins).forEach(function (k) { if (k === "port:" + d.y) yb = self.data.pins[k]._[0]; });
    if (ia === undefined || ib === undefined || !yb) return;
    function at(ev) {
      var r = img.getBoundingClientRect();
      var nb = d.br[1] - d.br[0] + 1, na = d.ar[1] - d.ar[0] + 1;
      var b = d.br[0] + Math.min(nb - 1, Math.max(0, Math.floor((ev.clientX - r.left) / r.width * nb)));
      var a = d.ar[0] + Math.min(na - 1, Math.max(0, Math.floor((ev.clientY - r.top) / r.height * na)));
      var sv = self.data.srcs.map(function () { return null; });
      var wa = self.data.srcs[ia][1].length, wb = self.data.srcs[ib][1].length;
      sv[ia] = BigInt(a) & lmask(wa); sv[ib] = BigInt(b) & lmask(wb);
      var y = lword(levaluate(self.data, sv), yb);
      if (y === null) return;
      var ys = d.ar[0] < 0 ? lsx(y, yb.length, true) : y, exact = BigInt(a) * BigInt(b);
      read.innerHTML = "<code>" + esc(d.a) + " = " + a + ", " + esc(d.b) + " = " + b + "</code>: exact " + exact + ", cell <b>" + ys + "</b>, error <b>" + (ys - exact) + "</b>";
    }
    img.addEventListener("pointermove", at);
    img.addEventListener("click", function (ev) {
      at(ev);
      var r = img.getBoundingClientRect(), nb = d.br[1] - d.br[0] + 1, na = d.ar[1] - d.ar[0] + 1;
      var b = d.br[0] + Math.floor((ev.clientX - r.left) / r.width * nb), a = d.ar[0] + Math.floor((ev.clientY - r.top) / r.height * na);
      self.fromHash([d.a + "=" + a, d.b + "=" + b]);
      var inA = self.el.querySelector('.lsrc input[data-src="' + ia + '"]');
      if (inA) inA.scrollIntoView({ block: "center" });
    });
  };

  // ── search ───────────────────────────────────────────────────────────────────────────
  function initSearch() {
    var q = document.getElementById("q"), list = document.getElementById("qres");
    var src = document.getElementById("search-index");
    if (!q || !list || !src) return;
    var index = JSON.parse(src.textContent), hits = [], sel = 0;
    document.querySelectorAll("script.sf-data").forEach(function (el) {
      var mod = el.id.slice(3), f = JSON.parse(el.textContent);
      Object.keys(f).forEach(function (n) { index.push([n, f[n][0], mod, "sig"]); });
    });
    function render() {
      var t = q.value.trim().toLowerCase();
      if (!t) { list.hidden = true; q.setAttribute("aria-expanded", "false"); return; }
      hits = index.filter(function (e) { return e[0].toLowerCase().indexOf(t) >= 0; });
      hits.sort(function (a, b) {
        var pa = a[0].toLowerCase().indexOf(t) === 0 ? 0 : 1, pb = b[0].toLowerCase().indexOf(t) === 0 ? 0 : 1;
        return pa - pb || a[0].length - b[0].length;
      });
      hits = hits.slice(0, 24); sel = 0;
      list.innerHTML = hits.length ? hits.map(function (e, i) {
        return '<li role="option" id="qr' + i + '" data-i="' + i + '"' + (i === 0 ? ' aria-selected="true"' : "") + "><b>" + esc(e[0]) + '</b> <span class="k">' + esc(e[1]) + '</span> <span class="m">' + esc(e[2]) + "</span></li>";
      }).join("") : '<li class="none">nothing matches</li>';
      list.hidden = false; q.setAttribute("aria-expanded", "true");
    }
    function go(e) {
      list.hidden = true; q.blur();
      if (e[3] === "sig") { location.hash = "#m-" + e[2]; setTimeout(function () { openCard(e[2], e[0], null); }, 30); }
      else location.hash = e[3];
    }
    q.addEventListener("input", render);
    q.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        sel = Math.max(0, Math.min(hits.length - 1, sel + (ev.key === "ArrowDown" ? 1 : -1)));
        list.querySelectorAll("li").forEach(function (li, i) { li.setAttribute("aria-selected", i === sel ? "true" : "false"); });
        q.setAttribute("aria-activedescendant", "qr" + sel); ev.preventDefault();
      } else if (ev.key === "Enter" && hits[sel]) { go(hits[sel]); ev.preventDefault(); }
      else if (ev.key === "Escape") { q.value = ""; render(); q.blur(); }
    });
    list.addEventListener("mousedown", function (ev) {
      var li = ev.target.closest("li[data-i]"); if (li) { ev.preventDefault(); go(hits[Number(li.getAttribute("data-i"))]); }
    });
    q.addEventListener("blur", function () { setTimeout(function () { list.hidden = true; }, 150); });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "/" && !/input|textarea/i.test((document.activeElement || {}).tagName || "")) { q.focus(); ev.preventDefault(); }
    });
  }

  // ── signal card: driver, loads, source line, the waveform row ────────────────────────
  var factsCache = {};
  function facts(mod) {
    if (!factsCache[mod]) {
      var el = document.getElementById("sf-" + mod);
      factsCache[mod] = el ? JSON.parse(el.textContent) : {};
    }
    return factsCache[mod];
  }
  function openCard(mod, name, anchor) {
    var card = document.getElementById("sigcard"), f = facts(mod)[name];
    var sec = document.getElementById("m-" + mod), wv = sec && q1(sec, ".wv");
    var viewer = wv && wv._viewer, wi = -1;
    if (viewer) viewer.data.sigs.forEach(function (s, i) { if (s.p === name) wi = i; });
    if (!f && wi < 0) return false;
    var html = ['<button type="button" class="x" aria-label="close">×</button><div class="h"><code>' + esc(name) + "</code></div>"];
    if (f) {
      html.push('<div class="meta">' + esc(f[0]) + (f[1] ? " · " + f[1] + " bit" + (f[1] > 1 ? "s" : "") : "") + " · in " + esc(mod) + (f[5] ? " · interface " + esc(f[5]) : "") + "</div>");
      if (f[2]) html.push('<div><a href="#src-' + esc(mod) + "-L" + f[2] + '">source, line ' + f[2] + "</a></div>");
      html.push("<div><b>driven by</b> " + (f[3].length ? f[3].map(function (x) { return "<code>" + esc(x) + "</code>"; }).join(", ") : '<span class="meta">' + (/input/.test(f[0]) ? "the module's parent" : "not a drawn connection (see the source)") + "</span>") + "</div>");
      html.push("<div><b>drives</b> " + (f[4].length ? f[4].map(function (x) { return "<code>" + esc(x) + "</code>"; }).join(", ") : '<span class="meta">' + (/output/.test(f[0]) ? "the module's parent" : "not a drawn connection (see the source)") + "</span>") + "</div>");
    }
    if (wi >= 0) {
      var v = viewer.cursor !== null ? fmtVal(viewer.val(wi, viewer.cursor), viewer.data.sigs[wi], viewer.radixOf(wi)) : null;
      html.push('<div><button type="button" class="towave">show in the waveform</button>' + (v !== null ? " value at " + viewer.unit + " " + viewer.cursor + ": <code>" + esc(v) + "</code>" : "") + "</div>");
    }
    card.innerHTML = html.join("");
    card.hidden = false;
    var r = anchor ? anchor.getBoundingClientRect() : null;
    var cw = Math.min(360, window.innerWidth - 24);
    card.style.width = cw + "px";
    if (r && window.innerWidth > 600) {
      card.style.left = Math.max(8, Math.min(window.innerWidth - cw - 8, r.left)) + "px";
      var top = r.bottom + 6;
      card.style.top = top + "px"; card.style.bottom = "";
      if (top + card.offsetHeight > window.innerHeight - 8) card.style.top = Math.max(8, r.top - card.offsetHeight - 6) + "px";
    } else { card.style.left = "12px"; card.style.top = ""; card.style.bottom = "12px"; }
    card.querySelector(".x").addEventListener("click", function () { card.hidden = true; });
    var tw = card.querySelector(".towave");
    if (tw) tw.addEventListener("click", function () {
      card.hidden = true;
      var g = viewer.data.sigs[wi].g;
      if (!viewer.open[g]) { viewer.open[g] = true; viewer.buildNames(); viewer.update(); }
      var row = viewer.names.querySelector('.wv-s[data-i="' + wi + '"]');
      viewer.el.scrollIntoView({ block: "center" });
      if (row) { row.classList.add("flash"); setTimeout(function () { row.classList.remove("flash"); }, 1600); }
    });
    return true;
  }
  function initCards() {
    document.addEventListener("click", function (ev) {
      var card = document.getElementById("sigcard");
      if (!card) return;
      var t = ev.target;
      if (card.contains(t)) { if (t.closest("a")) card.hidden = true; return; }
      var sec = t.closest(".view.module");
      if (!sec && t.closest("#tour-stage") && TOUR && TOUR.home) sec = TOUR.home;
      if (!sec && t.closest(".tour-step") && TOUR && TOUR.home) sec = TOUR.home;
      var mod = sec ? sec.id.slice(2) : null, name = null, anchor = t;
      var el = t.closest("[data-sig]");
      if (el && mod) name = el.getAttribute("data-sig");
      if (!name && mod) {
        var node = t.closest("svg.blk .node.port[data-node], svg.blk .node.reg[data-node]");
        if (node) { var id = node.getAttribute("data-node").split(":"); if (id[1].indexOf("g:") !== 0) name = id.slice(1).join(":"); }
      }
      if (!name && mod && !ev.shiftKey) {
        var edge = t.closest("svg.blk .edge[data-src]:not([data-bundle])");
        if (edge && !edge.closest("svg.fsm")) name = edge.getAttribute("data-src");
      }
      if (!name) {
        var code = t.closest(".prose code.ref, .tour-step .notice code.ref");
        var m = code && /(?:^|: )(?:port|signal|register) (\S+) of (\S+)/.exec(code.getAttribute("title") || "");
        if (m) { mod = m[2]; name = m[1]; }
      }
      if (name && mod && openCard(mod, name, anchor)) { ev.preventDefault(); return; }
      card.hidden = true;
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") { var c = document.getElementById("sigcard"); if (c) c.hidden = true; }
    });
  }
  var printOpened = []; // collapsed sections opened for printing (there is no click on paper)
  window.addEventListener("beforeprint", function () {
    document.querySelectorAll(".figure").forEach(function (f) {
      if (f._svg) { f._svg.setAttribute("viewBox", [f._full.x, f._full.y, f._full.w, f._full.h].join(" ")); f._scroll.style.height = ""; }
    });
    document.querySelectorAll("details:not([open])").forEach(function (d) { d.open = true; printOpened.push(d); });
  });
  window.addEventListener("afterprint", function () {
    printOpened.forEach(function (d) { d.open = false; });
    printOpened = [];
  });
  window.addEventListener("resize", function () {
    document.querySelectorAll(".view.active .figure").forEach(function (f) {
      if (f._svg && !f._scroll.classList.contains("zoomed")) fitFigure(f);
    });
  });

  // ── the guided tour: one step at a time, each borrowing one view of a module ─────────
  // A step moves its module's own figure (or logic views, or waveform) into the stage and
  // puts it back when the step changes or the reader leaves the tour: nothing is copied.
  // Every DOM node here is made with createElement and textContent.
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function safeHref(h) { return typeof h === "string" && !/^[a-z][a-z0-9+.-]*:/i.test(h) && h.indexOf("//") !== 0 ? h : "#"; }
  function Tour(sec) {
    var self = this;
    this.sec = sec;
    this.steps = JSON.parse(document.getElementById("tour-data").textContent);
    this.stage = document.getElementById("tour-stage");
    this.arts = sec.querySelectorAll(".tour-step");
    this.i = 0; this.el = null; this.home = null; this.mark = null; this.visited = false;
    this.spotOn = true;
    sec.querySelectorAll("[data-tour]").forEach(function (b) {
      b.addEventListener("click", function () { self.go(self.i + (b.getAttribute("data-tour") === "next" ? 1 : -1)); });
    });
    var sp = sec.querySelector(".spot-btn");
    if (sp) sp.addEventListener("click", function () {
      self.spotOn = !self.spotOn;
      self.stage.classList.toggle("spot-off", !self.spotOn);
      sp.textContent = "spotlight: " + (self.spotOn ? "on" : "all");
      sp.setAttribute("aria-pressed", String(self.spotOn));
      if (self.el && self.el._viewer) self.el._viewer.draw();
    });
    document.addEventListener("keydown", function (ev) {
      if (!document.body.classList.contains("on-tour") || ev.altKey || ev.ctrlKey || ev.metaKey) return;
      var ae = document.activeElement;
      if (/input|textarea|select|canvas/i.test((ae || {}).tagName || "") || (ae && ae.closest && ae.closest(".wv"))) return;
      if (ev.key === "ArrowRight") { self.go(self.i + 1); ev.preventDefault(); }
      else if (ev.key === "ArrowLeft") { self.go(self.i - 1); ev.preventDefault(); }
    });
    this.pill = el("a", "tour-back noprint");
    this.pill.hidden = true;
    document.body.appendChild(this.pill);
  }
  Tour.prototype.go = function (i) {
    if (i < 0 || i >= this.steps.length) return;
    location.hash = "#tour/" + encodeURIComponent(this.steps[i].id);
  };
  Tour.prototype.index = function (ref) {
    if (ref === null || ref === undefined || ref === "") return this.visited ? this.i : 0;
    for (var i = 0; i < this.steps.length; i++) if (this.steps[i].id === ref) return i;
    var n = Number(ref);
    return n >= 1 && n <= this.steps.length ? n - 1 : 0;
  };
  Tour.prototype.leave = function () {
    if (!this.el) return;
    var e = this.el;
    e.classList.remove("tour-lock", "tour-borrowed");
    clearSpot(e);
    if (e._viewer) { e._viewer.setSpot(null); e._viewer.restoreFromTour(); }
    if (this.mark && this.mark.parentNode) { this.mark.parentNode.insertBefore(e, this.mark); this.mark.remove(); }
    e.querySelectorAll(".figure").forEach(function (f) { if (f._svg) fitFigure(f); });
    if (e._viewer) e._viewer.draw();
    this.el = null; this.home = null; this.mark = null;
  };
  Tour.prototype.pick = function (st, sec) {
    if (st.view === "waveform") return q1(sec, ".wv");
    if (st.view === "fsm") {
      var h = document.getElementById("fsm-" + st.mod + "-" + st.reg);
      var f = h && h.nextElementSibling;
      return f && f.classList.contains("figure") ? f : null;
    }
    var lv = q1(sec, ".lviews");
    if (lv) return lv;
    var blk = sec.querySelector("svg.blk:not(.fsm)");
    return blk ? blk.closest(".figure") : null;
  };
  Tour.prototype.show = function (ref) {
    var i = this.index(ref), st = this.steps[i];
    if (!st) return;
    this.leave();
    this.i = i; this.visited = true;
    this.sec.classList.toggle("later", i > 0);
    this.arts.forEach(function (a) { a.hidden = Number(a.getAttribute("data-step")) !== i; });
    this.sec.querySelectorAll(".dots a").forEach(function (a) {
      if (Number(a.getAttribute("data-step")) === i) a.setAttribute("aria-current", "step"); else a.removeAttribute("aria-current");
    });
    document.querySelectorAll(".side a[data-step]").forEach(function (a) { a.classList.toggle("here", Number(a.getAttribute("data-step")) === i); });
    var bs = this.sec.querySelectorAll("[data-tour]");
    bs.forEach(function (b) { b.disabled = b.getAttribute("data-tour") === "next" ? i === this.steps.length - 1 : i === 0; }, this);
    var sec = document.getElementById("m-" + st.mod);
    var insp = this.sec.querySelector(".inspect"), xb = this.sec.querySelector(".tour-actions .exp-btn");
    if (xb) xb.setAttribute("data-export", st.mod);
    if (insp) insp.setAttribute("href", "#m-" + st.mod);
    this.stage.replaceChildren();
    if (!sec) return;
    var e = this.pick(st, sec);
    if (!e) { this.stage.appendChild(el("p", "meta", "This view is not on the page (see the checks).")); return; }
    this.mark = document.createComment("tour");
    e.parentNode.insertBefore(this.mark, e);
    this.stage.appendChild(e);
    this.el = e; this.home = sec;
    e.classList.add("tour-borrowed");
    var wv = q1(sec, ".wv"), viewer = wv && wv._viewer;
    if (e._logic) {
      e.classList.add("tour-lock");
      var lg = e._logic, args = (st.ops || []).slice();
      if (st.tab) args.push("tab=" + st.tab);
      if (st.net) args.push("net=" + st.net);
      if (st.prof) args.push("profile=" + st.prof);
      if (!st.tab) args.push("tab=blocks");
      lg.fromHash(args);
      if (st.unfold) { var ub = e.querySelector('.lfold[data-f="folded"] [data-act="unfold"]'); if (ub) lg.unfold(ub); }
    }
    if (viewer && st.t !== undefined) {
      if (viewer.t !== st.t) viewer.setTest(st.t);
      viewer.window(st.k, st.win[0], st.win[1]);
    }
    if (e._viewer) {
      e._viewer.suspendForTour();
      if (e._viewer.radix === "hex") { // notices quote decimal values
        e._viewer.radix = "dec";
        var rb = e.querySelector('[data-w="radix"]'); if (rb) rb.textContent = "dec";
      }
      e._viewer.setSpot(st.sigs); e._viewer.draw();
    }
    var self = this, anySpot = !!(e._viewer && e._viewer.spot);
    var figs = Array.prototype.filter.call(e.classList.contains("figure") ? [e] : e.querySelectorAll(".figure"), function (f) { return f.offsetParent !== null; });
    figs.forEach(function (f) {
      fitFigure(f);
      var n = applySpot(f, st.sigs, e._logic);
      if (n) anySpot = true;
      if (n && (f._scroll.clientWidth || 600) / f._full.w < 0.6) frameSpot(f);
    });
    var spb = this.sec.querySelector(".spot-btn");
    if (spb) spb.hidden = !anySpot;
    this.stage.classList.toggle("spot-off", !self.spotOn);
  };
  Tour.prototype.backPill = function (view) {
    var p = this.pill;
    if (!this.visited || !view.classList.contains("module")) { p.hidden = true; return; }
    var st = this.steps[this.i];
    p.textContent = "↩ tour: step " + (this.i + 1) + " of " + this.steps.length;
    p.setAttribute("href", "#tour/" + encodeURIComponent(st.id));
    p.hidden = false;
  };
  function clearSpot(root) {
    root.querySelectorAll(".spotting").forEach(function (x) { x.classList.remove("spotting"); });
    root.querySelectorAll(".tour-spot,.tour-near").forEach(function (x) { x.classList.remove("tour-spot", "tour-near"); });
  }
  function applySpot(fig, sigs, logic) { // highlight the step's signals in one figure
    var svg = fig._svg; if (!svg || !sigs || !sigs.length) return 0;
    if (svg.classList.contains("gates") || svg.classList.contains("heat")) return 0;
    var want = {}, insts = {};
    sigs.forEach(function (s) {
      var b = s.replace(/\[[^\]]*\]$/, "");
      want[s] = 1; want[b] = 1; want[b + "_q"] = 1;
      var dot = b.lastIndexOf(".");
      if (dot > 0) insts[b.slice(0, dot)] = 1;
    });
    var hit = 0;
    function on(x, cls) { x.classList.add(cls || "tour-spot"); if (!cls) hit++; }
    svg.querySelectorAll(".node[data-node]").forEach(function (n) {
      var id = n.getAttribute("data-node"), k = id.indexOf(":"), kind = id.slice(0, k), name = id.slice(k + 1);
      if ((kind === "port" || kind === "reg" || kind === "mem") && want[name]) on(n);
      else if (kind === "port" && name.indexOf("g:") === 0) {
        var gp = name.slice(2);
        if (want[gp] || Object.keys(want).some(function (w) { return w.indexOf(gp + "_") === 0; })) on(n);
      } else if (kind === "inst" && insts[name]) on(n);
    });
    svg.querySelectorAll(".node.state[data-state]").forEach(function (n) { if (want[n.getAttribute("data-state")]) on(n); });
    if (svg.classList.contains("fsm")) {
      svg.querySelectorAll(".edge.tr[data-tr]").forEach(function (e) {
        var ps = (e.getAttribute("data-tr") || "").split(">");
        if (ps.length === 2 && want[ps[0]] && want[ps[1]]) on(e);
      });
    }
    var nets = logic && logic.data && logic.data.edgeNets;
    svg.querySelectorAll(".edge[data-e]").forEach(function (e) {
      var src = e.getAttribute("data-src"), ok = src && want[src];
      if (!ok && nets && svg.classList.contains("ops")) {
        (nets[e.getAttribute("data-e")] || []).forEach(function (n) { if (want[n]) ok = true; });
      }
      if (!ok) return;
      on(e);
      (e.getAttribute("data-ends") || "").split(" ").forEach(function (end) {
        var n = end && svg.querySelector('.node[data-node="' + end.replace(/"/g, '\\"') + '"]');
        if (n && !n.classList.contains("tour-spot")) on(n, "tour-near");
      });
    });
    if (hit) svg.classList.add("spotting");
    return hit;
  }
  function frameSpot(fig) { // a wide drawing: open on the highlighted part, readable
    var svg = fig._svg, m = svg.getScreenCTM(); if (!m) return;
    var inv = m.inverse(), box = null;
    svg.querySelectorAll(".tour-spot").forEach(function (n) {
      var r = n.getBoundingClientRect(); if (!r.width && !r.height) return;
      var p = svg.createSVGPoint(); p.x = r.left; p.y = r.top; var a = p.matrixTransform(inv);
      p.x = r.right; p.y = r.bottom; var b = p.matrixTransform(inv);
      var bb = { x0: Math.min(a.x, b.x), y0: Math.min(a.y, b.y), x1: Math.max(a.x, b.x), y1: Math.max(a.y, b.y) };
      box = box ? { x0: Math.min(box.x0, bb.x0), y0: Math.min(box.y0, bb.y0), x1: Math.max(box.x1, bb.x1), y1: Math.max(box.y1, bb.y1) } : bb;
    });
    if (!box) return;
    var cw = fig._scroll.clientWidth || 360, sc = window.innerWidth < 700 ? 0.65 : 0.8, o = fig._full;
    var w = Math.min(o.w, Math.max(box.x1 - box.x0 + 40, cw / 1.4));
    if (cw / w < sc) return; // the highlighted part is too spread out to frame: keep the fit
    var hh = Math.round(Math.min(window.innerHeight * 0.55, (box.y1 - box.y0 + 60) * cw / w + 20, o.h * cw / w + 20));
    fig._scroll.style.height = Math.max(160, hh) + "px";
    var h = Math.max(160, hh) * w / cw;
    setBox(fig, { x: (box.x0 + box.x1) / 2 - w / 2, y: (box.y0 + box.y1) / 2 - h / 2, w: w, h: h });
  }

  // ── standard viewers: what to run, and the files to open ─────────────────────────────
  // A file:// page cannot start a program; the dialog says what to type and links the
  // save files asp doc wrote beside the page's working files.
  function copyText(text, btn) {
    function done(ok) { btn.textContent = ok ? "copied" : "select and copy"; setTimeout(function () { btn.textContent = "copy"; }, 1600); }
    function fallback() {
      var ta = el("textarea"); ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      var ok = false; try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      ta.remove(); done(ok);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(function () { done(true); }, fallback);
    else fallback();
  }
  function cmdRow(box, label, text) {
    var row = el("div", "cmd"), code = el("code", "", text), b = el("button", "", "copy");
    b.type = "button";
    b.addEventListener("click", function () { copyText(text, b); });
    row.appendChild(el("span", "lk", label)); row.appendChild(code); row.appendChild(b);
    box.appendChild(row);
  }
  function fileLink(box, text, href, dl) {
    var a = el("a", "", text); a.setAttribute("href", safeHref(href));
    if (dl) a.setAttribute("download", ""); else a.setAttribute("target", "_blank");
    a.setAttribute("rel", "noopener");
    box.appendChild(a); box.appendChild(document.createTextNode(" "));
  }
  function q(path) { return /[\s"'$`\\]/.test(path) ? "'" + path.replace(/'/g, "'\\''") + "'" : path; }
  function openExport(mod, test) {
    var data = {}; try { data = JSON.parse(document.getElementById("export-data").textContent); } catch (e) { data = {}; }
    var m = data.mods && data.mods[mod];
    var dlg = document.getElementById("export-dlg");
    if (!dlg) { dlg = el("dialog", "export-modal"); dlg.id = "export-dlg"; document.body.appendChild(dlg); }
    dlg.replaceChildren();
    var close = el("button", "x", "×"); close.type = "button"; close.setAttribute("aria-label", "close");
    close.addEventListener("click", function () { dlg.close(); });
    dlg.appendChild(close);
    dlg.appendChild(el("h2", "", "Open " + mod + " in a standard viewer"));
    if (!m) {
      dlg.appendChild(el("p", "", "No exports for this module: write the page with asp doc (not --check)."));
    } else {
      dlg.appendChild(el("p", "meta", "A page opened from a file cannot start a program. Run these from the directory of this page; the files are in " + data.dir + "/."));
      var w = el("section"); w.appendChild(el("h3", "", "Waveforms"));
      if (m.tests && m.vcd) {
        var t = m.tests.filter(function (x) { return x.n === test; })[0] || m.tests[0];
        var sel = el("select"); sel.setAttribute("aria-label", "test");
        m.tests.forEach(function (x) { var o = el("option", "", x.n); o.value = x.n; if (x === t) o.selected = true; sel.appendChild(o); });
        sel.addEventListener("change", function () { openExport(mod, sel.value); });
        w.appendChild(sel);
        cmdRow(w, "Surfer", "surfer " + q(m.vcd) + " --command-file " + q(t.base + ".sucl"));
        cmdRow(w, "GTKWave", "gtkwave " + q(m.vcd) + " " + q(t.base + ".gtkw"));
        var files = el("p", "files");
        fileLink(files, ".sucl", t.base + ".sucl", true); fileLink(files, ".surf.ron", t.base + ".surf.ron", true); fileLink(files, ".gtkw", t.base + ".gtkw", true);
        w.appendChild(files);
        if (t.marks && t.marks.length) {
          var ul = el("ul", "marks");
          t.marks.forEach(function (mk, i) { ul.appendChild(el("li", "", String.fromCharCode(65 + i) + ": " + mk[0] + " (cycle " + mk[1] + ")")); });
          w.appendChild(el("p", "meta", "Markers in the GTKWave file:")); w.appendChild(ul);
        }
        w.appendChild(el("p", "meta", "The .surf.ron state file follows one Surfer release's format; the .sucl command file is the stable hand-off."));
      } else {
        w.appendChild(el("p", "", "No trace on this page. Generate it with traces to get the save files:"));
        cmdRow(w, "", "asp doc --waves");
      }
      dlg.appendChild(w);
      var n = el("section"); n.appendChild(el("h3", "", "Netlist and schematic"));
      cmdRow(n, "netlistsvg", "netlistsvg " + q(m.json) + " -o " + q(mod + ".svg"));
      cmdRow(n, "yosys", "yosys -p " + q("read_json " + m.json + "; show " + mod));
      var nf = el("p", "files");
      fileLink(nf, "yosys JSON", m.json, true);
      fileLink(nf, "netlistsvg drawing (only where site.json names netlistsvg)", m.svg, false);
      n.appendChild(nf);
      dlg.appendChild(n);
    }
    if (typeof dlg.showModal === "function") { if (!dlg.open) dlg.showModal(); } else dlg.setAttribute("open", "");
  }
  function initExport() {
    document.addEventListener("click", function (ev) {
      var b = ev.target.closest && ev.target.closest("[data-export]");
      if (!b) return;
      var mod = b.getAttribute("data-export"); if (!mod) return;
      var test = null;
      if (TOUR && document.body.classList.contains("on-tour")) {
        var st = TOUR.steps[TOUR.i], wv = document.querySelector("#m-" + CSS.escape(mod) + " .wv, .tour-stage .wv");
        if (st && st.t !== undefined && wv && wv._viewer && wv._viewer.data.tests[st.t]) test = wv._viewer.data.tests[st.t].name;
      }
      openExport(mod, test);
    });
  }
  function initNav() {
    var b = document.getElementById("nav-btn"), side = document.getElementById("side");
    if (!b || !side) return;
    b.addEventListener("click", function () {
      var open = !side.classList.contains("open");
      side.classList.toggle("open", open); b.setAttribute("aria-expanded", String(open));
    });
  }
  function initFsmJump() {
    function findViewer(svg) {
      var sec = svg.closest(".view.module");
      if (!sec && TOUR && TOUR.home) sec = TOUR.home;
      var wv = sec ? q1(sec, ".wv") : null;
      return wv && wv._viewer ? wv._viewer : null;
    }
    function jumpMatch(v, sigIdx, pred) {
      var sig = v.data.sigs[sigIdx], hits = [];
      v.test.segs.forEach(function (seg) {
        for (var k = seg[0]; k < seg[1]; k++) {
          if (pred(v, sigIdx, sig, k)) hits.push(k);
        }
      });
      if (!hits.length) return false;
      var cur = v.cursor === null ? -1 : v.cursor;
      var nxt = hits.find(function (k) { return k > cur; });
      v.setCursor(nxt !== undefined ? nxt : hits[0]);
      return true;
    }
    function showFsmMsg(svg, v, msg) {
      if (v && v.read) v.read.textContent = msg;
      var fig = svg.closest(".figure");
      if (!fig) return;
      var box = fig.querySelector(".fsm-msg");
      if (!box) { box = document.createElement("div"); box.className = "fsm-msg noprint"; fig.appendChild(box); }
      box.textContent = msg;
    }
    function partial(v) { // why the trace may not show everything the test did, or ""
      if (v.test.gaps && v.test.gaps.length > 0) return "trace has elided gaps";
      return v.el.hasAttribute("data-truncated") ? "the trace's end is not shown" : "";
    }
    function clearFsmMsg(svg) {
      var fig = svg.closest(".figure"), box = fig && fig.querySelector(".fsm-msg");
      if (box) box.remove();
    }
    document.addEventListener("click", function (ev) {
      var t = ev.target;
      var svg = t.closest("svg.fsm[data-reg]");
      if (!svg) return;
      var v = findViewer(svg);
      if (!v || !v.data.bind || !v.data.bind.fsm) return;
      var reg = svg.getAttribute("data-reg"), sigIdx = v.data.bind.fsm[reg];
      if (sigIdx === undefined) return;
      var st = t.closest(".node.state[data-state]");
      if (st) {
        var want = st.getAttribute("data-state");
        var ok = jumpMatch(v, sigIdx, function (vw, i, s, k) {
          return fmtVal(vw.val(i, k), s) === want && (!vw.kept(k - 1) || fmtVal(vw.val(i, k - 1), s) !== want);
        });
        if (!ok) {
          ok = jumpMatch(v, sigIdx, function (vw, i, s, k) { return fmtVal(vw.val(i, k), s) === want; });
        }
        if (ok) clearFsmMsg(svg);
        else {
          showFsmMsg(svg, v, partial(v)
            ? "State " + want + " is not in the kept windows of test " + v.test.name + " (" + partial(v) + ")."
            : "State " + want + " does not occur in test " + v.test.name + ".");
        }
        ev.preventDefault();
        return;
      }
      var tr = t.closest(".edge.tr[data-tr]");
      if (tr) {
        var parts = (tr.getAttribute("data-tr") || "").split(">");
        if (parts.length !== 2) return;
        var src = parts[0], dst = parts[1];
        var ok2 = jumpMatch(v, sigIdx, function (vw, i, s, k) {
          return vw.kept(k + 1) && fmtVal(vw.val(i, k), s) === src && fmtVal(vw.val(i, k + 1), s) === dst;
        });
        if (ok2) clearFsmMsg(svg);
        else {
          showFsmMsg(svg, v, partial(v)
            ? "Transition " + src + " → " + dst + " is not in the kept windows of test " + v.test.name + " (" + partial(v) + ")."
            : "Transition " + src + " → " + dst + " does not occur in test " + v.test.name + ".");
        }
        ev.preventDefault();
      }
    });
  }
  function initNetFocus() {
    function clearFocus(svg) {
      svg.classList.remove("net-focus");
      svg.querySelectorAll(".focused").forEach(function (e) { e.classList.remove("focused"); });
    }
    document.addEventListener("click", function (ev) {
      var t = ev.target;
      var svg = t.closest("svg.blk:not(.fsm):not(.logic):not(.heat)");
      if (!svg) return;
      var edge = t.closest(".edge[data-e]");
      if (!edge) {
        if (!t.closest(".node")) clearFocus(svg);
        return;
      }
      if (!ev.shiftKey) return;
      var already = edge.classList.contains("focused");
      clearFocus(svg);
      if (already) return;
      svg.classList.remove("focus");
      svg.querySelectorAll(".hl").forEach(function (e) { e.classList.remove("hl"); });
      svg.classList.add("net-focus");
      var eid = edge.getAttribute("data-e");
      var sameEdges = svg.querySelectorAll('.edge[data-e="' + eid.replace(/"/g, '\\"') + '"]');
      sameEdges.forEach(function (e) {
        e.classList.add("focused");
        (e.getAttribute("data-ends") || "").split(/\s+/).filter(Boolean).forEach(function (end) {
          var n = svg.querySelector('.node[data-node="' + end.replace(/"/g, '\\"') + '"]');
          if (n) n.classList.add("focused");
        });
      });
      ev.preventDefault();
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") document.querySelectorAll("svg.blk.net-focus").forEach(clearFocus);
    });
  }
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".figure").forEach(initFigure);
    document.querySelectorAll(".lviews").forEach(function (el) {
      try { el._logic = new LogicView(el); } catch (e) { el.classList.add("lv-failed"); }
    });
    document.querySelectorAll(".wv").forEach(function (el) {
      try { el._viewer = new Viewer(el); } catch (e) { el.classList.add("wv-failed"); }
    });
    var ts = document.getElementById("tour");
    if (ts && document.getElementById("tour-data")) {
      try { TOUR = new Tour(ts); } catch (e) { TOUR = null; ts.classList.add("tour-failed"); }
    }
    initSearch();
    initCards();
    initExport();
    initNav();
    initFsmJump();
    initNetFocus();
    show(location.hash);
    var btn = document.getElementById("theme");
    if (btn) btn.addEventListener("click", function () {
      var dark = root.getAttribute("data-theme") === "dark" ||
        (!root.getAttribute("data-theme") && window.matchMedia("(prefers-color-scheme: dark)").matches);
      var next = dark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("asp-doc-theme", next); } catch (e) { }
    });
  });
})();
