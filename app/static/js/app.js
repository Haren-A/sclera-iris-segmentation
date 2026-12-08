/* Sclera & Iris Segmentation - frontend (plain JS, no build step, no external requests). */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const CLASS = { 1: { name: "Sclera", rgb: [230, 159, 0], css: "var(--sclera)" }, 2: { name: "Iris", rgb: [0, 114, 178], css: "var(--iris)" } };
  const MAX_BYTES = 10 * 1024 * 1024;
  const state = { result: null, view: "overlay", opacity: 0.55, show: { 1: true, 2: true }, imgs: {}, layers: {}, gtLayers: {}, file: null, sampleId: null, busy: false, health: null, info: null };

  // ------------------------------------------------------------------ utilities
  const pct = (v, d = 1) => (v == null || isNaN(v) ? "–" : (100 * v).toFixed(d) + "%");
  const num = (v, d = 3) => (v == null || isNaN(v) ? "–" : Number(v).toFixed(d));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function toast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 2600); }
  function loadImage(src) { return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; }); }
  function download(href, name) { const a = document.createElement("a"); a.href = href; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
  function fmtBytes(b) { return b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB"; }
  function baseName() { return (state.result && state.result.filename ? state.result.filename : "eye").replace(/\.[^.]+$/, ""); }

  // ------------------------------------------------------------------ theme
  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("theme", t); } catch (e) {}
    $("#themeBtn").setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
    if (location.hash.startsWith("#/results") && state.info) renderResultsPage(state.info);
  }
  $("#themeBtn").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  setTheme(document.documentElement.dataset.theme);

  // ------------------------------------------------------------------ router
  function route() {
    const r = (location.hash.match(/^#\/(\w+)/) || [, "segment"])[1];
    const page = ["segment", "results"].includes(r) ? r : "segment";
    $$(".page").forEach((p) => (p.hidden = p.dataset.page !== page));
    $$(".nav a").forEach((a) => (a.dataset.route === page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
    document.title = { segment: "Segment", results: "Model and results" }[page] + " · Sclera & Iris Segmentation";
    if (page === "results") loadModelInfo();
    if (page === "segment" && state.result) requestAnimationFrame(draw);
  }
  window.addEventListener("hashchange", () => { route(); $("#main").focus({ preventScroll: true }); window.scrollTo(0, 0); });

  // ------------------------------------------------------------------ health + samples
  async function loadHealth() {
    const chip = $("#deviceChip");
    try {
      const h = await (await fetch("/api/health")).json();
      state.health = h;
      chip.classList.add(h.device === "cuda" ? "chip--ok" : "chip--cpu");
      $("#deviceText").textContent = h.device === "cuda" ? h.device_name.replace("NVIDIA GeForce ", "") : "CPU mode";
      chip.title = `Inference on ${h.device_name} · ${h.model}`;
      $("#footModel").textContent = `${h.model} · ${h.device === "cuda" ? "GPU" : "CPU"}`;
    } catch (e) {
      chip.classList.add("chip--down"); $("#deviceText").textContent = "Server offline";
    }
  }
  async function loadSamples() {
    const row = $("#samples");
    try {
      const list = await (await fetch("/api/samples")).json();
      row.innerHTML = "";
      heroShowcase(list.slice(0, 3));
      list.forEach((s, i) => {
        const b = document.createElement("button");
        b.type = "button"; b.className = "thumb"; b.setAttribute("role", "listitem");
        b.setAttribute("aria-label", `Use test image ${s.stem}`);
        b.innerHTML = `<img src="${s.thumb}" alt="" loading="lazy" width="240" height="160"><span class="thumb__label">${esc(s.stem.split("_")[0])}</span>`;
        b.addEventListener("click", () => useSample(s));
        row.appendChild(b);
      });
    } catch (e) { row.innerHTML = `<p class="muted small">Samples are unavailable.</p>`; }
  }
  // ------------------------------------------------------------------ hero: live predictions on test images
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  async function heroShowcase(samples) {
    const cv = $("#heroCanvas"); if (!cv || !samples.length) return;
    const ctx = cv.getContext("2d"); cv.width = 900; cv.height = 600;
    const shots = [], times = [];
    for (const s of samples) {
      try {
        const blob = await (await fetch(s.image)).blob();
        const fd = new FormData(); fd.append("file", new File([blob], s.stem + ".jpg", { type: "image/jpeg" }));
        const r = await (await fetch("/api/segment", { method: "POST", body: fd })).json();
        if (!r.images) continue;
        const [orig, over, mask] = await Promise.all([loadImage(r.images.original), loadImage(r.images.overlay), loadImage(r.images.mask)]);
        shots.push({ orig, over, box: eyeBox(mask), stem: s.stem, ms: r.inference_ms });
        times.push(r.inference_ms);
        if (shots.length === 1) play(0);
        const ts = times.slice().sort((a, b) => a - b); $("#hsSpeed").textContent = Math.round(ts[Math.floor(ts.length / 2)]) + " ms";
      } catch (e) { /* the showcase is decorative; failures are silent */ }
    }
    if (times.length) { const t = times.slice().sort((a, b) => a - b)[Math.floor(times.length / 2)]; $("#hsSpeed").textContent = Math.round(t) + " ms"; }
    if (shots.length > 1 && !reduceMotion) { let k = 0; setInterval(() => { if (!document.hidden && !$("#page-segment").hidden) play(k = (k + 1) % shots.length); }, 5200); }

    function eyeBox(mask) {  // bounding box of the predicted eye, widened to a 3:2 window
      const c = document.createElement("canvas"); c.width = mask.width; c.height = mask.height;
      const x = c.getContext("2d"); x.drawImage(mask, 0, 0); const d = x.getImageData(0, 0, c.width, c.height).data;
      let x0 = c.width, y0 = c.height, x1 = 0, y1 = 0;
      for (let y = 0; y < c.height; y += 2) for (let xx = 0; xx < c.width; xx += 2) if (d[(y * c.width + xx) * 4 + 3] > 0) { x0 = Math.min(x0, xx); x1 = Math.max(x1, xx); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
      if (x1 <= x0) return [0, 0, c.width, c.height];
      let w = (x1 - x0) * 3.0, h = w / 1.5; const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      w = Math.min(w, c.width); h = Math.min(w / 1.5, c.height); w = h * 1.5;
      return [Math.max(0, Math.min(cx - w / 2, c.width - w)), Math.max(0, Math.min(cy - h / 2, c.height - h)), w, h];
    }
    function play(i) {
      const s = shots[i], [bx, by, bw, bh] = s.box, W = cv.width, H = cv.height, t0 = performance.now(), dur = reduceMotion ? 0 : 1400;
      $("#heroTag").textContent = `Live prediction · ${s.stem} · ${Math.round(s.ms)} ms`;
      const frame = (now) => {
        const p = dur ? Math.min(1, (now - t0) / dur) : 1, e = 1 - Math.pow(1 - p, 3), x = W * e;
        ctx.drawImage(s.orig, bx, by, bw, bh, 0, 0, W, H);
        ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x, H); ctx.clip(); ctx.drawImage(s.over, bx, by, bw, bh, 0, 0, W, H); ctx.restore();
        if (p < 1) {
          const g = ctx.createLinearGradient(x - 60, 0, x + 2, 0); g.addColorStop(0, "rgba(47,179,164,0)"); g.addColorStop(1, "rgba(47,179,164,0.55)");
          ctx.fillStyle = g; ctx.fillRect(x - 60, 0, 62, H); ctx.fillStyle = "rgba(255,255,255,0.95)"; ctx.fillRect(x - 1, 0, 2, H);
          requestAnimationFrame(frame);
        }
      };
      requestAnimationFrame(frame);
    }
  }
  function fillHeroStats(info) {
    const abl = (info.ablation || []).filter((r) => r.postprocessing === "without"), best = info.best_model || {};
    const row = abl.find((r) => r.config === best.config);
    if (row) $("#hsMiou").textContent = Number(row.miou_fg_mean).toFixed(3);
    if (info.splits) { $("#hsTest").textContent = info.splits.test.images.toLocaleString(); $("#hsTrain").textContent = info.splits.train.images.toLocaleString(); }
  }
  $("#ctaAnalyse").addEventListener("click", (e) => { e.preventDefault(); $("#uploadCard").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" }); });

  async function useSample(s) {
    try {
      const blob = await (await fetch(s.image)).blob();
      handleFile(new File([blob], s.stem + ".jpg", { type: "image/jpeg" }), s.id);
    } catch (e) { showError({ message: "The sample could not be loaded.", hint: "Check that the server is running." }); }
  }

  // ------------------------------------------------------------------ upload interactions
  const drop = $("#drop"), input = $("#fileInput");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { if (input.files[0]) handleFile(input.files[0]); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) handleFile(f); });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => { e.preventDefault(); if (!$("#page-segment").hidden && e.dataTransfer.files[0] && !drop.contains(e.target)) handleFile(e.dataTransfer.files[0]); });
  document.addEventListener("paste", (e) => {
    if ($("#page-segment").hidden) return;
    const item = Array.from(e.clipboardData ? e.clipboardData.items : []).find((i) => i.type.startsWith("image/"));
    if (item) { const f = item.getAsFile(); handleFile(new File([f], "pasted-image." + (f.type.split("/")[1] || "png"), { type: f.type })); }
  });
  $("#newBtn").addEventListener("click", resetToEmpty);
  $("#retryBtn").addEventListener("click", () => { resetToEmpty(); input.click(); });
  $("#ppToggle").addEventListener("change", () => { if (state.file && !state.busy) handleFile(state.file, state.sampleId); });

  function resetToEmpty() {
    state.result = null; state.file = null; state.sampleId = null;
    $("#modelComparison").innerHTML = ""; $("#comparisonStatus").textContent = "";
    $("#uploadCard").hidden = false; $("#fileBar").hidden = true; $("#results").hidden = true; $("#errorCard").hidden = true; $("#warnings").hidden = true; $(".hero").hidden = false;
    drop.focus();
  }

  function showError(d) {
    $("#errorTitle").textContent = d.title || "That image could not be processed";
    $("#errorMsg").textContent = d.message || "Something went wrong.";
    $("#errorHint").textContent = d.hint || "";
    $("#errorCard").hidden = false; $("#results").hidden = true; $("#warnings").hidden = true; $("#progress").hidden = true;
    $("#errorCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  let stepTimer = null;
  function setBusy(on) {
    state.busy = on;
    $("#progress").hidden = !on; $("#newBtn").disabled = on; $("#ppToggle").disabled = on;
    clearInterval(stepTimer);
    if (on) {
      const steps = ["Uploading…", "Removing glare and enhancing contrast…", "Running the segmentation model…", "Measuring regions…"];
      let i = 0; $("#progressText").textContent = steps[0];
      stepTimer = setInterval(() => { i = Math.min(i + 1, steps.length - 1); $("#progressText").textContent = steps[i]; }, 450);
    }
    $("#stageSkeleton").hidden = !on;
    $("#stageInner").style.visibility = on ? "hidden" : "visible";
    $$(".side .card").forEach((c) => c.classList.toggle("is-loading", on));
    if (on) skeletonSide();
  }
  function skeletonSide() {
    $("#regions").innerHTML = `<div class="sk-line skeleton" style="width:70%"></div><div class="sk-line skeleton"></div><div class="sk-line skeleton" style="width:60%"></div><div class="sk-line skeleton"></div>`;
    $("#gauge").innerHTML = `<div class="skeleton" style="width:220px;height:120px;border-radius:120px 120px 12px 12px"></div>`;
    $("#rednessNote").textContent = ""; $("#labVals").innerHTML = ""; $("#runInfo").innerHTML = `<div class="sk-line skeleton"></div><div class="sk-line skeleton" style="width:80%"></div>`;
    $("#cropBox").innerHTML = `<div class="skeleton" style="width:100%;height:140px"></div>`;
    $("#gtBox").hidden = true;
  }

  async function handleFile(file, sampleId) {
    if (state.busy) return;
    $("#modelComparison").innerHTML = ""; $("#comparisonStatus").textContent = "";
    $("#errorCard").hidden = true; $("#warnings").hidden = true;
    if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|bmp)$/i.test(file.name)) {
      return showError({ message: `"${file.name}" is not an image file.`, hint: "Supported formats: JPG, PNG, WebP, BMP." });
    }
    if (file.size > MAX_BYTES) return showError({ message: `The file is ${fmtBytes(file.size)}; the limit is 10 MB.`, hint: "Export a smaller JPG or crop the photo." });
    state.file = file; state.sampleId = sampleId || null;
    $("#uploadCard").hidden = true; $("#fileBar").hidden = false; $("#results").hidden = false; $(".hero").hidden = true;
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
    $("#fileName").textContent = file.name; $("#fileInfo").textContent = fmtBytes(file.size) + (sampleId ? " · test-set sample with ground truth" : "");
    const thumbUrl = URL.createObjectURL(file); $("#fileThumb").src = thumbUrl;
    setBusy(true);
    const fd = new FormData(); fd.append("file", file); fd.append("postprocess", $("#ppToggle").checked ? "true" : "false");
    if (sampleId) fd.append("sample_id", sampleId);
    try {
      const r = await fetch("/api/segment", { method: "POST", body: fd });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) { setBusy(false); return showError(data.detail && typeof data.detail === "object" ? data.detail : { message: `Server error (${r.status}).` }); }
      await showResult(data);
      setBusy(false);
      requestAnimationFrame(draw);
    } catch (e) {
      setBusy(false);
      showError({ title: "Could not reach the server", message: "The request failed before a result came back.", hint: "Is python app/server.py still running?" });
    } finally {
      URL.revokeObjectURL(thumbUrl);
    }
  }

  $("#compareModelBtn").addEventListener("click", async () => {
    if (!state.file || !state.result || state.busy) return;
    const button = $("#compareModelBtn"), status = $("#comparisonStatus");
    const original = state.result, file = state.file;
    button.disabled = true; status.textContent = "Loading comparison checkpoint and running inference...";
    const fd = new FormData(); fd.append("file", file); fd.append("comparison_config", $("#comparisonModel").value);
    fd.append("postprocess", original.postprocessing ? "true" : "false");
    if (state.sampleId) fd.append("sample_id", state.sampleId);
    try {
      const response = await fetch("/api/segment", { method: "POST", body: fd });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail?.message || "Comparison failed.");
      if (state.file !== file || state.result !== original) return;
      $("#modelComparison").innerHTML = [original, result].map((r) => `<figure><img src="${r.images.overlay}" alt="${esc(r.model)} overlay"><figcaption>${esc(r.model)}<br>${num(r.inference_ms, 1)} ms${r.ground_truth_iou ? ` | foreground IoU ${num(r.ground_truth_iou.miou_fg)}` : ""}</figcaption></figure>`).join("");
      status.textContent = "Same image and post-processing setting. Single-request timings vary; labelled samples include IoU.";
    } catch (error) { status.textContent = error.message; }
    finally { button.disabled = false; }
  });

  // ------------------------------------------------------------------ result rendering
  function splitLayers(img, w, h) {
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const x = c.getContext("2d"); x.drawImage(img, 0, 0, w, h);
    const src = x.getImageData(0, 0, w, h).data;
    const out = {};
    [1, 2].forEach((k) => {
      const lc = document.createElement("canvas"); lc.width = w; lc.height = h;
      const lx = lc.getContext("2d"); const d = lx.createImageData(w, h); const [R, G, B] = CLASS[k].rgb;
      for (let i = 0; i < src.length; i += 4) {
        if (src[i + 3] > 127 && Math.abs(src[i] - R) < 24 && Math.abs(src[i + 1] - G) < 24 && Math.abs(src[i + 2] - B) < 24) {
          d.data[i] = R; d.data[i + 1] = G; d.data[i + 2] = B; d.data[i + 3] = 255;
        }
      }
      lx.putImageData(d, 0, 0); out[k] = lc;
    });
    return out;
  }

  async function showResult(res) {
    state.result = res;
    const st = $("#stage"); st.classList.remove("reveal"); void st.offsetWidth; if (!reduceMotion) st.classList.add("reveal");
    const im = res.images, w = res.size.display_width, h = res.size.display_height;
    const keys = ["original", "preprocessed", "glare", "mask", "overlay"].concat(["ground_truth", "error", "measurement"].filter((k) => im[k]));
    const loaded = await Promise.all(keys.map((k) => loadImage(im[k])));
    state.imgs = {}; keys.forEach((k, i) => (state.imgs[k] = loaded[i]));
    state.layers = splitLayers(state.imgs.mask, w, h);
    state.gtLayers = im.ground_truth ? splitLayers(state.imgs.ground_truth, w, h) : {};
    $("#gtTab").hidden = !im.ground_truth;
    $("#errorTab").hidden = !im.error;
    $("#measurementTab").hidden = !im.measurement;
    if (["error", "measurement"].includes(state.view) && !im[state.view]) state.view = "overlay";
    if (!im.ground_truth && state.view === "gt") state.view = "overlay";
    ["mainCanvas", "cmpBase", "cmpTop"].forEach((id) => { const c = document.getElementById(id); c.width = w; c.height = h; });
    $("#mainCanvas").setAttribute("aria-label", `Segmentation of ${res.filename}: sclera ${pct(res.area_fraction.sclera)} and iris ${pct(res.area_fraction.iris)} of the image`);
    renderMetrics(res);
    // warnings
    const wbox = $("#warnings");
    if (res.warnings && res.warnings.length) { wbox.innerHTML = res.warnings.map((t) => `<p>${esc(t)}</p>`).join(""); wbox.hidden = false; } else wbox.hidden = true;
  }

  function composite(ctx, w, h, layers, alpha, base) {
    ctx.clearRect(0, 0, w, h);
    if (base) ctx.drawImage(base, 0, 0, w, h); else { ctx.fillStyle = "#0b0e12"; ctx.fillRect(0, 0, w, h); }
    ctx.globalAlpha = alpha;
    [1, 2].forEach((k) => { if (state.show[k] && layers[k]) ctx.drawImage(layers[k], 0, 0); });
    ctx.globalAlpha = 1;
  }

  const CAPTIONS = {
    original: "The uploaded photo (resized for display).",
    preprocessed: "Glare removal and CLAHE preview.",
    glare: "Detected glare (red), excluded from colour measurements. Inpainting is used by preprocessed models only.",
    error: "Magenta marks every pixel where the prediction differs from the sample annotation. Annotation errors are possible.",
    measurement: "Orange marks the sclera pixels used for colour analysis; padding and detected glare are excluded.",
    mask: "Predicted class map. Orange = sclera, blue = iris, dark = background (skin, eyelids, lashes, eyebrow and pupil).",
    overlay: "Prediction blended over the original photo. Use the opacity slider and the legend to change it.",
    compare: "Drag the handle (or use the arrow keys) to compare the original photo with the overlay.",
    gt: "Ground-truth annotation from the UBIPr dataset for this test image, blended over the photo.",
  };

  function draw() {
    if (!state.result) return;
    const w = state.result.size.display_width, h = state.result.size.display_height;
    const v = state.view, main = $("#mainCanvas"), ctx = main.getContext("2d");
    const isCmp = v === "compare";
    main.hidden = isCmp; $("#compare").hidden = !isCmp;
    $("#opacityWrap").style.visibility = ["overlay", "compare", "gt"].includes(v) ? "visible" : "hidden";
    $(".legend").style.visibility = ["original", "preprocessed", "glare", "error", "measurement"].includes(v) ? "hidden" : "visible";
    $$("#viewTabs button").forEach((b) => { const on = b.dataset.view === v; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; });
    const tabs = $("#viewTabs"), sel = $("#viewTabs button[aria-selected=true]");
    if (sel) {  // keep the active tab visible when the tab strip scrolls (phone width)
      const l = sel.offsetLeft - tabs.offsetLeft, r = l + sel.offsetWidth;
      if (l < tabs.scrollLeft) tabs.scrollLeft = l - 8;
      else if (r > tabs.scrollLeft + tabs.clientWidth) tabs.scrollLeft = r - tabs.clientWidth + 8;
    }
    $("#viewCaption").textContent = CAPTIONS[v];
    if (v === "preprocessed") $("#viewCaption").textContent += state.result.preprocessed_for_model
      ? " This model uses the enhanced input." : " Preview only: this model uses original colours after resizing and normalisation.";
    if (v === "original") { ctx.clearRect(0, 0, w, h); ctx.drawImage(state.imgs.original, 0, 0, w, h); }
    else if (v === "preprocessed") { ctx.clearRect(0, 0, w, h); ctx.drawImage(state.imgs.preprocessed, 0, 0, w, h); }
    else if (v === "glare") { ctx.clearRect(0, 0, w, h); ctx.drawImage(state.imgs.glare, 0, 0, w, h); }
    else if (v === "mask") composite(ctx, w, h, state.layers, 1, null);
    else if (v === "overlay") composite(ctx, w, h, state.layers, state.opacity, state.imgs.original);
    else if (v === "gt") composite(ctx, w, h, state.gtLayers, state.opacity, state.imgs.original);
    else if (["error", "measurement"].includes(v)) {
      ctx.clearRect(0, 0, w, h); ctx.drawImage(state.imgs.original, 0, 0, w, h);
      ctx.globalAlpha = 0.7; ctx.drawImage(state.imgs[v], 0, 0, w, h); ctx.globalAlpha = 1;
    }
    else if (isCmp) {
      $("#cmpBase").getContext("2d").drawImage(state.imgs.original, 0, 0, w, h);
      composite($("#cmpTop").getContext("2d"), w, h, state.layers, state.opacity, state.imgs.original);
      setCompare($("#cmpRange").value);
    }
  }

  $("#viewTabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-view]"); if (!b) return; state.view = b.dataset.view; draw(); });
  $("#viewTabs").addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    const tabs = $$("#viewTabs button").filter((b) => !b.hidden); let i = tabs.findIndex((b) => b.dataset.view === state.view);
    i = e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : (i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    state.view = tabs[i].dataset.view; draw(); tabs[i].focus(); e.preventDefault();
  });
  $("#opacity").addEventListener("input", (e) => { state.opacity = e.target.value / 100; $("#opacityOut").textContent = e.target.value + "%"; draw(); });
  $$(".legend__item[data-cls]").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.cls; state.show[k] = !state.show[k]; b.setAttribute("aria-pressed", state.show[k]); draw();
  }));
  function setCompare(v) { $("#cmpTopWrap").style.clipPath = `inset(0 0 0 ${v}%)`; $("#cmpHandle").style.left = v + "%"; }
  $("#cmpRange").addEventListener("input", (e) => setCompare(e.target.value));

  // ------------------------------------------------------------------ metric cards
  function renderMetrics(r) {
    const conf = r.confidence, area = r.area_fraction;
    $("#regions").innerHTML = [1, 2].map((k) => {
      const key = k === 1 ? "sclera" : "iris", c = conf[key];
      return `<div class="region"><span class="region__name"><span class="sw sw--${key}"></span>${CLASS[k].name}</span><span></span>
        <span class="region__val">${pct(area[key], 2)}</span>
        <div class="region__bar"><span style="width:9ch">Confidence</span><div class="bar" role="meter" aria-label="${CLASS[k].name} mean confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${c == null ? 0 : Math.round(100 * c)}"><span style="width:${c == null ? 0 : 100 * c}%;background:${CLASS[k].css}"></span></div><span style="width:5ch;text-align:right">${c == null ? "–" : pct(c, 0)}</span></div></div>`;
    }).join("");
    const g = r.ground_truth_iou, gb = $("#gtBox");
    if (g) {
      gb.hidden = false;
      gb.innerHTML = `<strong>Agreement with ground truth</strong><dl class="kv"><dt>Sclera IoU</dt><dd>${num(g.sclera)}</dd><dt>Iris IoU</dt><dd>${num(g.iris)}</dd><dt>Mean IoU (sclera, iris)</dt><dd>${num(g.miou_fg)}</dd><dt>Sclera Dice</dt><dd>${num(r.ground_truth_dice.sclera)}</dd><dt>Iris Dice</dt><dd>${num(r.ground_truth_dice.iris)}</dd></dl>`;
    } else gb.hidden = true;
    renderGauge(r.redness, r.redness_reference);
    $("#labVals").innerHTML = `<dt>LAB a* (red–green)</dt><dd>${num(r.redness.a_star, 2)}</dd><dt>LAB b* (yellow–blue)</dt><dd>${num(r.redness.b_star, 2)}</dd><dt>Sclera pixels measured</dt><dd>${r.redness.sclera_pixels_used.toLocaleString()}</dd><dt>Glare pixels excluded</dt><dd>${r.redness.glare_pixels_excluded.toLocaleString()}</dd>`;
    const cb = $("#cropBox"), dl = $("#dlCrop");
    $("#labVals").insertAdjacentHTML("beforeend", `<dt>Sclera glare excluded</dt><dd>${pct(r.redness.glare_fraction, 1)}</dd>`);
    if (r.images.iris_crop) { cb.innerHTML = `<img src="${r.images.iris_crop}" alt="Iris crop with non-iris pixels blacked out">`; dl.disabled = false; }
    else { cb.innerHTML = `<span class="muted small" style="color:#aaa">No iris was found</span>`; dl.disabled = true; }
    $("#runInfo").innerHTML = `<dt>Inference</dt><dd>${r.inference_ms.toFixed(1)} ms</dd><dt>Total request</dt><dd>${r.total_ms.toFixed(0)} ms</dd>
      <dt>Device</dt><dd>${esc(r.device === "cuda" ? r.device_name.replace("NVIDIA GeForce ", "") : "CPU")}</dd><dt>Model</dt><dd>${esc(r.model)}</dd>
      <dt>Post-processing</dt><dd>${r.postprocessing ? "On" : "Off"}</dd><dt>Image</dt><dd>${r.size.width} × ${r.size.height}</dd>`;
  }

  function renderGauge(red, ref) {
    const v = red.sri, box = $("#gauge"), note = $("#rednessNote");
    if (v == null || isNaN(v)) { box.innerHTML = `<div class="empty-note">Colour measurement unavailable.</div>`; note.textContent = (red.invalid_reasons || []).join(" "); return; }
    let lo = 0.30, hi = 0.45, b0 = null, b1 = null, rank = null;
    if (ref) {
      const p = ref.sri_percentiles, span = p.p95 - p.p5;
      lo = p.p5 - 0.35 * span; hi = p.p95 + 0.35 * span; b0 = p.p25; b1 = p.p75;
      const arr = ref.sri_sorted_sample; rank = arr.filter((x) => x < v).length / arr.length;
    }
    const cx = 130, cy = 124, R = 100, t = (x) => Math.PI * (1 - Math.min(1, Math.max(0, (x - lo) / (hi - lo))));
    const pt = (a, r = R) => [cx + r * Math.cos(a), cy - r * Math.sin(a)];
    const arc = (a0, a1) => { const [x0, y0] = pt(a0), [x1, y1] = pt(a1); return `M${x0.toFixed(1)} ${y0.toFixed(1)} A${R} ${R} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`; };
    const [nx, ny] = pt(t(v), R - 16);
    box.innerHTML = `<svg viewBox="0 0 260 178" role="img" aria-label="Sclera redness index ${num(v)}">
      <path d="${arc(Math.PI, 0)}" class="g-track" stroke-width="16" fill="none" stroke-linecap="round"/>
      ${b0 != null ? `<path d="${arc(t(b0), t(b1))}" class="g-band" stroke-width="16" fill="none"/>` : ""}
      <line x1="${cx}" y1="${cy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" class="g-needle" stroke-width="3" stroke-linecap="round"/>
      <circle cx="${cx}" cy="${cy}" r="6" class="g-hub"/>
      <text x="${cx - R}" y="${cy + 22}" text-anchor="middle" class="g-lab">less red</text>
      <text x="${cx + R}" y="${cy + 22}" text-anchor="middle" class="g-lab">more red</text>
      <text x="${cx}" y="${cy + 46}" text-anchor="middle" class="g-val">${num(v)}</text></svg>`;
    note.innerHTML = rank != null
      ? `The measured pixels have a higher mean R / (R+G+B) than <strong>${Math.round(100 * rank)}%</strong> of the ${ref.n_images.toLocaleString()} UBIPr reference measurements; the shaded band is their middle half. This is not a redness severity scale. Inspect the measured sclera: an incorrect mask gives an incorrect reading.`
      : `Mean share of red in the predicted sclera pixels, R / (R+G+B); 0.333 represents equal RGB channels. This is not a redness severity scale. An incorrect mask gives an incorrect reading.`;
  }

  // downloads
  $("#dlMask").addEventListener("click", () => state.result && download(state.result.images.mask, baseName() + "_mask.png"));
  $("#dlOverlay").addEventListener("click", () => {
    if (!state.result) return; const w = state.result.size.display_width, h = state.result.size.display_height;
    const c = document.createElement("canvas"); c.width = w; c.height = h; composite(c.getContext("2d"), w, h, state.layers, state.opacity, state.imgs.original);
    download(c.toDataURL("image/png"), baseName() + "_overlay.png");
  });
  $("#dlCrop").addEventListener("click", () => state.result && state.result.images.iris_crop && download(state.result.images.iris_crop, baseName() + "_iris.png"));
  $("#dlJson").addEventListener("click", () => {
    if (!state.result) return; const r = Object.assign({}, state.result); delete r.images; delete r.redness_reference;
    download(URL.createObjectURL(new Blob([JSON.stringify(r, null, 2)], { type: "application/json" })), baseName() + "_results.json");
  });

  // ------------------------------------------------------------------ results page
  async function loadModelInfo() {
    if (state.info) return renderResultsPage(state.info);
    try { state.info = await (await fetch("/api/model-info")).json(); renderResultsPage(state.info); }
    catch (e) { $("#resultsBody").innerHTML = `<div class="card state state--error"><div><h2>Results could not be loaded</h2><p class="muted">Is the server running?</p></div></div>`; }
  }
  const PM = (m, s, n) => (m == null ? "–" : `${Number(m).toFixed(3)}${n > 1 ? `<span class="pm">±${Number(s).toFixed(3)}</span>` : ""}`);

  function barChart(rows) {
    const W = 760, H = 300, L = 44, B = 64, T = 16, n = rows.length, gw = (W - L - 12) / n, bw = Math.min(26, gw / 4.2);
    const series = [["iou_sclera", "Sclera IoU", "var(--sclera)"], ["iou_iris", "Iris IoU", "var(--iris)"], ["miou_fg", "Mean IoU", "var(--faint)"]];
    const vals = rows.flatMap((r) => series.map((s) => r[s[0] + "_mean"]));
    const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.06) * 10) / 10), hi = 1;
    const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
    let g = "";
    for (let t = lo; t <= hi + 1e-9; t += 0.1) g += `<line x1="${L}" x2="${W - 8}" y1="${y(t)}" y2="${y(t)}" class="grid"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`;
    rows.forEach((r, i) => {
      const x0 = L + i * gw + gw / 2 - (series.length * bw) / 2 - 4;
      series.forEach((s, j) => {
        const m = r[s[0] + "_mean"], sd = r[s[0] + "_std"] || 0, x = x0 + j * (bw + 4);
        g += `<rect x="${x}" y="${y(m)}" width="${bw}" height="${y(lo) - y(m)}" rx="3" fill="${s[2]}"><title>${esc(r.config)} · ${s[1]}: ${m.toFixed(3)} ± ${sd.toFixed(3)}</title></rect>`;
        if (r.n_seeds > 1) g += `<line x1="${x + bw / 2}" x2="${x + bw / 2}" y1="${y(m + sd)}" y2="${y(Math.max(lo, m - sd))}" class="err"/>`;
      });
      g += `<text x="${L + i * gw + gw / 2}" y="${H - B + 20}" text-anchor="middle" style="font-weight:650;fill:var(--text)">#${r.row}</text>`;
      g += `<text x="${L + i * gw + gw / 2}" y="${H - B + 36}" text-anchor="middle">${esc(shortName(r))}</text>`;
      g += `<text x="${L + i * gw + gw / 2}" y="${H - B + 50}" text-anchor="middle">${esc(r.preprocessing === "none" ? "raw" : "glare+CLAHE")}</text>`;
    });
    g += `<line x1="${L}" x2="${W - 8}" y1="${y(lo)}" y2="${y(lo)}" class="ax"/>`;
    return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Per-class test IoU of the five models">${g}</svg>
      <div class="chart-legend">${series.map((s) => `<span><span class="sw" style="background:${s[2]}"></span>${s[1]}</span>`).join("")}<span class="faint">y-axis starts at ${lo.toFixed(1)} · error bars = ±1 sd over seeds</span></div></div>`;
  }
  function shortName(r) { return r.config.startsWith("attunet") ? "Attention U-Net" : r.config.startsWith("resunet") ? "ResNet34 U-Net" : "U-Net"; }

  function renderResultsPage(info) {
    const body = $("#resultsBody");
    const abl = (info.ablation || []).filter((r) => r.postprocessing === "without");
    if (!abl.length) { body.innerHTML = `<div class="card empty-note">No evaluation results yet. Run <code>python scripts/evaluate.py</code> after training.</div>`; return; }
    const best = info.best_model || {};
    const usePP = best.use_postprocessing;
    const bestRow = (info.ablation || []).find((r) => r.config === best.config && r.postprocessing === (usePP ? "with" : "without")) || abl[0];
    const figs = new Set(info.figures || []);
    const fig = (f, cap) => (figs.has(f) ? `<figure class="figure"><img src="/figures/${f}" alt="${esc(cap)}" loading="lazy"><figcaption class="muted small">${esc(cap)}</figcaption></figure>` : "");
    const masd = info.masd, match = info.matching, red = info.redness, tr = info.training, sp = info.splits;
    let h = "";
    if (info.baseline_results_match_active_checkpoint === false) {
      h += `<div class="card"><h2>Active model and published results</h2><p>The app is running <strong>${esc(info.model)}</strong> from <code>${esc(info.checkpoint)}</code>. The tables and figures below describe the original baseline experiment; they do not evaluate this loaded checkpoint.</p></div>`;
    }
    h += `<div class="kpis">
      <div class="card kpi"><div class="kpi__label">Baseline mean IoU (sclera, iris)</div><div class="kpi__val">${num(bestRow.miou_fg_mean)}</div><div class="kpi__sub">selected baseline configuration, test split</div></div>
      <div class="card kpi"><div class="kpi__label">Sclera IoU</div><div class="kpi__val">${num(bestRow.iou_sclera_mean)}</div><div class="kpi__sub">Dice ${num(bestRow.dice_sclera_mean)}</div></div>
      <div class="card kpi"><div class="kpi__label">Iris IoU</div><div class="kpi__val">${num(bestRow.iou_iris_mean)}</div><div class="kpi__sub">Dice ${num(bestRow.dice_iris_mean)}</div></div>
      <div class="card kpi"><div class="kpi__label">Test set</div><div class="kpi__val">${sp ? sp.test.subjects : "–"}</div><div class="kpi__sub">unseen people · ${sp ? sp.test.images.toLocaleString() : "–"} images</div></div></div>`;
    h += `<div class="card"><h2>Ablation: five models</h2><p class="muted small">Test split, mean ± standard deviation over ${abl[0].n_seeds} seed(s), without post-processing. The highlighted row is the baseline configuration selected by <em>validation</em> mean IoU (${esc(best.config || "")}, seed ${best.seed}). ${info.baseline_results_match_active_checkpoint === false ? "A different checkpoint is currently loaded in the demo." : "Its selected checkpoint is used by this demo."}</p>
      <div class="table-wrap"><table><thead><tr><th>#</th><th class="l">Model</th><th class="l">Preprocessing</th><th>Sclera IoU</th><th>Iris IoU</th><th>Mean IoU</th><th>Sclera Dice</th><th>Iris Dice</th><th>Val mean IoU</th></tr></thead><tbody>
      ${abl.map((r) => `<tr class="${r.config === best.config ? "is-best" : ""}"><td>${r.row}</td><td class="l">${esc(r.model)}</td><td class="l">${esc(r.preprocessing)}</td>
        <td>${PM(r.iou_sclera_mean, r.iou_sclera_std, r.n_seeds)}</td><td>${PM(r.iou_iris_mean, r.iou_iris_std, r.n_seeds)}</td><td><strong>${PM(r.miou_fg_mean, r.miou_fg_std, r.n_seeds)}</strong></td>
        <td>${PM(r.dice_sclera_mean, r.dice_sclera_std, r.n_seeds)}</td><td>${PM(r.dice_iris_mean, r.dice_iris_std, r.n_seeds)}</td><td>${num(r.val_miou_fg_mean)}</td></tr>`).join("")}
      </tbody></table></div>
      <h3 class="h-small" style="margin:24px 0 8px">Per-class IoU</h3>${barChart(abl)}</div>`;
    if (info.postprocessing) {
      h += `<div class="card"><h2>Post-processing</h2><p class="muted small">Iris: largest region, tiny holes filled. Sclera: two largest regions (second dropped if under 10% of the first). Decided on validation: <strong>${usePP ? "on" : "off"}</strong> for the selected model.</p>
      <div class="table-wrap"><table><thead><tr><th>#</th><th class="l">Config</th><th>Val mIoU without</th><th>Val mIoU with</th><th>Test mIoU without</th><th>Test mIoU with</th></tr></thead><tbody>
      ${info.postprocessing.map((p) => `<tr><td>${p.row}</td><td class="l">${esc(p.config)}</td><td>${num(p.val_miou_without, 4)}</td><td>${num(p.val_miou_with, 4)}</td><td>${num(p.test_miou_without, 4)}</td><td>${num(p.test_miou_with, 4)}</td></tr>`).join("")}</tbody></table></div></div>`;
    }
    h += `<div class="card">${fig("qualitative_grid.png", "Best, median and worst test cases of the selected model: raw, preprocessed, ground truth, prediction, overlay.") || `<p class="empty-note">Qualitative figure not generated yet.</p>`}</div>`;
    h += `<div class="grid-2"><div class="card">${fig("training_curves.png", "Training loss and validation mean IoU per epoch for every run.")}</div><div class="card">${fig("failures.png", "The five worst test images of the selected model.")}</div></div>`;
    h += `<div class="grid-2">`;
    h += `<div class="card"><h2>Cross-dataset check (MASD)</h2>${masd ? `<div class="stat-row"><div class="stat"><b>${num(masd.sclera_iou)}</b><span>MASD sclera IoU</span></div><div class="stat"><b>${num(masd.ubipr_test_sclera_iou)}</b><span>UBIPr test sclera IoU</span></div><div class="stat"><b>${masd.n_images.toLocaleString()}</b><span>MASD images</span></div></div>
      <p class="muted small">Same model, never trained on MASD. MASD photos are close-ups with a much larger eye than UBIPr's distant periocular crops, so a drop is expected; only the sclera can be scored.</p>` : `<p class="empty-note">Not available yet.</p>`}</div>`;
    h += `<div class="card"><h2>Redness indicator</h2>${red ? `<div class="stat-row"><div class="stat"><b>${num(red.sri.pearson_r)}</b><span>r, predicted vs GT sclera</span></div><div class="stat"><b>${num(red.sri.mae, 4)}</b><span>mean abs. difference</span></div><div class="stat"><b>${num(red.sri.gt_mean)}</b><span>mean SRI (GT)</span></div></div>
      <p class="muted small">R/(R+G+B) over sclera pixels on the original colours, glare excluded, for ${red.n_images.toLocaleString()} test images. It checks that the predicted mask gives the same colour reading as the ground truth. Uncalibrated; not a diagnosis.</p>${fig("redness_scatter.png", "Redness from predicted vs ground-truth sclera.")}` : `<p class="empty-note">Not available yet.</p>`}</div></div>`;
    if (match) {
      const k = Object.keys(match);
      h += `<div class="card"><h2>Iris matching experiment</h2><p class="muted small">Same person and eye (genuine) vs different people (impostor), cosine similarity of ImageNet ResNet50 features of the iris crop, test subjects only. A feasibility test, not an identity-verification system.</p>
      <div class="grid-2" style="align-items:start"><div class="table-wrap"><table><thead><tr><th class="l">Crop from</th><th class="l">Pairs</th><th>AUC</th><th>EER</th></tr></thead><tbody>
      ${k.map((key) => { const [s, sub] = key.split("|"); const m = match[key]; return `<tr><td class="l">${esc(s)}</td><td class="l">${esc(sub)}</td><td>${num(m.auc)}</td><td>${(100 * m.eer).toFixed(1)}%</td></tr>`; }).join("")}
      </tbody></table></div>${fig("matching_roc.png", "ROC curves of the matching experiment.")}</div></div>`;
    }
    if (info.gpu_speed) {
      h += `<div class="card"><h2>Training on the GPU</h2><p class="muted small">${tr ? `${esc(tr.gpu)} · batch ${tr.batch_size} · ${tr.mixed_precision} · ${tr.runs_finished} runs · ${tr.total_training_time_h.toFixed(1)} h of training in total.` : ""}</p>
      <div class="table-wrap"><table><thead><tr><th class="l">Config</th><th>Runs</th><th>Images / s</th><th>s / epoch</th><th>Peak memory</th><th>GPU util.</th><th>Temp.</th></tr></thead><tbody>
      ${info.gpu_speed.map((g) => `<tr><td class="l">${esc(g.config)}</td><td>${g.runs}</td><td>${num(g.train_img_per_s, 0)}</td><td>${num(g.epoch_time_s, 0)}</td><td>${num(g.peak_mem_mib, 0)} MiB</td><td>${num(g.gpu_util_pct, 0)}%</td><td>${num(g.gpu_temp_c, 0)} °C</td></tr>`).join("")}</tbody></table></div></div>`;
    }
    h += `<div class="card prose"><h2>Limitations</h2><ul>
      <li>UBIPr images are taken at 4–8 m, so the iris covers only about 2% of the image; boundaries are a few pixels wide and label noise at the eyelids limits the attainable score.</li>
      <li>The pupil is not part of the iris label in UBIPr, so it is background here.</li>
      <li>Redness and yellowness are colour indicators without clinical labels or colour calibration; they are not diagnoses.</li>
      <li>Matching uses generic ImageNet features without iris normalisation; consecutive frames make "all pairs" optimistic.</li>
      <li>The scratch U-Nets are small (≈2 M parameters) for speed on a 6 GB laptop GPU; the ResNet34 model has ≈24 M.</li></ul></div>`;
    body.innerHTML = h;
  }

  // ------------------------------------------------------------------ start
  $("#ppToggle").checked = false;
  fetch("/api/model-info").then((r) => r.json()).then((i) => {
    state.info = i;
    $("#ppToggle").checked = !!i.use_postprocessing_default;
    const m = $("#plModel");
    if (m) m.textContent = i.model.replace(" + glare removal & CLAHE", "");
    const notice = $("#activeModelNotice");
    if (i.baseline_results_match_active_checkpoint === false) {
      notice.textContent = "Experimental model active. Inspect the sclera mask before interpreting colour measurements; missed regions or iris/skin inside the mask make the reading unreliable. Study tables describe the original baseline.";
      notice.hidden = false;
    }
    fillHeroStats(i);
  }).catch(() => {});
  route(); loadHealth(); loadSamples();
})();
