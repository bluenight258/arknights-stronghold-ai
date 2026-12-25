// ── 静帧识别区域（ROI）与长宽比校准弹窗（零轮询 · PointerEvent 8手柄拖拽） ──
const ROI_HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
let roiState = {
  nodes: [],
  aspectMode: "auto",
  shopExpanded: true,
  frameW: 1280,
  frameH: 720,
  hasScreenshot: false,
  autoViewport: null,
  defaults: {},
  effective: {},
  classic: null,
  guide: "all",
  frameId: "",
  pixels: true,
  zoom: false,
  viewportOverride: null,
  roiOverrides: {},
  activeKey: "viewport",
  dirty: false,
};
let roiDragState = null;
let roiPreviewTimer = null;
let roiRequestId = 0;
let roiVisitId = 0;

function _clampRoiRect(rc, minSpan) {
  const ms = minSpan || 0.015;
  let nx = Number(rc[0]);
  let ny = Number(rc[1]);
  let nw = Number(rc[2]);
  let nh = Number(rc[3]);
  if (!Number.isFinite(nx)) nx = 0;
  if (!Number.isFinite(ny)) ny = 0;
  if (!Number.isFinite(nw)) nw = ms;
  if (!Number.isFinite(nh)) nh = ms;
  nx = Math.max(0, Math.min(1 - ms, nx));
  ny = Math.max(0, Math.min(1 - ms, ny));
  nw = Math.max(ms, Math.min(1 - nx, nw));
  nh = Math.max(ms, Math.min(1 - ny, nh));
  return [
    Math.round(nx * 1e6) / 1e6,
    Math.round(ny * 1e6) / 1e6,
    Math.round(nw * 1e6) / 1e6,
    Math.round(nh * 1e6) / 1e6,
  ];
}

function _getRoiRect(key) {
  if (roiReferenceOnly(key) && roiState.effective[key]) return roiState.effective[key];
  if (key === "viewport") {
    return roiState.viewportOverride || roiState.defaults.viewport || [0, 0, 1, 1];
  }
  return roiState.roiOverrides[key] || roiState.defaults[key] || [0.1, 0.1, 0.2, 0.1];
}

function _isRoiModified(key) {
  return key === "viewport" ? Boolean(roiState.viewportOverride) : Boolean(roiState.roiOverrides[key]);
}

function _setRoiRect(key, rc) {
  const minSpan = key === "viewport" ? 0.35 : 0.015;
  const clean = _clampRoiRect(rc, minSpan);
  if (key === "classic_cards") {
    clean[2] = Math.max(0.30, clean[2]);
    clean[3] = Math.max(0.10, clean[3]);
    clean[0] = Math.min(1 - clean[2], clean[0]);
    clean[1] = Math.min(1 - clean[3], clean[1]);
  }
  roiRequestId++;
  if (key === "viewport") {
    if (clean[0] === 0 && clean[1] === 0 && clean[2] === 1 && clean[3] === 1) {
      roiState.viewportOverride = null;
    } else {
      roiState.viewportOverride = clean;
      if (roiState.aspectMode === "16:9") {
        roiState.aspectMode = "custom";
        const sel = document.getElementById("roiAspectSel");
        if (sel) sel.value = "custom";
      }
    }
  } else {
    roiState.roiOverrides[key] = clean;
  }
  roiState.dirty = true;
}

function _updateRoiStageAspect() {
  const inner = document.getElementById("roiStageInner");
  const outer = inner ? inner.parentElement : null;
  if (!inner || !outer) return;
  const w = Math.max(16, Number(roiState.frameW) || 1280);
  const h = Math.max(16, Number(roiState.frameH) || 720);
  const ar = w / h;
  const availW = Math.max(120, outer.clientWidth - 16);
  const availH = Math.max(120, outer.clientHeight - 16);
  let boxW = availW;
  let boxH = boxW / ar;
  if (boxH > availH) {
    boxH = availH;
    boxW = boxH * ar;
  }
  const zoom = document.getElementById("roiZoom");
  zoom.setAttribute("aria-pressed", String(roiState.zoom));
  const zoomLabel = roiState.zoom ? "适应窗口" : "原图大小";
  if (zoom.textContent !== zoomLabel) zoom.textContent = zoomLabel;
  outer.classList.toggle("is-zoomed", roiState.zoom);
  if (roiState.zoom) {
    boxW = w;
    boxH = h;
  }
  inner.style.width = `${Math.floor(boxW)}px`;
  inner.style.height = `${Math.floor(boxH)}px`;
  inner.style.aspectRatio = `${w} / ${h}`;
  const infoEl = document.getElementById("roiFrameInfo");
  if (infoEl) {
    infoEl.textContent = `参考帧：${w}×${h}（比例 ${ar.toFixed(3)} · ${roiState.hasScreenshot ? "已加载静帧" : "参考网格"}）`;
  }
}

function _loadRoiSnapshotImage() {
  const img = document.getElementById("roiStageImg");
  const empty = document.getElementById("roiStageEmpty");
  if (!img || !empty) return;
  if (!roiState.hasScreenshot) {
    img.style.display = "none";
    img.removeAttribute("src");
    empty.style.display = "flex";
    _updateRoiStageAspect();
    return;
  }
  const frame = roiState.frameId;
  img.style.display = "none";
  img.dataset.frame = "";
  img.onload = () => {
    if (frame !== roiState.frameId) return;
    img.dataset.frame = frame;
    img.style.display = "block";
    empty.style.display = "none";
    renderRoiGuides();
    _updateRoiStageAspect();
    centerRoiSelection();
  };
  img.onerror = () => {
    if (frame !== roiState.frameId) return;
    img.style.display = "none";
    empty.style.display = "flex";
    _updateRoiStageAspect();
  };
  img.src = "/api/roi-frame?id=" + encodeURIComponent(frame);
}

function _applyRoiPayload(data, keepDraft) {
  if (!data || !data.ok) return;
  roiState.nodes = Array.isArray(data.nodes) ? data.nodes : roiState.nodes;
  const fr = data.frame || {};
  roiState.frameW = Number(fr.width) || 1280;
  roiState.frameH = Number(fr.height) || 720;
  roiState.hasScreenshot = Boolean(fr.has_screenshot);
  roiState.autoViewport = Array.isArray(fr.auto_viewport) ? fr.auto_viewport : null;
  roiState.defaults = data.defaults || {};
  roiState.effective = data.effective || {};
  roiState.guides = data.guides || {};
  roiState.classic = data.classic || null;
  roiState.frameId = fr.id || "";
  if (!keepDraft) {
    const classic = roiState.classic && roiState.classic.detected && roiState.shopExpanded;
    roiState.guide = classic ? "labels" : "all";
    roiState.activeKey = classic ? "classic_cards" : "viewport";
  }

  const sel = document.getElementById("roiAspectSel");
  if (sel && Array.isArray(data.aspect_presets) && data.aspect_presets.length) {
    const prevVal = keepDraft ? roiState.aspectMode : String((data.config && data.config.aspect_mode) || "auto");
    sel.innerHTML = data.aspect_presets
      .map(p => `<option value="${escHtml(p.id)}">${escHtml(p.label)}</option>`)
      .join("");
    sel.value = prevVal;
  }

  if (!keepDraft) {
    const cfg = data.config || {};
    roiState.aspectMode = String(cfg.aspect_mode || "auto");
    roiState.viewportOverride = Array.isArray(cfg.viewport) ? cfg.viewport.slice(0, 4) : null;
    roiState.roiOverrides = {};
    if (cfg.rois && typeof cfg.rois === "object") {
      for (const [k, v] of Object.entries(cfg.rois)) {
        if (Array.isArray(v) && v.length === 4) {
          roiState.roiOverrides[k] = v.slice(0, 4);
        }
      }
    }
    roiState.dirty = false;
    if (sel) sel.value = roiState.aspectMode;
  }

  const cntHint = document.getElementById("roiNodeCountHint");
  if (cntHint) cntHint.textContent = `${roiState.nodes.length} 个可编辑节点 · 静帧预览`;
  const autoTag = document.getElementById("roiAutoVpTag");
  if (autoTag) {
    if (roiState.autoViewport && (roiState.autoViewport[0] > 0.005 || roiState.autoViewport[1] > 0.005)) {
      autoTag.textContent = `检测到黑边 (${(roiState.autoViewport[2] * 100).toFixed(1)}%×${(roiState.autoViewport[3] * 100).toFixed(1)}%)`;
    } else {
      autoTag.textContent = roiState.hasScreenshot ? "无明显黑边" : "";
    }
  }
  const btnExp = document.getElementById("btnRoiCamExp");
  const btnCol = document.getElementById("btnRoiCamCol");
  if (btnExp) btnExp.classList.toggle("btn-sync", Boolean(roiState.shopExpanded));
  if (btnCol) btnCol.classList.toggle("btn-sync", !roiState.shopExpanded);

  _updateRoiStageAspect();
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

function renderRoiNodeList() {
  const box = document.getElementById("roiNodeList");
  if (!box) return;
  let modCnt = roiState.viewportOverride ? 1 : 0;
  modCnt += Object.keys(roiState.roiOverrides).length;
  const modTag = document.getElementById("roiModCountTag");
  if (modTag) modTag.textContent = `${modCnt} 项自定义`;
  box.innerHTML = roiState.nodes.map(n => {
    const isAct = n.key === roiState.activeKey;
    const isMod = _isRoiModified(n.key);
    const isVp = n.key === "viewport";
    return `<button type="button" title="${escHtml(n.label)}" aria-pressed="${isAct}" class="roi-node-btn${isAct ? " active" : ""}${isVp ? " is-vp" : ""}" onclick="selectRoiNode(${jsAttr(n.key)})">`
      + `<span class="roi-node-title">${escHtml(n.label)}<span class="roi-node-key">(${escHtml(n.key)})</span></span>`
      + (isMod ? `<span class="roi-badge-mod">已改</span>` : "")
      + `</button>`;
  }).join("");
  const active = box.querySelector(".roi-node-btn.active");
  if (active) {
    const delta = active.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (delta < 0 || delta + active.offsetHeight > box.clientHeight) {
      box.scrollTop += delta - (box.clientHeight - active.offsetHeight) / 2;
    }
  }
}

function syncRoiCoordInputs() {
  const key = roiState.activeKey || "viewport";
  const meta = roiState.nodes.find(n => n.key === key) || { label: key, hint: "" };
  const rc = _getRoiRect(key);
  const nameEl = document.getElementById("roiActiveNodeName");
  if (nameEl) nameEl.textContent = `当前：${meta.label}`;
  const hintEl = document.getElementById("roiActiveNodeHint");
  const reference = roiReferenceOnly(key);
  if (hintEl) hintEl.textContent = reference ? "收起态仅供位置对照，切换到商店展开态可校准。" : meta.hint || "";
  document.getElementById("btnRoiResetNode").disabled = reference;
  const pixels = roiState.pixels;
  const px = roiPixels(rc);
  const dims = [roiState.frameW, roiState.frameH];
  document.getElementById("roiUnitPixel").setAttribute("aria-pressed", String(pixels));
  document.getElementById("roiUnitRatio").setAttribute("aria-pressed", String(!pixels));
  document.getElementById("roiCoordReadout").textContent = pixels
    ? rc.map(n => (100*n).toFixed(2) + "%").join(" · ")
    : px[0] + ", " + px[1] + " · " + px[2] + " × " + px[3] + " px";
  ["X", "Y", "W", "H"].forEach((label, i) => {
    const el = document.getElementById("roiIn" + label);
    el.disabled = reference;
    el.previousElementSibling.textContent = label + (pixels ? " px" : "%");
    el.setAttribute("aria-label", ["横坐标", "纵坐标", "宽度", "高度"][i] + (pixels ? "（像素）" : "（百分比）"));
    el.max = pixels ? dims[i % 2] : 100;
    el.min = i < 2 ? 0 : pixels ? 1 : 0.01;
    el.step = pixels ? 1 : 0.01;
    el.value = pixels ? px[i] : (100 * rc[i]).toFixed(4);
  });
  const stEl = document.getElementById("roiSaveStatus");
  if (stEl) {
    stEl.textContent = roiState.dirty
      ? "草稿未保存"
      : "当前配置";
  }
}

function renderRoiBoxes() {
  const layer = document.getElementById("roiBoxesLayer");
  if (!layer) return;
  layer.innerHTML = "";
  const focused = roiState.guide !== "all";
  document.getElementById("roiStageInner").classList.toggle("roi-focused", focused);
  for (const n of roiState.nodes) {
    const key = n.key;
    if (focused && key !== roiState.activeKey) continue;
    if (!focused && key === "classic_cards") continue;
    const rc = _getRoiRect(key);
    const isAct = key === roiState.activeKey;
    const isVp = key === "viewport";
    const isMod = _isRoiModified(key);
    const div = document.createElement("div");
    div.className = "roi-box"
      + (isVp ? " is-viewport" : "")
      + (isMod ? " is-modified" : "")
      + (isAct ? " is-active" : "");
    div.dataset.key = key;
    div.style.left = `${rc[0] * 100}%`;
    div.style.top = `${rc[1] * 100}%`;
    div.style.width = `${rc[2] * 100}%`;
    div.style.height = `${rc[3] * 100}%`;

    const tag = document.createElement("span");
    tag.className = "roi-box-tag";
    tag.textContent = isVp ? "有效画面" : n.label.replace(/（.*?）/g, "");
    div.appendChild(tag);

    div.addEventListener("pointerdown", (ev) => {
      if (ev.target && ev.target.classList && ev.target.classList.contains("roi-handle")) return;
      ev.stopPropagation();
      if (roiState.activeKey !== key) {
        selectRoiNode(key);
        const freshBox = layer.querySelector(`.roi-box[data-key="${key}"]`);
        if (freshBox) _beginRoiDrag(ev, freshBox, key, "move");
        return;
      }
      _beginRoiDrag(ev, div, key, "move");
    });

    if (isAct && !roiReferenceOnly(key)) {
      for (const dir of ROI_HANDLES) {
        const hd = document.createElement("span");
        hd.className = "roi-handle";
        hd.dataset.dir = dir;
        hd.addEventListener("pointerdown", (ev) => {
          ev.stopPropagation();
          _beginRoiDrag(ev, hd, key, dir);
        });
        div.appendChild(hd);
      }
    }
    layer.appendChild(div);
  }
  renderRoiGuides();
  _updateRoiStageAspect();
}

function _beginRoiDrag(ev, captureEl, key, mode) {
  const inner = document.getElementById("roiStageInner");
  if (!inner) return;
  const bounds = inner.getBoundingClientRect();
  if (bounds.width <= 0 || bounds.height <= 0) return;
  if (roiReferenceOnly(key)) return;
  const startRect = _getRoiRect(key).slice(0, 4);
  roiDragState = {
    key,
    mode,
    pointerId: ev.pointerId,
    captureEl,
    startX: ev.clientX,
    startY: ev.clientY,
    boundsW: bounds.width,
    boundsH: bounds.height,
    startRect,
  };
  try {
    captureEl.setPointerCapture(ev.pointerId);
  } catch (_e) {}
  const onMove = (mev) => {
    if (!roiDragState || mev.pointerId !== roiDragState.pointerId) return;
    const dx = (mev.clientX - roiDragState.startX) / roiDragState.boundsW;
    const dy = (mev.clientY - roiDragState.startY) / roiDragState.boundsH;
    const minSpan = roiDragState.key === "viewport" ? 0.35 : 0.015;
    let [x, y, w, h] = roiDragState.startRect;
    let x2 = x + w;
    let y2 = y + h;
    const m = roiDragState.mode;
    if (m === "move") {
      x = Math.max(0, Math.min(1 - w, x + dx));
      y = Math.max(0, Math.min(1 - h, y + dy));
      _setRoiRect(roiDragState.key, [x, y, w, h]);
    } else {
      if (m.includes("w")) x = Math.max(0, Math.min(x2 - minSpan, x + dx));
      if (m.includes("e")) x2 = Math.min(1, Math.max(x + minSpan, x2 + dx));
      if (m.includes("n")) y = Math.max(0, Math.min(y2 - minSpan, y + dy));
      if (m.includes("s")) y2 = Math.min(1, Math.max(y + minSpan, y2 + dy));
      _setRoiRect(roiDragState.key, [x, y, x2 - x, y2 - y]);
    }
    const layer = document.getElementById("roiBoxesLayer");
    const activeDiv = layer ? layer.querySelector(`.roi-box[data-key="${roiDragState.key}"]`) : null;
    const cur = _getRoiRect(roiDragState.key);
    if (activeDiv) {
      activeDiv.style.left = `${cur[0] * 100}%`;
      activeDiv.style.top = `${cur[1] * 100}%`;
      activeDiv.style.width = `${cur[2] * 100}%`;
      activeDiv.style.height = `${cur[3] * 100}%`;
      activeDiv.classList.toggle("is-modified", _isRoiModified(roiDragState.key));
    }
    renderRoiGuides();
    syncRoiCoordInputs();
  };
  const onEnd = (uev) => {
    if (!roiDragState || uev.pointerId !== roiDragState.pointerId) return;
    try {
      roiDragState.captureEl.releasePointerCapture(uev.pointerId);
    } catch (_e) {}
    captureEl.removeEventListener("pointermove", onMove);
    captureEl.removeEventListener("pointerup", onEnd);
    captureEl.removeEventListener("pointercancel", onEnd);
    roiDragState = null;
    renderRoiNodeList();
    document.getElementById("roiStageInner").focus({preventScroll:true});
    queueRoiPreview();
  };
  captureEl.addEventListener("pointermove", onMove);
  captureEl.addEventListener("pointerup", onEnd);
  captureEl.addEventListener("pointercancel", onEnd);
}

function selectRoiNode(key, keepGuide = false) {
  roiState.activeKey = String(key || "viewport");
  if (!keepGuide) {
    const guides = {classic_cards: "labels", board_area: "board", equip_row: "equip", hand_area: "hand"};
    if (roiState.classic?.detected) guides.right_controls = "controls";
    roiState.guide = guides[key] || "all";
  }
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
  centerRoiSelection();
  document.getElementById("roiStageInner").focus({preventScroll:true});
}

function onRoiCoordInputChange() {
  const dims = [roiState.frameW, roiState.frameH];
  const values = ["X", "Y", "W", "H"].map((label, i) => {
    const n = document.getElementById("roiIn" + label).valueAsNumber;
    return roiState.pixels ? Math.round(n) / dims[i % 2] : n / 100;
  });
  if (values.every(Number.isFinite)) {
    _setRoiRect(roiState.activeKey, values);
    queueRoiPreview();
  }
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

function roiDraftConfig() {
  return { aspect_mode: roiState.aspectMode || "auto",
    viewport: roiState.viewportOverride, rois: roiState.roiOverrides };
}

function queueRoiPreview() {
  clearTimeout(roiPreviewTimer);
  roiPreviewTimer = setTimeout(() => {
    _fetchRoiConfig(roiState.aspectMode, true).catch(e => showToast("校准预览失败 · " + e.message));
  }, 110);
}

async function _fetchRoiConfig(aspectPreview, keepDraft, refresh = false) {
  clearTimeout(roiPreviewTimer);
  const id = ++roiRequestId;
  const query = new URLSearchParams({shop_expanded: roiState.shopExpanded ? "1" : "0"});
  if (aspectPreview) query.set("aspect_mode", aspectPreview);
  const r = keepDraft
    ? await fetch("/api/roi-config/preview", {
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify({config: roiDraftConfig(), frame_id: refresh ? null : roiState.frameId,
          shop_expanded: roiState.shopExpanded}),
      })
    : await fetch("/api/roi-config?" + query.toString(), {cache:"no-store"});
  const data = await r.json();
  if (id !== roiRequestId || roiDragState) return;
  if (!r.ok || !data.ok) throw new Error(data.error || "HTTP " + r.status);
  _applyRoiPayload(data, keepDraft);
  return data;
}

function _resetRoiVisit(dlg) {
  roiVisitId++;
  roiRequestId++;
  clearTimeout(roiPreviewTimer);
  roiReadout = null;
  roiDragState = null;
  roiState.zoom = false;
  roiState.frameId = "";
  roiState.hasScreenshot = false;
  dlg.returnValue = "";
  for (const id of ["btnRoiGrab", "btnRoiSave"]) {
    const button = document.getElementById(id);
    if (button) button.disabled = false;
  }
}

async function openRoiEditor() {
  if (activeMainTab !== "calibration") return switchMainTab("calibration");
  const dlg = document.getElementById("roiEditorDialog");
  if (!dlg) return;
  if (!dlg._roiCloseBound) {
    dlg._roiCloseBound = true;
    const stage = document.getElementById("roiStageInner");
    stage.addEventListener("keydown", roiStepKey);
    // 等浏览器完成当前布局再写回画布尺寸，切换裁片行数时避免触发同帧嵌套布局。
    let resizeFrame = 0;
    new ResizeObserver(() => {
      if (!dlg.open || activeMainTab !== "calibration" || resizeFrame) return;
      resizeFrame = requestAnimationFrame(() => {
        resizeFrame = 0;
        if (dlg.open) _updateRoiStageAspect();
      });
    }).observe(stage.parentElement);
    dlg.addEventListener("close", () => {
      // close() 立即清除 open，close 事件却可能晚于下一次 show()。
      if (dlg.open) return;
      _resetRoiVisit(dlg);
      if (activeMainTab === "calibration") switchMainTab("main", true);
    });
  }
  if (dlg.open) {
    requestAnimationFrame(_updateRoiStageAspect);
    return;
  }
  _resetRoiVisit(dlg);
  const visit = roiVisitId;
  dlg.show();
  _loadRoiSnapshotImage();
  try {
    const frame = await _fetchRoiConfig("", false);
    if (frame && dlg.open) _loadRoiSnapshotImage();
  } catch (e) {
    if (visit === roiVisitId && dlg.open) showToast(`读取识别区配置失败：${e.message || e}`);
  }
}

function closeRoiEditor() {
  const dlg = document.getElementById("roiEditorDialog");
  if (dlg && dlg.open) dlg.close("cancel");
}

async function onRoiAspectChange() {
  const sel = document.getElementById("roiAspectSel");
  const mode = sel ? String(sel.value || "auto") : "auto";
  roiState.aspectMode = mode;
  if (mode === "16:9") {
    roiState.viewportOverride = null;
  }
  roiState.dirty = true;
  try {
    await _fetchRoiConfig(mode, true);
  } catch (e) {
    showToast(`切换比例预览失败：${e.message || e}`);
  }
}

async function onRoiCamModeChange(expanded) {
  roiState.shopExpanded = Boolean(expanded);
  if (!expanded && ["labels", "confirm", "controls"].includes(roiState.guide)) showRoiGuide("all");
  try {
    await _fetchRoiConfig(roiState.aspectMode, true);
  } catch (e) {
    showToast(`切换参考视角失败：${e.message || e}`);
  }
}

function resetCurrentRoiNode() {
  const key = roiState.activeKey;
  if (key === "viewport") {
    roiState.viewportOverride = null;
  } else {
    delete roiState.roiOverrides[key];
  }
  roiState.dirty = true;
  roiRequestId++;
  queueRoiPreview();
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
}

function resetAllRoiNodes() {
  // 重置也先预览。关闭或取消时不应改写正在运行的识别器。
  roiState.aspectMode = "auto";
  roiState.viewportOverride = null;
  roiState.roiOverrides = {};
  roiState.dirty = true;
  roiRequestId++;
  document.getElementById("roiAspectSel").value = "auto";
  renderRoiNodeList();
  renderRoiBoxes();
  syncRoiCoordInputs();
  queueRoiPreview();
  showToast("已恢复默认草稿，点击保存后生效");
}

async function captureFreshRoiFrame() {
  const visit = roiVisitId;
  const dlg = document.getElementById("roiEditorDialog");
  const btn = document.getElementById("btnRoiGrab");
  if (btn) btn.disabled = true;
  try {
    let baseTs = Number((typeof latestAvailableShotTs !== "undefined" ? latestAvailableShotTs : 0) || (typeof lastShotTs !== "undefined" ? lastShotTs : 0) || 0);
    let wasAlreadyRunning = false;
    try {
      const preRes = await fetch("/api/status");
      if (preRes.ok) {
        const preSt = await preRes.json();
        const preTs = Number(preSt && preSt.screenshot_ts ? preSt.screenshot_ts : 0);
        if (Number.isFinite(preTs) && preTs > 0) baseTs = preTs;
        wasAlreadyRunning = preSt && preSt.status === "running";
      }
    } catch (_err) {}
    if (visit !== roiVisitId || !dlg?.open) return;

    const r = await fetch("/api/capture-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(selectedDevice()),
    });
    const data = await r.json();
    if (visit !== roiVisitId || !dlg?.open) return;
    if (!r.ok || !data.ok) {
      showToast(data.message || data.error || "抓帧失败，请确认模拟器或游戏窗口已连接");
      return;
    }

    const maxWaitMs = wasAlreadyRunning ? 2500 : 15000;
    const startedAt = Date.now();
    let sawRunning = false;
    let gotNewFrame = false;
    while (Date.now() - startedAt < maxWaitMs) {
      await new Promise(resolve => setTimeout(resolve, 200));
      if (visit !== roiVisitId || !dlg?.open) return;
      try {
        const stRes = await fetch("/api/status");
        if (!stRes.ok) continue;
        const st = await stRes.json();
        const curTs = Number(st && st.screenshot_ts ? st.screenshot_ts : 0);
        const curStatus = String((st && st.status) || "idle");
        if (curStatus === "running" || curStatus === "stopping") {
          sawRunning = true;
        }
        if (Number.isFinite(curTs) && curTs > baseTs) {
          gotNewFrame = true;
          break;
        }
        if (!wasAlreadyRunning && curStatus === "idle" && (sawRunning || Date.now() - startedAt >= 400)) {
          break;
        }
      } catch (_err) {}
    }

    if (visit !== roiVisitId || !dlg?.open) return;
    const frame = await _fetchRoiConfig(roiState.aspectMode, true, true);
    if (!frame || visit !== roiVisitId || !dlg.open) return;
    _loadRoiSnapshotImage();
    if (gotNewFrame) {
      showToast("已抓取最新静帧");
    } else if (wasAlreadyRunning) {
      showToast("已刷新当前静帧");
    } else {
      showToast("抓帧任务已结束但未生成新截图，请确认模拟器或游戏窗口已连接");
    }
  } catch (e) {
    if (visit === roiVisitId && dlg?.open) showToast(`抓帧失败：${e.message || e}`);
  } finally {
    if (visit === roiVisitId && btn) btn.disabled = false;
  }
}

async function saveRoiConfig() {
  clearTimeout(roiPreviewTimer);
  const visit = roiVisitId;
  const id = ++roiRequestId;
  const dlg = document.getElementById("roiEditorDialog");
  const btn = document.getElementById("btnRoiSave");
  if (btn) btn.disabled = true;
  try {
    const payload = roiDraftConfig();
    const r = await fetch("/api/roi-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await r.json();
    if (visit !== roiVisitId || !dlg?.open || id !== roiRequestId) return;
    if (!r.ok || !data.ok) {
      showToast(`保存失败：${data.error || r.status}`);
      return;
    }
    _applyRoiPayload(data, false);
    showToast("识别区与比例配置已保存并热生效");
    dlg.close("save");
  } catch (e) {
    if (visit === roiVisitId && dlg?.open) showToast(`保存失败：${e.message || e}`);
  } finally {
    if (visit === roiVisitId && btn) btn.disabled = false;
  }
}
