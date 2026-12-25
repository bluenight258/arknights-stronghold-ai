// ── AI 记忆可视化纠错编辑器（7×4 网格 / 整备 10 / 装备 5 / 商店 6 / 分类选卡 / 局部锁定提交） ──

const ED_SCALAR_FIELD_IDS = [
  "edRound",
  "edMoney",
  "edLevel",
  "edHp",
  "edDeployCap",
  "edUpgradeCost",
  "edRefreshCost",
  "edFreeRefreshes",
  "edStrategyId",
  "edMapId",
];
let edScalarBaselines = Object.create(null);
let edScalarTouched = new Set();

function syncEdScalarBaseline(id, val) {
  if (!ED_SCALAR_FIELD_IDS.includes(id)) return;
  edScalarBaselines[id] = (val !== undefined && val !== null) ? String(val).trim() : "";
  edScalarTouched.delete(id);
}

function _captureEdScalarBaselinesFromDom() {
  edScalarBaselines = Object.create(null);
  ED_SCALAR_FIELD_IDS.forEach(id => {
    const el = byId(id);
    edScalarBaselines[id] = el ? String(el.value || "").trim() : "";
  });
  edScalarTouched.clear();
}

function _isEdScalarChanged(id) {
  const el = byId(id);
  if (!el) return false;
  const cur = String(el.value || "").trim();
  const hasBase = Object.prototype.hasOwnProperty.call(edScalarBaselines, id);
  const base = hasBase ? String(edScalarBaselines[id] || "").trim() : "";
  if (hasBase) return cur !== base;
  return Boolean(cur) || edScalarTouched.has(id);
}

function setMemEditorDirty(flag) {
  memEditorDirty = Boolean(flag);
  const tag = byId("memEditorDirtyTag");
  if (tag) {
    tag.textContent = memEditorDirty ? "有未提交修改" : "已与当前记忆同步";
    tag.style.color = memEditorDirty ? "var(--amber)" : "var(--ok)";
  }
}

function initMemEditor() {
  const edShop = byId("edShopGrid");
  if (edShop && !edShop.children.length) {
    const cards = [];
    for (let s = 0; s < 6; s++) {
      cards.push(
        `<div class="ed-shop-card" id="edShopCard${s}" onclick="setEdTarget({kind:'shop',slot:${s}})" ondragover="onEdSlotDragOver(event,this)" ondragleave="onEdSlotDragLeave(this)" ondrop="onEdShopDrop(event,${s},this)">` +
        `<div class="ed-shop-top"><span class="tnum">#${s}</span><span class="ed-shop-btns">` +
        `<button type="button" class="ed-shop-pick-btn" onclick="event.stopPropagation();setEdTarget({kind:'shop',slot:${s}},'op')">选卡</button>` +
        `<button type="button" class="ed-shop-pick-btn is-eq" onclick="event.stopPropagation();setEdTarget({kind:'shop',slot:${s}},'eq')">选装</button>` +
        `</span></div>` +
        `<div id="edShop${s}Preview" class="ed-shop-preview"></div>` +
        `<input id="edShop${s}Name" type="text" autocomplete="off" spellcheck="false" placeholder="点选卡填入…" data-shop-field="1" aria-label="商店槽${s}名称" oninput="refreshEdShopPreview(${s})" />` +
        `<input id="edShop${s}Cost" type="number" min="0" autocomplete="off" placeholder="费用…" data-shop-field="1" aria-label="商店槽${s}费用" />` +
        `<label class="ed-shop-bought"><input id="edShop${s}Bought" type="checkbox" data-shop-field="1" onchange="refreshEdShopPreview(${s})" /> 已买/空</label>` +
        `</div>`
      );
    }
    edShop.innerHTML = cards.join("");
  }
  const card = byId("memEditorCard");
  if (card && !card.dataset.bound) {
    card.dataset.bound = "1";
    const onTouch = ev => {
      const t = ev.target;
      if (!t) return;
      if (t.id === "inpEdPickerSearch" || t.id === "chkEdAutoAdvance") return;
      setMemEditorDirty(true);
      if (t.id === "edBenchInput") edBenchTouched = true;
      if (t.id === "edEquipInput") edEquipTouched = true;
      if (t.id === "edFrozen") edFrozenTouched = true;
      if (t.id === "edLayers") edLayersTouched = true;
      if (ED_SCALAR_FIELD_IDS.includes(t.id)) edScalarTouched.add(t.id);
      if (t.dataset && t.dataset.shopField) edShopTouched = true;
    };
    card.addEventListener("input", onTouch);
    card.addEventListener("change", onTouch);
  }
}

function _parseEdLayerMap() {
  const raw = String((byId("edLayers") || {}).value || "").trim();
  const map = new Map();
  if (!raw) return map;
  raw.split(/[,，]+/).forEach(tok => {
    const s = tok.trim();
    const i = s.indexOf(":") >= 0 ? s.indexOf(":") : s.indexOf("：");
    if (i > 0) {
      const k = s.slice(0, i).trim();
      const v = parseInt(s.slice(i + 1).trim(), 10);
      if (k && Number.isFinite(v) && v >= 0) map.set(k, v);
    }
  });
  return map;
}

function _writeEdLayerMap(map) {
  const el = byId("edLayers");
  if (!el) return;
  el.value = [...map.entries()].filter(([, v]) => v > 0).map(([k, v]) => `${k}:${v}`).join(", ");
  edLayersTouched = true;
  setMemEditorDirty(true);
  renderEdLayerQuickBar();
}

function bumpEdLayer(covName, delta, ev) {
  if (ev) ev.preventDefault();
  const map = _parseEdLayerMap();
  const step = (ev && ev.shiftKey) ? delta * 10 : delta;
  if (delta === 0) {
    map.delete(covName);
  } else {
    const next = Math.max(0, (map.get(covName) || 0) + step);
    if (next === 0) map.delete(covName);
    else map.set(covName, next);
  }
  _writeEdLayerMap(map);
}

function renderEdLayerQuickBar() {
  const bar = byId("edLayerQuickBar");
  if (!bar) return;
  const list = coreCovenants.length ? coreCovenants : DEFAULT_ALL_COVENANTS.slice(0, 10);
  const map = _parseEdLayerMap();
  bar.innerHTML = '<span class="ed-layer-lbl">层数快选（点+1 / Shift+10 / 右键清零）：</span>' +
    list.map(c => {
      const v = map.get(c) || 0;
      const sc = jsAttr(c);
      return `<button type="button" class="ed-layer-chip tnum${v > 0 ? " has-val" : ""}" onclick='bumpEdLayer(${sc},1,event)' oncontextmenu='bumpEdLayer(${sc},0,event)'>${escHtml(c)}${v > 0 ? ` <b>${v}</b>` : ""}</button>`;
    }).join("");
}

function setEdTarget(target, forceKind) {
  edTarget = target || { kind: "board", col: 0, row: 0 };
  if (forceKind === "op" || forceKind === "eq") {
    edPickerKind = forceKind;
    edPickerSubCat = "all";
  } else if (edTarget.kind === "equip" || edTarget.kind === "board_eq") {
    edPickerKind = "eq";
    edPickerSubCat = "all";
  } else if (edTarget.kind === "board" || edTarget.kind === "bench") {
    edPickerKind = "op";
    edPickerSubCat = "all";
  }
  if (edTarget.kind === "board" || edTarget.kind === "board_eq") {
    const colEl = byId("edBoardCol");
    const rowEl = byId("edBoardRow");
    if (colEl) colEl.value = edTarget.col;
    if (rowEl) rowEl.value = edTarget.row;
    const found = edBoardItems.find(x => x.col === edTarget.col && x.row === edTarget.row);
    const nameEl = byId("edBoardName");
    const eliteEl = byId("edBoardElite");
    const facingEl = byId("edBoardFacing");
    const eqEl = byId("edBoardEquips");
    if (found) {
      if (nameEl) nameEl.value = found.name || "";
      if (eliteEl) eliteEl.checked = Boolean(found.elite);
      if (facingEl) { facingEl.value = found.facing || "right"; syncCustomSelect(facingEl); }
      if (eqEl) eqEl.value = (found.equips || []).join(", ");
    } else {
      if (nameEl) nameEl.value = "";
      if (eliteEl) eliteEl.checked = false;
      if (eqEl) eqEl.value = "";
    }
  }
  renderEdTargetHighlight();
  renderEdBoardInspector();
  renderEdVisualPicker();
}

function setEdPickerKind(kind) {
  edPickerKind = kind === "eq" ? "eq" : "op";
  edPickerSubCat = "all";
  renderEdVisualPicker();
}

function setEdPickerDim(dim) {
  if (edPickerKind === "eq") edPickerEqDim = dim === "tier" ? "tier" : "role";
  else edPickerOpDim = dim;
  edPickerSubCat = "all";
  renderEdVisualPicker();
}

function setEdPickerSubCat(cat) {
  edPickerSubCat = cat;
  renderEdVisualPicker();
}

function setEdPickerPool(pool) {
  edPickerPool = pool;
  document.querySelectorAll("#edPickerPoolFilter .mini-pill").forEach(b => b.classList.toggle("active", b.dataset.pool === pool));
  renderEdVisualPicker();
}

function renderEdTargetHighlight() {
  const pill = byId("edTargetPill");
  if (pill) {
    if (edTarget.kind === "board") {
      pill.textContent = `目标：棋盘 (${edTarget.col},${edTarget.row}) · 干员`;
    } else if (edTarget.kind === "board_eq") {
      const u = edBoardItems.find(x => x.col === edTarget.col && x.row === edTarget.row);
      pill.textContent = `目标：给 (${edTarget.col},${edTarget.row}) ${u ? u.name : ""} 穿装备`;
    } else if (edTarget.kind === "bench") {
      pill.textContent = `目标：整备区 #${edTarget.slot} · 干员`;
    } else if (edTarget.kind === "equip") {
      pill.textContent = `目标：第 4 行装备 #${edTarget.slot} · 装备`;
    } else if (edTarget.kind === "shop") {
      pill.textContent = `目标：商店 #${edTarget.slot} · ${edPickerKind === "eq" ? "装备" : "干员"}`;
    }
  }
  document.querySelectorAll("#edMiniBoardGrid .ed-bcell").forEach(el => {
    const hit = (edTarget.kind === "board" || edTarget.kind === "board_eq") && el.dataset.xy === `${edTarget.col},${edTarget.row}`;
    el.classList.toggle("is-target", hit);
  });
  document.querySelectorAll("#edVisualBenchGrid .ed-vslot").forEach(el => {
    el.classList.toggle("is-target", edTarget.kind === "bench" && Number(el.dataset.slot) === edTarget.slot);
  });
  document.querySelectorAll("#edVisualEquipGrid .ed-vslot").forEach(el => {
    el.classList.toggle("is-target", edTarget.kind === "equip" && Number(el.dataset.slot) === edTarget.slot);
  });
  for (let s = 0; s < 6; s++) {
    const sc = byId(`edShopCard${s}`);
    if (sc) sc.classList.toggle("is-target", edTarget.kind === "shop" && edTarget.slot === s);
  }
}

function getEdMapObj() {
  const mEd = String((byId("edMapId") || {}).value || "").trim();
  const mLive = latestAiMemory?.match?.map_locked !== false && latestAiMemory?.match?.map_id;
  const mSel = String((byId("selMap") || {}).value || "").trim();
  return getMapMeta(mEd || mLive || mSel || "m01");
}

function renderEdMiniBoard() {
  const grid = byId("edMiniBoardGrid");
  if (!grid) return;
  const hint = byId("edBoardCountHint");
  if (hint) hint.textContent = `已记 ${edBoardItems.length} 人`;
  const info = buildMapTerrainInfo(getEdMapObj());
  const byXy = new Map();
  edBoardItems.forEach(u => byXy.set(`${u.col},${u.row}`, u));
  grid.innerHTML = info.cells.map(t => {
    const key = `${t.col},${t.row}`;
    const u = byXy.get(key) || null;
    const isTgt = (edTarget.kind === "board" || edTarget.kind === "board_eq") && edTarget.col === t.col && edTarget.row === t.row;
    const arr = u ? facingArrow(u.facing || "right") : "";
    const eqTxt = u && u.equips && u.equips.length ? `<div class="ed-bcell-eq">${escHtml(u.equips.join("·"))}</div>` : "";
    const unitHtml = u
      ? `<div class="ed-bcell-unit" draggable="true" ondragstart="onEdBoardDragStart(event,${t.col},${t.row})">${renderAvatarHtml(u.name, "sm")}<span class="ed-bcell-name">${escHtml(u.name)}${u.elite ? '<span class="star">★</span>' : ""}</span></div>${eqTxt}`
      : `<div class="ed-bcell-empty">${t.terrain_kind === "obstacle" ? "障碍" : "空"}</div>`;
    const topRight = u ? `<span class="facing-pill facing-pill-xs">${escHtml(arr)}</span>` : `<span>${escHtml(TERRAIN_TAG[t.terrain_kind] || "G")}</span>`;
    return `<div class="ed-bcell t-${escHtml(t.terrain_kind)}${u ? " has-unit" : ""}${isTgt ? " is-target" : ""}" data-xy="${key}" onclick="setEdTarget({kind:'board',col:${t.col},row:${t.row}},'op')" oncontextmenu="event.preventDefault();removeEdBoardAt(${t.col},${t.row})" ondragover="onEdSlotDragOver(event,this)" ondragleave="onEdSlotDragLeave(this)" ondrop="onEdBoardDrop(event,${t.col},${t.row},this)">` +
      `<div class="ed-bcell-top"><span>${t.col},${t.row}</span>${topRight}</div>${unitHtml}</div>`;
  }).join("");
  renderEdBoardInspector();
}

function renderEdBoardInspector() {
  const box = byId("edBoardInspector");
  if (!box) return;
  if (edTarget.kind !== "board" && edTarget.kind !== "board_eq") {
    box.innerHTML = `<span class="muted-note">当前正在编辑其他区域（棋盘已记 ${edBoardItems.length} 人）；点击上方任意棋盘格可切回编辑场上干员。</span>`;
    return;
  }
  const { col, row } = edTarget;
  const u = edBoardItems.find(x => x.col === col && x.row === row) || null;
  if (!u) {
    box.innerHTML = `<span>已选空位 <b class="tnum">(${col},${row})</b> — 直接在下方分类库点击任意干员即可填入此格</span>` +
      `<button type="button" class="btn btn-xs btn-sync" onclick="setEdTarget({kind:'board',col:${col},row:${row}},'op')">从下方选干员</button>`;
    return;
  }
  const fBtn = (dir, sym) => `<button type="button" class="facing-btn${(u.facing || "right") === dir ? " active" : ""}" onclick="patchEdBoardAt(${col},${row},{facing:'${dir}'})">${sym}</button>`;
  const eqPills = (u.equips || []).map((eq, i) =>
    `<span class="ed-eq-pill">${escHtml(eq)}<button type="button" aria-label="卸下${escHtml(eq)}" onclick="removeEdBoardEquipAt(${col},${row},${i})">×</button></span>`
  ).join("");
  const addEqBtn = (u.equips || []).length < 2
    ? `<button type="button" class="btn btn-xs${edTarget.kind === "board_eq" ? " btn-sync" : ""}" onclick="setEdTarget({kind:'board_eq',col:${col},row:${row}},'eq')">+ 选装备</button>`
    : "";
  box.innerHTML = `<div class="inspector-ident">${renderAvatarHtml(u.name, "sm")}<b>${escHtml(u.name)}</b><span class="tnum inspector-coord">(${col},${row})</span></div>` +
    `<div class="inspector-controls">` +
    `<span class="facing-group">${fBtn("left", "←")}${fBtn("up", "↑")}${fBtn("down", "↓")}${fBtn("right", "→")}</span>` +
    `<label class="inline-check"><input type="checkbox" ${u.elite ? "checked" : ""} onchange="patchEdBoardAt(${col},${row},{elite:this.checked})" /> ★ 精锐</label>` +
    `<span class="inspector-group">${eqPills}${addEqBtn}</span>` +
    `<button type="button" class="btn btn-xs" onclick="setEdTarget({kind:'board',col:${col},row:${row}},'op')">换人</button>` +
    `<button type="button" class="btn btn-xs btn-danger" onclick="removeEdBoardAt(${col},${row})">移出</button>` +
    `</div>`;
}

function setEdBoardUnitAt(col, row, opName) {
  const idx = edBoardItems.findIndex(x => x.col === col && x.row === row);
  if (idx >= 0) {
    edBoardItems[idx] = { ...edBoardItems[idx], name: opName };
  } else {
    edBoardItems.push({ col, row, name: opName, elite: false, facing: "right", equips: [] });
  }
  edBoardTouched = true;
  setMemEditorDirty(true);
  const nEl = byId("edBoardName"); if (nEl) nEl.value = opName;
  renderEdBoardList();
  renderEdMiniBoard();
}

function patchEdBoardAt(col, row, patch) {
  const u = edBoardItems.find(x => x.col === col && x.row === row);
  if (!u) return;
  Object.assign(u, patch);
  edBoardTouched = true;
  setMemEditorDirty(true);
  const eEl = byId("edBoardElite"); if (eEl) eEl.checked = Boolean(u.elite);
  const fEl = byId("edBoardFacing"); if (fEl) { fEl.value = u.facing || "right"; syncCustomSelect(fEl); }
  const qEl = byId("edBoardEquips"); if (qEl) qEl.value = (u.equips || []).join(", ");
  renderEdBoardList();
  renderEdMiniBoard();
}

function addEdBoardEquipAt(col, row, eqName) {
  const u = edBoardItems.find(x => x.col === col && x.row === row);
  if (!u) { showToast(`(${col},${row}) 暂无干员，请先选干员再穿装备`); return; }
  const arr = Array.isArray(u.equips) ? [...u.equips] : [];
  if (arr.length >= 2) { showToast(`「${u.name}」最多穿戴 2 件装备，请先点 × 卸下一件`); return; }
  arr.push(eqName);
  patchEdBoardAt(col, row, { equips: arr });
}

function removeEdBoardEquipAt(col, row, eqIdx) {
  const u = edBoardItems.find(x => x.col === col && x.row === row);
  if (!u || !Array.isArray(u.equips)) return;
  const arr = u.equips.filter((_, i) => i !== eqIdx);
  patchEdBoardAt(col, row, { equips: arr });
}

function removeEdBoardAt(col, row) {
  const before = edBoardItems.length;
  edBoardItems = edBoardItems.filter(x => !(x.col === col && x.row === row));
  if (edBoardItems.length !== before) {
    edBoardTouched = true;
    setMemEditorDirty(true);
    if (edTarget.kind === "board_eq" && edTarget.col === col && edTarget.row === row) {
      edTarget = { kind: "board", col, row };
      edPickerKind = "op";
    }
    renderEdBoardList();
    renderEdMiniBoard();
    renderEdTargetHighlight();
  }
}

function syncEdBenchTextFromSlots(markTouched) {
  const el = byId("edBenchInput");
  if (el) {
    const parts = [];
    edBenchSlots.forEach((it, idx) => {
      if (it && it.name) parts.push(`${idx}:${it.name}${it.elite ? "★" : ""}`);
    });
    el.value = parts.join(", ");
  }
  if (markTouched) {
    edBenchTouched = true;
    setMemEditorDirty(true);
  }
}

function syncEdBenchFromText() {
  const raw = String((byId("edBenchInput") || {}).value || "").trim();
  const next = Array.from({ length: 10 }, () => null);
  if (raw) {
    raw.split(/[,，]+/).forEach((tok, idx) => {
      const s = tok.trim();
      if (!s) return;
      const ci = s.indexOf(":") >= 0 ? s.indexOf(":") : s.indexOf("：");
      let slot = idx;
      let rnm = s;
      if (ci > 0 && /^\d+$/.test(s.slice(0, ci).trim())) {
        slot = parseInt(s.slice(0, ci).trim(), 10);
        rnm = s.slice(ci + 1).trim();
      }
      const elite = rnm.endsWith("★");
      const nm = elite ? rnm.slice(0, -1).trim() : rnm;
      if (nm && slot >= 0 && slot < 10) next[slot] = { name: nm, elite };
    });
  }
  edBenchSlots = next;
  renderEdVisualBench();
}

function renderEdVisualBench() {
  const box = byId("edVisualBenchGrid");
  if (!box) return;
  box.innerHTML = edBenchSlots.map((it, s) => {
    const isTgt = edTarget.kind === "bench" && edTarget.slot === s;
    const acts = it
      ? `<span class="ed-vslot-acts"><button type="button" class="${it.elite ? "is-star" : ""}" title="切换精锐★" onclick="event.stopPropagation();toggleEdBenchElite(${s})">★</button><button type="button" title="清空" onclick="event.stopPropagation();clearEdBenchSlot(${s})">×</button></span>`
      : "";
    const body = it
      ? `<div class="ed-vslot-body">${renderAvatarHtml(it.name, "sm")}<span>${escHtml(it.name)}</span></div>`
      : '<div class="ed-vslot-body is-empty">空槽</div>';
    return `<div class="ed-vslot${it ? " occ" : ""}${isTgt ? " is-target" : ""}" data-slot="${s}" onclick="setEdTarget({kind:'bench',slot:${s}},'op')" oncontextmenu="event.preventDefault();clearEdBenchSlot(${s})" ondragover="onEdSlotDragOver(event,this)" ondragleave="onEdSlotDragLeave(this)" ondrop="onEdBenchDrop(event,${s},this)">` +
      `<div class="ed-vslot-top"><span>#${s}</span>${acts}</div>${body}</div>`;
  }).join("");
}

function toggleEdBenchElite(slot) {
  if (!edBenchSlots[slot]) return;
  edBenchSlots[slot].elite = !edBenchSlots[slot].elite;
  syncEdBenchTextFromSlots(true);
  renderEdVisualBench();
}

function clearEdBenchSlot(slot) {
  if (!edBenchSlots[slot]) return;
  edBenchSlots[slot] = null;
  syncEdBenchTextFromSlots(true);
  renderEdVisualBench();
}

function clearEdVisualBench() {
  edBenchSlots = Array.from({ length: 10 }, () => null);
  syncEdBenchTextFromSlots(true);
  renderEdVisualBench();
}

function syncEdEquipTextFromSlots(markTouched) {
  const el = byId("edEquipInput");
  if (el) {
    const parts = [];
    edEquipSlots.forEach((it, idx) => {
      if (it && it.name) parts.push(`${idx}:${it.name}${it.elite ? "★" : ""}`);
    });
    el.value = parts.join(", ");
  }
  if (markTouched) {
    edEquipTouched = true;
    setMemEditorDirty(true);
  }
}

function syncEdEquipFromText() {
  const raw = String((byId("edEquipInput") || {}).value || "").trim();
  const next = Array.from({ length: 5 }, () => null);
  if (raw) {
    raw.split(/[,，]+/).forEach((tok, idx) => {
      const s = tok.trim();
      if (!s) return;
      const ci = s.indexOf(":") >= 0 ? s.indexOf(":") : s.indexOf("：");
      let slot = idx;
      let rnm = s;
      if (ci > 0 && /^\d+$/.test(s.slice(0, ci).trim())) {
        slot = parseInt(s.slice(0, ci).trim(), 10);
        rnm = s.slice(ci + 1).trim();
      }
      const elite = rnm.endsWith("★");
      const nm = elite ? rnm.slice(0, -1).trim() : rnm;
      if (nm && slot >= 0 && slot < 5) next[slot] = { name: nm, elite };
    });
  }
  edEquipSlots = next;
  renderEdVisualEquip();
}

function renderEdVisualEquip() {
  const box = byId("edVisualEquipGrid");
  if (!box) return;
  box.innerHTML = edEquipSlots.map((it, s) => {
    const isTgt = edTarget.kind === "equip" && edTarget.slot === s;
    const acts = it
      ? `<span class="ed-vslot-acts"><button type="button" title="清空" onclick="event.stopPropagation();clearEdEquipSlot(${s})">×</button></span>`
      : "";
    const body = it
      ? `<div class="ed-vslot-body is-eq-name"><span title="${escHtml(it.name)}">${escHtml(it.name)}</span></div>`
      : '<div class="ed-vslot-body is-empty">空</div>';
    return `<div class="ed-vslot is-eq${it ? " occ" : ""}${isTgt ? " is-target" : ""}" data-slot="${s}" onclick="setEdTarget({kind:'equip',slot:${s}},'eq')" oncontextmenu="event.preventDefault();clearEdEquipSlot(${s})" ondragover="onEdSlotDragOver(event,this)" ondragleave="onEdSlotDragLeave(this)" ondrop="onEdEquipDrop(event,${s},this)">` +
      `<div class="ed-vslot-top"><span>#${s}</span>${acts}</div>${body}</div>`;
  }).join("");
}

function clearEdEquipSlot(slot) {
  if (!edEquipSlots[slot]) return;
  edEquipSlots[slot] = null;
  syncEdEquipTextFromSlots(true);
  renderEdVisualEquip();
}

function clearEdVisualEquip() {
  edEquipSlots = Array.from({ length: 5 }, () => null);
  syncEdEquipTextFromSlots(true);
  renderEdVisualEquip();
}

function refreshEdShopPreview(slot) {
  const pv = byId(`edShop${slot}Preview`);
  if (!pv) return;
  const nm = String((byId(`edShop${slot}Name`) || {}).value || "").trim();
  const bought = Boolean((byId(`edShop${slot}Bought`) || {}).checked);
  if (bought || !nm) {
    pv.innerHTML = `<span class="ed-shop-empty-lbl">${bought ? "已买/空" : "未填"}</span>`;
  } else if (opByName.has(nm)) {
    pv.innerHTML = `${renderAvatarHtml(nm, "sm")}<span class="ellipsis-text ed-shop-op-lbl">${escHtml(nm)}</span>`;
  } else if (equipByName.has(nm)) {
    pv.innerHTML = `<span class="ellipsis-text ed-shop-eq-lbl">[装] ${escHtml(nm)}</span>`;
  } else {
    pv.innerHTML = `<span class="ellipsis-text">${escHtml(nm)}</span>`;
  }
}

function pickEdItem(kind, name) {
  const autoAdv = Boolean((byId("chkEdAutoAdvance") || {}).checked);
  if (kind === "op") {
    if (edTarget.kind === "board" || edTarget.kind === "board_eq") {
      setEdBoardUnitAt(edTarget.col, edTarget.row, name);
      edTarget = { kind: "board", col: edTarget.col, row: edTarget.row };
      renderEdTargetHighlight();
    } else if (edTarget.kind === "bench") {
      edBenchSlots[edTarget.slot] = { name, elite: false };
      syncEdBenchTextFromSlots(true);
      if (autoAdv) {
        const nextEmpty = edBenchSlots.findIndex((x, i) => i > edTarget.slot && !x);
        if (nextEmpty >= 0) edTarget = { kind: "bench", slot: nextEmpty };
      }
      renderEdVisualBench();
      renderEdTargetHighlight();
    } else if (edTarget.kind === "shop") {
      const op = opByName.get(name);
      const nEl = byId(`edShop${edTarget.slot}Name`);
      const cEl = byId(`edShop${edTarget.slot}Cost`);
      const bEl = byId(`edShop${edTarget.slot}Bought`);
      if (nEl) nEl.value = name;
      if (cEl && op) cEl.value = String(op.tier);
      if (bEl) bEl.checked = false;
      edShopTouched = true;
      setMemEditorDirty(true);
      refreshEdShopPreview(edTarget.slot);
      if (autoAdv) {
        for (let s = edTarget.slot + 1; s < 6; s++) {
          const sn = String((byId(`edShop${s}Name`) || {}).value || "").trim();
          if (!sn) { edTarget = { kind: "shop", slot: s }; break; }
        }
      }
      renderEdTargetHighlight();
    } else {
      showToast("当前选中的是装备槽，请先切到棋盘/整备/商店格，或点上方「选装备」");
    }
  } else {
    if (edTarget.kind === "board_eq" || edTarget.kind === "board") {
      addEdBoardEquipAt(edTarget.col, edTarget.row, name);
    } else if (edTarget.kind === "equip") {
      edEquipSlots[edTarget.slot] = { name, elite: false };
      syncEdEquipTextFromSlots(true);
      if (autoAdv) {
        const nextEmpty = edEquipSlots.findIndex((x, i) => i > edTarget.slot && !x);
        if (nextEmpty >= 0) edTarget = { kind: "equip", slot: nextEmpty };
      }
      renderEdVisualEquip();
      renderEdTargetHighlight();
    } else if (edTarget.kind === "shop") {
      const eq = equipByName.get(name);
      const nEl = byId(`edShop${edTarget.slot}Name`);
      const cEl = byId(`edShop${edTarget.slot}Cost`);
      const bEl = byId(`edShop${edTarget.slot}Bought`);
      if (nEl) nEl.value = name;
      if (cEl && eq) cEl.value = String(eq.tier);
      if (bEl) bEl.checked = false;
      edShopTouched = true;
      setMemEditorDirty(true);
      refreshEdShopPreview(edTarget.slot);
      if (autoAdv) {
        for (let s = edTarget.slot + 1; s < 6; s++) {
          const sn = String((byId(`edShop${s}Name`) || {}).value || "").trim();
          if (!sn) { edTarget = { kind: "shop", slot: s }; break; }
        }
      }
      renderEdTargetHighlight();
    } else {
      showToast("当前选中的是整备区干员槽，请先点装备槽或棋盘格位");
    }
  }
}

function onEdBoardDragStart(ev, col, row) {
  const u = edBoardItems.find(x => x.col === col && x.row === row);
  if (!u) { ev.preventDefault(); return; }
  edDragPayload = { source: "ed_board", name: u.name, fromCol: col, fromRow: row };
  if (ev.dataTransfer) { ev.dataTransfer.effectAllowed = "move"; ev.dataTransfer.setData("text/plain", u.name); }
}

function onEdPickerDragStart(ev, kind, name) {
  edDragPayload = { source: kind === "eq" ? "ed_pick_eq" : "ed_pick_op", name };
  if (ev.dataTransfer) { ev.dataTransfer.effectAllowed = "copy"; ev.dataTransfer.setData("text/plain", name); }
}

function onEdSlotDragOver(ev, el) {
  if (!edDragPayload) return;
  ev.preventDefault();
  if (el && !el.classList.contains("drag-over")) el.classList.add("drag-over");
}

function onEdSlotDragLeave(el) {
  if (el) el.classList.remove("drag-over");
}

function onEdBoardDrop(ev, col, row, el) {
  ev.preventDefault();
  if (el) el.classList.remove("drag-over");
  const pl = edDragPayload;
  edDragPayload = null;
  if (!pl || !pl.name) return;
  if (pl.source === "ed_board") {
    if (pl.fromCol === col && pl.fromRow === row) return;
    const src = edBoardItems.find(x => x.col === pl.fromCol && x.row === pl.fromRow);
    if (!src) return;
    const dst = edBoardItems.find(x => x.col === col && x.row === row);
    if (dst) { dst.col = pl.fromCol; dst.row = pl.fromRow; }
    src.col = col;
    src.row = row;
    edBoardTouched = true;
    setMemEditorDirty(true);
    edTarget = { kind: "board", col, row };
    renderEdBoardList();
    renderEdMiniBoard();
    renderEdTargetHighlight();
  } else if (pl.source === "ed_pick_op") {
    edTarget = { kind: "board", col, row };
    setEdBoardUnitAt(col, row, pl.name);
    renderEdTargetHighlight();
  } else if (pl.source === "ed_pick_eq") {
    edTarget = { kind: "board_eq", col, row };
    addEdBoardEquipAt(col, row, pl.name);
    renderEdTargetHighlight();
  }
}

function onEdBenchDrop(ev, slot, el) {
  ev.preventDefault();
  if (el) el.classList.remove("drag-over");
  const pl = edDragPayload;
  edDragPayload = null;
  if (!pl || pl.source !== "ed_pick_op") return;
  edBenchSlots[slot] = { name: pl.name, elite: false };
  syncEdBenchTextFromSlots(true);
  edTarget = { kind: "bench", slot };
  renderEdVisualBench();
  renderEdTargetHighlight();
}

function onEdEquipDrop(ev, slot, el) {
  ev.preventDefault();
  if (el) el.classList.remove("drag-over");
  const pl = edDragPayload;
  edDragPayload = null;
  if (!pl || pl.source !== "ed_pick_eq") return;
  edEquipSlots[slot] = { name: pl.name, elite: false };
  syncEdEquipTextFromSlots(true);
  edTarget = { kind: "equip", slot };
  renderEdVisualEquip();
  renderEdTargetHighlight();
}

function onEdShopDrop(ev, slot, el) {
  ev.preventDefault();
  if (el) el.classList.remove("drag-over");
  const pl = edDragPayload;
  edDragPayload = null;
  if (!pl || (pl.source !== "ed_pick_op" && pl.source !== "ed_pick_eq")) return;
  edTarget = { kind: "shop", slot };
  pickEdItem(pl.source === "ed_pick_eq" ? "eq" : "op", pl.name);
}

function renderEdVisualPicker() {
  if (activeMainTab !== "editor") return;
  const dimWrap = byId("edPickerDimTabs");
  const poolWrap = byId("edPickerPoolFilter");
  const subBar = byId("edPickerSubBar");
  const scroll = byId("edPickerScroll");
  if (!dimWrap || !subBar || !scroll) return;

  document.querySelectorAll("#edPickerKindTabs .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.kind === edPickerKind));
  if (poolWrap) poolWrap.style.display = edPickerKind === "op" ? "" : "none";
  const q = String((byId("inpEdPickerSearch") || {}).value || "").trim().toLowerCase();

  if (edPickerKind === "op") {
    const dims = [["core", "按核心阵营"], ["profession", "按职业"], ["tier", "按阶数"], ["extra", "按次要盟约"]];
    dimWrap.innerHTML = dims.map(([k, lbl]) =>
      `<button type="button" class="seg-btn${edPickerOpDim === k ? " active" : ""}" onclick="setEdPickerDim('${k}')">${lbl}</button>`
    ).join("");
    const filtered = allOperators.filter(op => {
      if (edPickerPool === "std" && op.is_diy) return false;
      if (edPickerPool === "diy" && !op.is_diy) return false;
      if (q) {
        const hay = `${op.name} ${op.profession} ${(op.core_covenants || []).join(" ")} ${(op.additional_covenants || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    const grouped = new Map();
    getOrderedDimKeys(edPickerOpDim).forEach(k => grouped.set(k, []));
    filtered.forEach(op => {
      getOpCategoriesForDim(op, edPickerOpDim).forEach(cat => {
        if (!grouped.has(cat)) grouped.set(cat, []);
        grouped.get(cat).push(op);
      });
    });
    const keys = [...grouped.keys()].filter(k => (grouped.get(k) || []).length > 0);
    if (edPickerSubCat !== "all" && !keys.includes(edPickerSubCat)) edPickerSubCat = "all";
    subBar.innerHTML = [`<button type="button" class="cat-pill${edPickerSubCat === "all" ? " active" : ""}" onclick='setEdPickerSubCat("all")'>全部 <span class="cnt tnum">${filtered.length}</span></button>`]
      .concat(keys.map(k => `<button type="button" class="cat-pill${edPickerSubCat === k ? " active" : ""}" onclick='setEdPickerSubCat(${jsAttr(k)})'>${escHtml(k)} <span class="cnt tnum">${grouped.get(k).length}</span></button>`))
      .join("");
    if (!filtered.length) {
      scroll.innerHTML = '<div class="ed-picker-empty">未找到匹配干员，请清空搜索词或放宽卡池筛选</div>';
      return;
    }
    const renderKeys = edPickerSubCat === "all" ? keys : [edPickerSubCat];
    scroll.innerHTML = renderKeys.map(k => {
      const list = (grouped.get(k) || []).slice().sort((a, b) => (a.tier - b.tier) || a.name.localeCompare(b.name, "zh-CN"));
      const tiles = list.map(op => {
        const sj = jsAttr(op.name);
        return `<button type="button" class="ed-pick-tile" data-tier="${op.tier}" draggable="true" title="点击填入当前目标，或直接拖到棋盘/整备/商店格" onclick='pickEdItem("op",${sj})' ondragstart='onEdPickerDragStart(event,"op",${sj})'>` +
          `${renderAvatarHtml(op.name, "sm")}<span class="ed-pick-info"><span class="ed-pick-name">${escHtml(op.name)}${op.is_diy ? ' <small class="diy-mark">自</small>' : ""}</span><span class="ed-pick-sub tnum">${op.tier}阶·${escHtml(op.profession)}</span></span></button>`;
      }).join("");
      return `<section class="op-group op-group-compact"><div class="op-group-hdr"><span>${escHtml(k)}</span><small class="tnum">${list.length} 名</small></div><div class="ed-pick-grid">${tiles}</div></section>`;
    }).join("");
  } else {
    const dims = [["role", "按装备类型"], ["tier", "按阶数"]];
    dimWrap.innerHTML = dims.map(([k, lbl]) =>
      `<button type="button" class="seg-btn${edPickerEqDim === k ? " active" : ""}" onclick="setEdPickerDim('${k}')">${lbl}</button>`
    ).join("");
    const filtered = allEquipments.filter(eq => {
      if (!q) return true;
      return `${eq.name} ${eq.role_cn} ${eq.stat_tag}`.toLowerCase().includes(q);
    });
    const order = edPickerEqDim === "tier"
      ? ["1阶", "2阶", "3阶", "4阶", "5阶", "6阶"]
      : ["输出装", "坦装", "功能/神器"];
    const grouped = new Map();
    order.forEach(k => grouped.set(k, []));
    filtered.forEach(eq => {
      const k = edPickerEqDim === "tier" ? `${eq.tier}阶` : (eq.role_cn || "功能/神器");
      if (!grouped.has(k)) grouped.set(k, []);
      grouped.get(k).push(eq);
    });
    const keys = [...grouped.keys()].filter(k => (grouped.get(k) || []).length > 0);
    if (edPickerSubCat !== "all" && !keys.includes(edPickerSubCat)) edPickerSubCat = "all";
    subBar.innerHTML = [`<button type="button" class="cat-pill${edPickerSubCat === "all" ? " active" : ""}" onclick='setEdPickerSubCat("all")'>全部 <span class="cnt tnum">${filtered.length}</span></button>`]
      .concat(keys.map(k => `<button type="button" class="cat-pill${edPickerSubCat === k ? " active" : ""}" onclick='setEdPickerSubCat(${jsAttr(k)})'>${escHtml(k)} <span class="cnt tnum">${grouped.get(k).length}</span></button>`))
      .join("");
    if (!filtered.length) {
      scroll.innerHTML = '<div class="ed-picker-empty">未找到匹配装备</div>';
      return;
    }
    const renderKeys = edPickerSubCat === "all" ? keys : [edPickerSubCat];
    scroll.innerHTML = renderKeys.map(k => {
      const list = (grouped.get(k) || []).slice().sort((a, b) => (a.tier - b.tier) || a.name.localeCompare(b.name, "zh-CN"));
      const tiles = list.map(eq => {
        const sj = jsAttr(eq.name);
        return `<button type="button" class="ed-pick-tile" data-tier="${eq.tier}" draggable="true" title="点击填入当前目标，或拖到装备槽/干员格" onclick='pickEdItem("eq",${sj})' ondragstart='onEdPickerDragStart(event,"eq",${sj})'>` +
          `<span class="ed-pick-info"><span class="ed-pick-name">${escHtml(eq.name)}</span><span class="ed-pick-sub tnum">${eq.tier}阶 · ${escHtml(eq.stat_tag || eq.role_cn)}</span></span></button>`;
      }).join("");
      return `<section class="op-group op-group-compact"><div class="op-group-hdr"><span>${escHtml(k)}</span><small class="tnum">${list.length} 件</small></div><div class="ed-pick-grid">${tiles}</div></section>`;
    }).join("");
  }
  renderEdTargetHighlight();
}

function renderEdAllVisual() {
  initMemEditor();
  renderEdLayerQuickBar();
  renderEdMiniBoard();
  renderEdVisualBench();
  renderEdVisualEquip();
  for (let s = 0; s < 6; s++) refreshEdShopPreview(s);
  renderEdVisualPicker();
}

function renderEdBoardList() {
  const box = byId("edBoardList");
  if (!box) return;
  if (!edBoardItems.length) {
    box.innerHTML = '<span class="muted-note">暂无待提交棋盘干员条目</span>';
    return;
  }
  box.innerHTML = edBoardItems.map((u, idx) => {
    const eq = (u.equips || []).length ? ` [${u.equips.join("+")}]` : "";
    const txt = `(${u.col},${u.row}) ${u.name}${u.elite ? "★" : ""}${facingArrow(u.facing)}${eq}`;
    return `<span class="mem-chip is-clickable${u.elite ? " elite" : ""}" title="点击带入编辑" onclick="pickEditorBoardIndex(${idx})">${escHtml(txt)}</span>`;
  }).join("");
}

function pickEditorBoardIndex(idx) {
  const item = edBoardItems[idx];
  if (!item) return;
  byId("edBoardCol").value = item.col;
  byId("edBoardRow").value = item.row;
  byId("edBoardName").value = item.name;
  byId("edBoardElite").checked = Boolean(item.elite);
  const fEl = byId("edBoardFacing");
  fEl.value = item.facing || "right";
  syncCustomSelect(fEl);
  byId("edBoardEquips").value = (item.equips || []).join(", ");
}

function upsertEditorBoardCell() {
  const col = parseInt(byId("edBoardCol").value, 10);
  const row = parseInt(byId("edBoardRow").value, 10);
  const name = String(byId("edBoardName").value || "").trim();
  const elite = Boolean(byId("edBoardElite").checked);
  const facing = String(byId("edBoardFacing").value || "right").trim();
  const equips = String(byId("edBoardEquips").value || "")
    .split(/[,，、]+/).map(x => x.trim()).filter(Boolean).slice(0, 2);
  if (!Number.isFinite(col) || col < 0 || col >= 7 || !Number.isFinite(row) || row < 0 || row >= 4) {
    showToast("棋盘坐标超出范围（列 0 到 6，行 0 到 3）");
    return;
  }
  if (!name) { showToast("请输入干员名称后再添加"); return; }
  edBoardItems = edBoardItems.filter(x => !(x.col === col && x.row === row));
  edBoardItems.push({ col, row, name, elite, facing, equips });
  edBoardTouched = true;
  setMemEditorDirty(true);
  renderEdBoardList();
  renderEdMiniBoard();
}

function removeEditorBoardCell() {
  const col = parseInt(byId("edBoardCol").value, 10);
  const row = parseInt(byId("edBoardRow").value, 10);
  edBoardItems = edBoardItems.filter(x => !(x.col === col && x.row === row));
  edBoardTouched = true;
  setMemEditorDirty(true);
  renderEdBoardList();
  renderEdMiniBoard();
}

function loadMemoryToEditor(manualTrigger) {
  initMemEditor();
  const mem = latestAiMemory;
  if (!mem) {
    if (manualTrigger) showToast("暂无可载入的 AI 记忆快照");
    return;
  }
  const ocr = mem.ocr || {};
  const match = mem.match || {};
  const shadow = mem.shadow || {};
  const setVal = (id, val) => {
    const el = byId(id);
    if (el) {
      el.value = (val !== undefined && val !== null) ? String(val) : "";
      if (el.tagName === "SELECT") syncCustomSelect(el);
    }
  };
  setVal("edRound", ocr.round);
  setVal("edMoney", ocr.money);
  setVal("edLevel", ocr.level);
  setVal("edHp", ocr.hp);
  setVal("edDeployCap", shadow.deploy_cap);
  setVal("edUpgradeCost", ocr.upgrade_cost_synced !== undefined ? ocr.upgrade_cost_synced : ocr.upgrade_cost);
  setVal("edRefreshCost", ocr.refresh_cost);
  setVal("edFreeRefreshes", ocr.free_refreshes);
  const frz = byId("edFrozen");
  const frzChecked = Boolean(ocr.frozen);
  if (frz) frz.checked = frzChecked;
  edFrozenBaseline = frzChecked;
  edFrozenTouched = false;
  setVal("edStrategyId", match.strategy_id || "");
  setVal("edMapId", match.map_locked === false ? "" : (match.map_id || ""));
  const layObj = match.layers || ocr.covenant_layers || {};
  const layText = Object.entries(layObj).map(([k, v]) => `${k}:${v}`).join(", ");
  setVal("edLayers", layText);
  edLayersBaseline = layText.trim();
  edLayersTouched = false;

  edBoardItems = [];
  (Array.isArray(mem.board && mem.board.cells) ? mem.board.cells : []).forEach(c => {
    const nm = c.name || c.live_unit || "";
    if ((c.live_occupied || nm) && nm) {
      edBoardItems.push({
        col: Number(c.col) || 0,
        row: Number(c.row) || 0,
        name: nm,
        elite: Boolean(c.elite !== undefined && c.elite !== null ? c.elite : c.live_elite),
        facing: c.facing || c.live_facing || "right",
        equips: Array.isArray(c.equips) ? [...c.equips] : [],
      });
    }
  });
  renderEdBoardList();

  const benchParts = (Array.isArray(mem.bench_slots) ? mem.bench_slots : [])
    .filter(b => b.name || b.tracked_name)
    .map(b => `${b.slot}:${b.name || b.tracked_name}${b.elite ? "★" : ""}`);
  setVal("edBenchInput", benchParts.join(", "));

  const eqParts = (Array.isArray(mem.equip_slots) ? mem.equip_slots : [])
    .filter(e => e.inspected_name || e.name)
    .map(e => `${e.slot}:${e.inspected_name || e.name}`);
  setVal("edEquipInput", eqParts.join(", "));

  const memShopArr = Array.isArray(mem.shop) ? mem.shop : [];
  for (let s = 0; s < 6; s++) {
    const sc = memShopArr.find(x => Number(x.slot) === s) || {};
    const nm = sc.name || sc.synced_name || sc.ocr_name || "";
    const cost = sc.cost !== undefined && sc.cost !== null ? sc.cost : (sc.synced_price !== undefined && sc.synced_price !== null ? sc.synced_price : sc.ocr_price);
    setVal(`edShop${s}Name`, sc.bought ? "" : nm);
    setVal(`edShop${s}Cost`, cost);
    const chk = byId(`edShop${s}Bought`);
    if (chk) chk.checked = Boolean(sc.bought);
  }

  edBoardTouched = false;
  edBenchTouched = false;
  edEquipTouched = false;
  edShopTouched = false;
  _captureEdScalarBaselinesFromDom();
  syncEdBenchFromText();
  syncEdEquipFromText();
  renderEdAllVisual();
  memEditorLoadedOnce = true;
  setMemEditorDirty(false);
  if (manualTrigger) showToast("已从当前快照载入全部记忆字段");
}

function _parseIntOrNull(id) {
  const el = byId(id);
  if (!el) return null;
  const s = String(el.value || "").trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? Math.trunc(n) : s;
}

async function submitMemoryOverride(triggerPredict) {
  initMemEditor();
  const ocrPatch = {};
  const scalarIntMap = [
    ["edRound", "round"],
    ["edMoney", "money"],
    ["edLevel", "level"],
    ["edHp", "hp"],
    ["edDeployCap", "deploy_cap"],
    ["edUpgradeCost", "upgrade_cost"],
    ["edRefreshCost", "refresh_cost"],
    ["edFreeRefreshes", "free_refreshes"],
  ];
  scalarIntMap.forEach(([domId, patchKey]) => {
    if (!_isEdScalarChanged(domId)) return;
    const val = _parseIntOrNull(domId);
    if (val !== null) ocrPatch[patchKey] = val;
  });
  const frzEl = byId("edFrozen");
  if (frzEl && (edFrozenTouched || (edFrozenBaseline !== null && Boolean(frzEl.checked) !== edFrozenBaseline))) {
    ocrPatch.frozen = Boolean(frzEl.checked);
  }

  const matchPatch = {};
  if (_isEdScalarChanged("edStrategyId")) {
    const stVal = String((byId("edStrategyId") || {}).value || "").trim();
    if (stVal) matchPatch.strategy_id = stVal;
  }
  if (_isEdScalarChanged("edMapId")) {
    const mpVal = String((byId("edMapId") || {}).value || "").trim();
    if (mpVal) {
      matchPatch.map_id = mpVal;
      const selMapEl = byId("selMap");
      if (selMapEl && selMapEl.value !== mpVal) {
        selMapEl.value = mpVal;
        syncCustomSelect(selMapEl);
      }
    }
  }
  const layStr = String((byId("edLayers") || {}).value || "").trim();
  const layersChanged = edLayersTouched || layStr !== edLayersBaseline;
  if (layersChanged) {
    if (layStr) {
      const layMap = {};
      const badTokens = [];
      const unknownCovs = [];
      const validCovSet = allCovenants.length ? new Set(allCovenants) : new Set(DEFAULT_ALL_COVENANTS);
      layStr.split(/[,，]+/).forEach(rawTok => {
        const tok = rawTok.trim();
        if (!tok) return;
        const idx = tok.indexOf(":") >= 0 ? tok.indexOf(":") : tok.indexOf("：");
        if (idx <= 0) { badTokens.push(tok); return; }
        const k = tok.slice(0, idx).trim();
        const vRaw = tok.slice(idx + 1).trim();
        if (!k || !/^[+-]?\d+$/.test(vRaw)) { badTokens.push(tok); return; }
        const v = parseInt(vRaw, 10);
        if (!Number.isFinite(v) || v < 0) { badTokens.push(tok); return; }
        if (!validCovSet.has(k)) { unknownCovs.push(k); return; }
        layMap[k] = v;
      });
      if (badTokens.length || unknownCovs.length) {
        const errs = [];
        if (badTokens.length) errs.push(`格式非法（需为 盟约:非负整数）：${badTokens.join("、")}`);
        if (unknownCovs.length) errs.push(`未知盟约名：${unknownCovs.join("、")}`);
        showToast(`盟约层数校验失败：${errs.join("；")}`);
        return;
      }
      if (Object.keys(layMap).length) {
        matchPatch.layers = layMap;
        matchPatch.layers_replace = true;
      }
    } else if (edLayersBaseline) {
      matchPatch.layers = {};
      matchPatch.layers_replace = true;
    }
  }

  const patch = {};
  if (Object.keys(ocrPatch).length) patch.ocr = ocrPatch;
  if (Object.keys(matchPatch).length) patch.match = matchPatch;
  if (edBoardTouched) patch.board = edBoardItems.map(u => ({ ...u }));
  if (edBenchTouched) {
    const bTxt = String((byId("edBenchInput") || {}).value || "").trim();
    const benchArr = [];
    if (bTxt) {
      bTxt.split(/[,，]+/).forEach((tok, idx) => {
        const s = tok.trim();
        if (!s) return;
        const cIdx = s.indexOf(":") >= 0 ? s.indexOf(":") : s.indexOf("：");
        let slot = idx;
        let rawNm = s;
        if (cIdx > 0 && /^\d+$/.test(s.slice(0, cIdx).trim())) {
          slot = parseInt(s.slice(0, cIdx).trim(), 10);
          rawNm = s.slice(cIdx + 1).trim();
        }
        const elite = rawNm.endsWith("★");
        const name = elite ? rawNm.slice(0, -1).trim() : rawNm;
        if (name) benchArr.push({ slot, name, elite });
      });
    }
    patch.bench = benchArr;
  }
  if (edEquipTouched) {
    const eTxt = String((byId("edEquipInput") || {}).value || "").trim();
    const eqArr = [];
    if (eTxt) {
      eTxt.split(/[,，]+/).forEach((tok, idx) => {
        const s = tok.trim();
        if (!s) return;
        const cIdx = s.indexOf(":") >= 0 ? s.indexOf(":") : s.indexOf("：");
        let slot = idx;
        let rawNm = s;
        if (cIdx > 0 && /^\d+$/.test(s.slice(0, cIdx).trim())) {
          slot = parseInt(s.slice(0, cIdx).trim(), 10);
          rawNm = s.slice(cIdx + 1).trim();
        }
        const elite = rawNm.endsWith("★");
        const name = elite ? rawNm.slice(0, -1).trim() : rawNm;
        if (name) eqArr.push({ slot, name, elite });
      });
    }
    patch.equip_bag = eqArr;
  }
  if (edShopTouched) {
    const shopArr = [];
    for (let s = 0; s < 6; s++) {
      const nm = String((byId(`edShop${s}Name`) || {}).value || "").trim();
      const cRaw = String((byId(`edShop${s}Cost`) || {}).value || "").trim();
      const bought = Boolean((byId(`edShop${s}Bought`) || {}).checked) || !nm;
      const item = { slot: s, name: bought ? "" : nm, bought };
      if (cRaw !== "" && Number.isFinite(Number(cRaw))) item.cost = Math.trunc(Number(cRaw));
      shopArr.push(item);
    }
    patch.shop = shopArr;
    const repEl = byId("edShopReplace");
    if (repEl && repEl.checked) patch.shop_replace = true;
  }

  try {
    const res = await fetch("/api/ai-memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patch,
        trigger_predict: Boolean(triggerPredict),
        predict_config: triggerPredict ? selectedBrainConfig() : undefined,
      }),
    });
    const data = await res.json();
    if ((!res.ok || !data.ok) && !data.saved) {
      showToast(`覆盖失败：${data.error || res.status}`);
      return;
    }
    // 忽略保存前已发出的轮询，避免旧的空快照清掉刚返回的重算结果。
    statusEpoch++;
    setMemEditorDirty(false);
    edBoardTouched = false;
    edBenchTouched = false;
    edEquipTouched = false;
    edShopTouched = false;
    edFrozenTouched = false;
    edLayersTouched = false;
    _captureEdScalarBaselinesFromDom();
    if (frzEl && (ocrPatch.frozen !== undefined || edFrozenBaseline === null)) edFrozenBaseline = Boolean(frzEl.checked);
    if (matchPatch.layers !== undefined) edLayersBaseline = layStr;
    if (data.ai_memory) {
      lastMemSig = data.ai_memory.ts !== undefined && data.ai_memory.ts !== null
        ? String(data.ai_memory.ts)
        : JSON.stringify(data.ai_memory);
      renderAiMemory(data.ai_memory);
    }
    const predBox = byId("memPredictResult");
    if (data.saved && !data.ok) {
      if (predBox) {
        predBox.style.display = "";
        predBox.textContent = data.error;
      }
      showToast(data.error);
      return;
    }
    if (data.predicted_action && predBox) {
      const pa = data.predicted_action;
      const confVal = Number(pa.confidence || 0);
      const confTxt = pa.decision_mode === "model" ? `模型价值 ${confVal.toFixed(3)}`
        : "logit" in pa
        ? (pa.logit == null ? "未推理" : `模型分数 ${Number(pa.logit).toFixed(2)}`)
        : (Number.isFinite(confVal) && confVal >= 0 && confVal <= 1.0)
          ? `置信度 ${(confVal * 100).toFixed(1)}%`
          : `评分 ${Number.isFinite(confVal) ? confVal.toFixed(2) : "0.00"}`;
      predBox.style.display = "";
      predBox.innerHTML = `<b>即时决策重算完成</b>：动作 #${pa.action} · <b>${escHtml(pa.desc || "")}</b>（${confTxt} · ${escHtml(pa.engine || "")}）`;
      const kpiAct = byId("kpiAction");
      if (kpiAct) kpiAct.textContent = pa.desc || `动作#${pa.action}`;
    }
    const chkRst = byId("chkResetMemoryOnStart");
    const idleWarn = (lastTaskStatus === "idle" && chkRst && chkRst.checked)
      ? "（若马上启动想保留此纠正，请先取消勾选「启动前重置记忆」）"
      : "";
    showToast((triggerPredict ? "已应用覆盖并重算决策" : "已覆盖 AI 记忆") + idleWarn);
  } catch (_e) {
    showToast("提交记忆覆盖失败，请检查后台服务");
  }
}

async function clearMemoryOverride() {
  try {
    const res = await fetch("/api/ai-memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patch: { clear_override: true }, trigger_predict: false }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(`解锁失败：${data.error || res.status}`);
      return;
    }
    statusEpoch++;
    edBoardTouched = false;
    edBenchTouched = false;
    edEquipTouched = false;
    edShopTouched = false;
    edFrozenTouched = false;
    edFrozenBaseline = null;
    edLayersTouched = false;
    edLayersBaseline = "";
    edScalarBaselines = Object.create(null);
    edScalarTouched.clear();
    memEditorLoadedOnce = false;
    setMemEditorDirty(false);
    let snap = data.ai_memory || null;
    if (!snap) {
      try {
        const memRes = await fetch("/api/ai-memory");
        const memData = await memRes.json();
        if (memData && !memData.empty) snap = memData;
      } catch (_err) {}
    }
    if (snap) {
      lastMemSig = snap.ts !== undefined && snap.ts !== null ? String(snap.ts) : JSON.stringify(snap);
      renderAiMemory(snap);
      loadMemoryToEditor(false);
      memEditorLoadedOnce = false;
    }
    const predBox = byId("memPredictResult");
    if (predBox) predBox.style.display = "none";
    showToast("已解锁记忆覆盖，恢复自动 OCR 同步");
  } catch (_e) {
    showToast("解锁记忆覆盖请求失败");
  }
}
