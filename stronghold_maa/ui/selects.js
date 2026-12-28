// ── 自定义暗色下拉框（.cselect）与分页/底栏切换控制 ──

let openSelectObserver = null;

function closeAllCustomSelects(exceptWrap = null) {
  openSelectObserver?.disconnect();
  openSelectObserver = null;
  document.querySelectorAll(".cselect.open").forEach(w => {
    if (w === exceptWrap) return;
    w.classList.remove("open", "drop-up");
    const trg = w.querySelector(".cselect-trigger");
    if (trg) trg.setAttribute("aria-expanded", "false");
    const card = w.closest(".card, .preset-bar, .preset-board-panel");
    if (card) card.classList.remove("has-open-select");
  });
}

function syncCustomSelect(sel) {
  if (!sel || !sel._cselect) return;
  const { wrap, trigger, labelEl, menu } = sel._cselect;
  const opts = [...sel.options];
  const curOpt = opts.find(o => o.value === sel.value) || opts[0];
  labelEl.textContent = curOpt ? curOpt.textContent : "";
  trigger.title = labelEl.textContent;
  trigger.disabled = sel.disabled;
  const labelNode = sel.labels && sel.labels[0];
  const rawLabel = labelNode
    ? (labelNode.querySelector("span") ? labelNode.querySelector("span").textContent : labelNode.textContent)
    : (sel.getAttribute("aria-label") || "");
  trigger.setAttribute("aria-label", `${String(rawLabel).trim()} ${labelEl.textContent}`.trim());

  menu.innerHTML = "";
  const appendOptItem = (o) => {
    const item = document.createElement("div");
    item.className = "cselect-item" + (o.value === sel.value ? " active" : "");
    item.dataset.value = o.value;
    item.setAttribute("role", "option");
    item.tabIndex = -1;
    item.setAttribute("aria-selected", String(o.value === sel.value));
    item.textContent = o.textContent;
    item.onclick = (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (o.disabled || sel.disabled) return;
      trigger.focus({ preventScroll: true });
      const changed = sel.value !== o.value;
      sel.value = o.value;
      syncCustomSelect(sel);
      closeAllCustomSelects();
      if (changed) {
        sel.dispatchEvent(new Event("input", { bubbles: true }));
        sel.dispatchEvent(new Event("change", { bubbles: true }));
      }
    };
    menu.appendChild(item);
  };

  [...sel.children].forEach(node => {
    if (node.tagName === "OPTGROUP") {
      const gHdr = document.createElement("div");
      gHdr.className = "cselect-group";
      gHdr.textContent = node.label || "";
      menu.appendChild(gHdr);
      [...node.children].forEach(ch => {
        if (ch.tagName === "OPTION") appendOptItem(ch);
      });
    } else if (node.tagName === "OPTION") {
      appendOptItem(node);
    }
  });
  wrap.classList.toggle("disabled", Boolean(sel.disabled));
}

function enhanceSelect(sel) {
  if (!sel || sel._cselect) return;
  const wrap = document.createElement("div");
  const isInline = (sel.style && sel.style.width === "auto") || sel.classList.contains("sel-inline");
  const isCompact = isInline || Boolean(sel.closest(".ed-field, .preset-bar, .preset-board-panel"));
  wrap.className = "cselect" + (isInline ? " cselect-inline" : "") + (isCompact ? " cselect-compact" : "");
  if (sel.id) wrap.dataset.for = sel.id;

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "cselect-trigger";
  const labelEl = document.createElement("span");
  labelEl.className = "cselect-label";
  const arrowEl = document.createElement("span");
  arrowEl.className = "cselect-arrow";
  arrowEl.setAttribute("aria-hidden", "true");
  arrowEl.textContent = "▾";
  trigger.appendChild(labelEl);
  trigger.appendChild(arrowEl);

  const menu = document.createElement("div");
  menu.className = "cselect-menu";

  sel.parentNode.insertBefore(wrap, sel);
  wrap.appendChild(sel);
  sel.classList.add("cselect-native");
  sel.tabIndex = -1;
  wrap.appendChild(trigger);
  wrap.appendChild(menu);

  sel._cselect = { wrap, trigger, labelEl, menu };
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  menu.setAttribute("role", "listbox");

  wrap.addEventListener("keydown", ev => {
    if (ev.key === "Tab") {
      closeAllCustomSelects();
      return;
    }
    if (ev.key === "Escape" && wrap.classList.contains("open")) {
      ev.preventDefault();
      ev.stopPropagation();
      closeAllCustomSelects();
      trigger.focus();
      return;
    }
    const current = ev.target.closest(".cselect-item");
    if (current && ["Enter", " "].includes(ev.key)) {
      ev.preventDefault();
      current.click();
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(ev.key)) return;
    ev.preventDefault();
    ev.stopPropagation();
    if (!wrap.classList.contains("open")) trigger.click();
    const options = [...menu.querySelectorAll(".cselect-item")];
    if (!options.length) return;
    const i = options.indexOf(current || menu.querySelector(".active"));
    const next = ev.key === "Home"
      ? 0
      : (ev.key === "End" ? options.length - 1 : i + (ev.key === "ArrowUp" ? -1 : 1));
    options[Math.max(0, Math.min(next, options.length - 1))]?.focus();
  });

  function positionMenu(host) {
    if (!wrap.classList.contains("open")) return;
    const rect = trigger.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const bounds = host?.getBoundingClientRect();
    const spaceBelow = Math.min(window.innerHeight, bounds?.bottom ?? Infinity) - rect.bottom;
    const spaceAbove = rect.top - Math.max(0, bounds?.top || 0);
    wrap.classList.toggle("drop-up", spaceBelow < 240 && spaceAbove > spaceBelow);
    const above = wrap.classList.contains("drop-up");
    menu.style.maxHeight = Math.min(300, Math.max(64, (above ? spaceAbove : spaceBelow) - 12)) + "px";
    menu.style.left = "0px";
    const left = Math.max(8, (bounds?.left ?? 0) + 8);
    const right = Math.min(document.documentElement.clientWidth, bounds?.right ?? Infinity) - 12;
    menu.style.maxWidth = Math.min(360, Math.max(rect.width, right - left)) + "px";
    const overflow = rect.left + menu.offsetWidth - right;
    if (overflow > 0) menu.style.left = -Math.min(overflow, Math.max(0, rect.left - left)) + "px";
  }

  trigger.onclick = (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    if (sel.disabled) return;
    const willOpen = !wrap.classList.contains("open");
    closeAllCustomSelects(wrap);
    if (willOpen) {
      syncCustomSelect(sel);
      wrap.classList.add("open");
      trigger.setAttribute("aria-expanded", "true");
      const host = wrap.closest("#launchSettings, dialog, .roi-dlg-body");
      const position = () => positionMenu(host);
      position();
      // 窄屏折叠、恢复桌面宽度或侧栏尺寸变化时，按可见空间重算，不保留隐藏时的零宽。
      if (typeof ResizeObserver === "function") {
        let scheduled = false;
        const observer = new ResizeObserver(() => {
          if (scheduled) return;
          scheduled = true;
          requestAnimationFrame(() => {
            scheduled = false;
            if (openSelectObserver === observer) position();
          });
        });
        openSelectObserver = observer;
        openSelectObserver.observe(trigger);
        if (host) openSelectObserver.observe(host);
      }
      const card = wrap.closest(".card, .preset-bar, .preset-board-panel");
      if (card) card.classList.add("has-open-select");
      const act = menu.querySelector(".cselect-item.active");
      if (act) menu.scrollTop = Math.max(0, act.offsetTop - menu.clientHeight / 2);
    } else {
      wrap.classList.remove("open", "drop-up");
      trigger.setAttribute("aria-expanded", "false");
      const card = wrap.closest(".card, .preset-bar, .preset-board-panel");
      if (card) card.classList.remove("has-open-select");
    }
  };

  sel.addEventListener("change", () => syncCustomSelect(sel));
  const obs = new MutationObserver(() => syncCustomSelect(sel));
  obs.observe(sel, { childList: true, subtree: true, characterData: true });
  syncCustomSelect(sel);
}

function enhanceAllSelects() {
  document.querySelectorAll("select:not([data-native-select])").forEach(enhanceSelect);
  if (!window._cselectDocBound) {
    window._cselectDocBound = true;
    document.addEventListener("click", (ev) => {
      if (!ev.target || !ev.target.closest || !ev.target.closest(".cselect")) {
        closeAllCustomSelects();
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeAllCustomSelects();
        if (activeMainTab === "preset" && presetBrushOp && typeof setPresetBrush === "function") {
          setPresetBrush(null);
        }
      }
    });
  }
}

// 主页保留日志和开局状态。切到工具页时不销毁未保存的草稿。
const workspacePages = [
  ["main", "tabMain", "panelMain"],
  ["preset", "tabPreset", "panelPreset"],
  ["calibration", "btnRoiEditor", "panelCalibration"],
  ["editor", "dtabEditor", "panelEditor"],
];
const detailPages = [
  ["shadow", "dtabShadow", "dpaneShadow"],
  ["shot", "dtabShot", "dpaneShot"],
  ["manual", "dtabManual", "dpaneManual"],
  ["advisor", "dtabAdvisor", "dpaneAdvisor"],
  ["model", "dtabModel", "dpaneModel"],
];

function selectPage(pages, key, focusTab) {
  for (const [name, tid, pid] of pages) {
    const tab = byId(tid);
    const panel = byId(pid);
    const active = key === name;
    tab.setAttribute("aria-selected", String(active));
    tab.setAttribute("aria-controls", pid);
    tab.toggleAttribute("focusgroupstart", active);
    tab.tabIndex = active ? 0 : -1;
    if (active) panel.removeAttribute("hidden");
    else panel.setAttribute("hidden", "until-found");
    if (active && focusTab) tab.focus({ preventScroll: true });
  }
}

function switchMainTab(tabKey, focusTab = false, push = true) {
  const next = workspacePages.some(([key]) => key === tabKey) ? tabKey : "main";
  const dock = byId("utilityDock");
  if (dock.open) dock.close();
  if (push && activeMainTab !== next) {
    history.pushState(null, "", "#" + next);
  }
  activeMainTab = next;
  selectPage(workspacePages, next, focusTab);
  document.querySelector(".skip-link").href = "#" + (next === "main" ? "mainContent" : workspacePages.find(([k]) => k === next)[2]);
  window.scrollTo(0, 0);
  if (next === "preset") renderPresetAll();
  if (next === "calibration") openRoiEditor();
  if (next === "editor") renderEdAllVisual();
  updatePresetFloatTopBtn();
  syncControls();
}

function switchDockTab(tabKey, focusTab = false) {
  const next = detailPages.some(([key]) => key === tabKey) ? tabKey : "shadow";
  const dock = byId("utilityDock");
  if (next !== "shot") setAimEquip(false);
  activeDockTab = next;
  selectPage(detailPages, next, false);
  if (!dock.open) {
    dock.showModal();
    focusTab = true;
  }
  if (focusTab) byId(detailPages.find(([k]) => k === next)[1]).focus({ preventScroll: true });
  if (next === "shadow" && latestAiMemory) renderMatchDetails(latestAiMemory);
  if (next === "shot") openScreenshot();
  if (next === "model") refreshModelLibrary();
}

function initTabKeys(pages, change) {
  for (const [index, [key, tid, pid]] of pages.entries()) {
    byId(pid).addEventListener("beforematch", () => change(key));
    byId(tid).addEventListener("keydown", ev => {
      const n = pages.length;
      const target = new Map([
        ["ArrowRight", (index + 1) % n], ["ArrowLeft", (index + n - 1) % n],
        ["Home", 0], ["End", n - 1],
      ]).get(ev.key);
      if (target == null) return;
      ev.preventDefault();
      change(pages[target][0], true);
    });
  }
}

function toggleLaunchSettings() {
  const btn = byId("toggleSetup");
  btn.setAttribute("aria-expanded", String(btn.getAttribute("aria-expanded") !== "true"));
  syncControls();
}

function initMainTabs() {
  initTabKeys(workspacePages, switchMainTab);
  initTabKeys(detailPages, switchDockTab);
  const dock = byId("utilityDock");
  dock.addEventListener("close", () => {
    if (!dock.open) setAimEquip(false);
  });
  const fromUrl = () => {
    const name = location.hash.slice(1);
    if (!name || workspacePages.some(([key]) => key === name)) switchMainTab(name, false, false);
  };
  window.addEventListener("hashchange", fromUrl);
  fromUrl();
}
