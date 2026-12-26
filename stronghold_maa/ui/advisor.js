// ── 能天使主题情绪联动、感知模式切换、AI 战斗预测与手操建议 HUD、悬浮窗控制 ──

const PERCEPTION_STORAGE_KEY = "stronghold_perception_prefs_v1";

const THEME_SVG_FALLBACKS = {
  pl_halo_emblem:
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">' +
    '<rect x="3" y="3" width="58" height="58" rx="14" fill="#161822" stroke="#ff4d4f" stroke-width="2.5"/>' +
    '<ellipse cx="32" cy="18" rx="14" ry="4" stroke="#ffb84d" stroke-width="2.6"/>' +
    '<path d="M17 31 L29 25 L26 35 L19 37 Z M47 31 L35 25 L38 35 L45 37 Z" fill="#ff4d4f"/>' +
    '<path d="M32 23 L38 35 L32 49 L26 35 Z" fill="#ffb84d"/>' +
    '</svg>',
  exusiai_idle:
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">' +
    '<circle cx="64" cy="64" r="61" fill="#161822" stroke="#ffb84d" stroke-width="3"/>' +
    '<ellipse cx="64" cy="18" rx="24" ry="6" stroke="#ffb84d" stroke-width="4"/>' +
    '<path d="M28 66 C24 42 39 24 64 24 C89 24 104 42 100 66 L96 86 L32 86 Z" fill="#ff4d4f"/>' +
    '<circle cx="64" cy="62" r="25" fill="#ffe6d6"/>' +
    '<circle cx="53" cy="63" r="4" fill="#231c28"/><circle cx="75" cy="63" r="4" fill="#231c28"/>' +
    '<path d="M57 74 Q64 80 71 74" stroke="#d9363e" stroke-width="2.4" stroke-linecap="round"/>' +
    '</svg>',
  exusiai_battle:
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">' +
    '<circle cx="64" cy="64" r="61" fill="#161822" stroke="#ff4d4f" stroke-width="3"/>' +
    '<ellipse cx="64" cy="17" rx="26" ry="6" stroke="#ffb84d" stroke-width="4"/>' +
    '<path d="M28 66 C24 42 39 24 64 24 C89 24 104 42 100 66 L96 86 L32 86 Z" fill="#ff4d4f"/>' +
    '<circle cx="64" cy="62" r="25" fill="#ffe6d6"/>' +
    '<rect x="40" y="54" width="48" height="15" rx="7" fill="#161822" stroke="#ffb84d" stroke-width="2"/>' +
    '<circle cx="53" cy="61.5" r="3.5" fill="#38d9a9"/><circle cx="75" cy="61.5" r="3.5" fill="#38d9a9"/>' +
    '</svg>',
  exusiai_alert:
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">' +
    '<circle cx="64" cy="64" r="61" fill="#1c141b" stroke="#ff4d4f" stroke-width="3.5"/>' +
    '<ellipse cx="64" cy="18" rx="24" ry="6" stroke="#ff7875" stroke-width="4"/>' +
    '<path d="M28 66 C24 42 39 24 64 24 C89 24 104 42 100 66 L96 86 L32 86 Z" fill="#ff4d4f"/>' +
    '<circle cx="64" cy="62" r="25" fill="#ffe6d6"/>' +
    '<circle cx="53" cy="63" r="4" fill="#ff4d4f"/><circle cx="75" cy="63" r="4" fill="#ff4d4f"/>' +
    '<ellipse cx="64" cy="76" rx="4" ry="3.2" fill="#d9363e"/>' +
    '</svg>',
  exusiai_victory:
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">' +
    '<circle cx="64" cy="64" r="61" fill="#141b24" stroke="#38d9a9" stroke-width="3"/>' +
    '<ellipse cx="64" cy="17" rx="26" ry="6" stroke="#ffb84d" stroke-width="4"/>' +
    '<path d="M28 66 C24 42 39 24 64 24 C89 24 104 42 100 66 L96 86 L32 86 Z" fill="#ff4d4f"/>' +
    '<circle cx="64" cy="62" r="25" fill="#ffe6d6"/>' +
    '<path d="M47 63 Q53 56 59 63 M69 63 Q75 56 81 63" stroke="#231c28" stroke-width="2.6" stroke-linecap="round"/>' +
    '<path d="M56 72 Q64 81 72 72 Z" fill="#ff4d4f"/>' +
    '</svg>',
};

function themeSvgDataUri(key) {
  const svg = THEME_SVG_FALLBACKS[key] || THEME_SVG_FALLBACKS.exusiai_idle;
  return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
}

function onThemeImgError(imgEl, fallbackKey) {
  if (!imgEl || imgEl.dataset.fbApplied === "1") return;
  imgEl.dataset.fbApplied = "1";
  imgEl.src = themeSvgDataUri(fallbackKey);
}

const ADVICE_KIND_LABELS = {
  buy: "买入",
  sell: "卖出",
  upgrade: "升本",
  refresh: "刷新",
  freeze: "冻结",
  deploy: "部署",
  reposition: "移防",
  equip: "穿装",
  end: "就绪",
};

const EXUSIAI_MOOD_META = {
  idle: { tag: "待命中", cls: "" },
  battle: { tag: "火力全开", cls: "is-battle" },
  alert: { tag: "防空预警", cls: "is-alert" },
  victory: { tag: "胜券在握", cls: "is-victory" },
};

const PACKET_STATE_TEXT = {
  idle: ["待命中 · 开启后进局自动识别", ""],
  waiting: ["正在等待本次任务的抓包状态", ""],
  stopping: ["正在停止任务", ""],
  stopped: ["抓包已停止", ""],
  offline: ["服务断开，等待重新连接", ""],
  ocr: ["当前任务使用 OCR，下次启动时生效", ""],
  listening: ["自动监听中 · 等待卫戍对局报文", "is-ok"],
  active_plaintext: ["已同步对局数据", "is-ok"],
  encrypted_tls_unreadable: ["检测到加密 TLS 流，纯被动不可解密", "is-err"],
  unsupported_binary_protocol: ["未解析二进制协议，建议切回 OCR", "is-warn"],
  npcap_unavailable: ["Npcap 不可用，请检查驱动或切换监听源", "is-err"],
  permission_denied_admin_required: ["网卡监听权限不足，建议切回 OCR", "is-err"],
  node_waiting: ["Node.js 等待有效对局数据，当前使用 OCR", ""],
  node_fallback: ["Node.js 已回退 OCR", "is-warn"],
  error: ["抓包通道异常", "is-err"],
};

const PACKET_LIVE_PRESETS = new Set(["live://auto", "live://etw", "live://npcap"]);
let selectedPacketLiveSource = "live://auto";
let selectedPacketEngine = "native";
let latestPacketProbe = null;
let packetProbeInFlight = false;
let packetProbeFetchedOnce = false;
// 对局快照会跨任务保留，通道状态只由当前任务的 /api/status 更新。
let currentPacketStatus = null;
let packetTaskState = "idle";

function syncPacketTask(data) {
  let task = data?.status || "offline";
  if (task === "running" && data.config?.perception_mode !== "packet_fast") task = "ocr";
  // 兼容更新页面后尚未重启的旧服务。新服务返回的 null 表示本次尚无状态。
  const pkt = task === "running"
    ? (hasAdvisorOwn(data, "live_packet_status") ? data.live_packet_status : data.ai_memory?.packet_status)
    : null;
  const next = isPlainAdvisorObj(pkt) ? pkt : null;
  const changed = task !== packetTaskState || currentPacketStatus?.state !== next?.state
    || currentPacketStatus?.fallback_recommended !== next?.fallback_recommended;
  packetTaskState = task;
  currentPacketStatus = next;
  renderPacketStatus(next);
  if (changed) renderExusiaiMascot(latestAiMemory, latestOverlayState);
}

function normalizePacketLivePreset(src) {
  const s = String(src || "").trim().toLowerCase();
  return PACKET_LIVE_PRESETS.has(s) ? s : "live://auto";
}

function selectPacketEngine(engine) {
  selectedPacketEngine = engine === "node" ? "node" : "native";
  syncPacketPresetUI();
  renderPacketProbeCard(latestPacketProbe, packetProbeInFlight ? "loading" : "");
  savePerceptionPrefs();
  if (packetTaskState === "running" || packetTaskState === "ocr") {
    showToast("抓包后端将在下次启动任务时切换");
  }
}

function resolveEffectivePacketSource() {
  if (currentPerceptionMode !== "packet_fast") return "";
  const srcInp = byId("inpPacketSource");
  const customVal = srcInp ? String(srcInp.value || "").trim() : "";
  if (customVal && selectedPacketEngine !== "node") return customVal;
  return normalizePacketLivePreset(selectedPacketLiveSource);
}

function syncPacketPresetUI() {
  const node = selectedPacketEngine === "node";
  const engines = byId("packetEngineSwitch");
  if (engines) {
    engines.querySelectorAll("[data-packet-engine]").forEach(btn => {
      const active = btn.getAttribute("data-packet-engine") === selectedPacketEngine;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }
  const advanced = byId("packetAdvancedFold");
  if (advanced) advanced.hidden = node;
  const srcInp = node ? null : byId("inpPacketSource");
  const customVal = srcInp ? String(srcInp.value || "").trim() : "";
  const activePreset = customVal ? "" : normalizePacketLivePreset(selectedPacketLiveSource);
  const sw = byId("packetPresetSwitch");
  if (sw) {
    sw.querySelectorAll("[data-packet-source]").forEach(btn => {
      const src = btn.getAttribute("data-packet-source");
      const active = Boolean(activePreset) && src === activePreset;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }
  const tag = byId("packetSourceTag");
  if (tag) {
    if (customVal) {
      tag.textContent = "自定义源";
      tag.title = customVal;
      tag.classList.add("is-custom");
    } else {
      tag.textContent = activePreset;
      tag.title = `当前实机监听源：${activePreset}`;
      tag.classList.remove("is-custom");
    }
  }
}

function selectPacketLivePreset(src, opts) {
  const normalized = normalizePacketLivePreset(src);
  selectedPacketLiveSource = normalized;
  const srcInp = byId("inpPacketSource");
  if (srcInp && srcInp.value && selectedPacketEngine !== "node") srcInp.value = "";
  syncPacketPresetUI();
  if (latestPacketProbe && !packetProbeInFlight) renderPacketProbeCard(latestPacketProbe);
  if (!opts || !opts.skipSave) savePerceptionPrefs();
  if (!opts || !opts.silent) {
    const labelMap = {
      "live://auto": "自动 (推荐)",
      "live://etw": "ETW 全网卡",
      "live://npcap": "Npcap",
    };
    const selected = labelMap[normalized] || normalized;
    const deferred = packetTaskState === "running" || packetTaskState === "ocr";
    showToast(deferred ? "下次启动将使用「" + selected + "」，当前任务不变"
      : packetStartIssue() || "已选择「" + selected + "」");
  }
}

function onPacketCustomSourceInput() {
  syncPacketPresetUI();
  if (latestPacketProbe && !packetProbeInFlight) renderPacketProbeCard(latestPacketProbe);
  savePerceptionPrefs();
}

function formatPacketPortsLabel(portsSpec) {
  const raw = String(portsSpec || "6000-6009,6100-6109").trim();
  if (!raw) return "TCP 6000–6009 / 6100–6109";
  return "TCP " + raw.replace(/-/g, "–").replace(/\s*,\s*/g, " / ");
}

function packetAccessHint(probe) {
  const src = resolveEffectivePacketSource();
  if (!probe || !PACKET_LIVE_PRESETS.has(src)) return "";
  if (src === "live://npcap" && probe.npcap_ready === false) return "未检测到 Npcap，可切换 ETW 或 OCR";
  if (src === "live://etw" && probe.etw_ready === false) return "ETW 不可用，请切换监听源或 OCR";
  if (probe.is_admin !== false) return "";
  if (src === "live://npcap") {
    return probe.npcap_standard_access
      ? "Npcap 允许普通权限启动"
      : "Npcap 启动时可能需要管理员授权";
  }
  if (src === "live://etw") return "ETW 需要管理员授权";
  return probe.npcap_standard_access
    ? "自动模式需要授权，选 Npcap 可用普通权限"
    : "自动模式启动时可能需要管理员授权";
}

function packetStartIssue(probe = latestPacketProbe) {
  if (currentPerceptionMode !== "packet_fast" || selectedPacketEngine !== "native"
      || probe?.ok !== true || probe.capturer_ready !== true) return "";
  const src = resolveEffectivePacketSource().toLowerCase();
  if (src === "live://npcap" && probe.npcap_ready === false) {
    return probe.etw_ready ? "未检测到 Npcap，请选「自动」或 OCR" : "未检测到 Npcap，请切换 OCR";
  }
  if (src === "live://etw" && probe.etw_ready === false) {
    return probe.npcap_ready ? "ETW 不可用，请选 Npcap 或 OCR" : "ETW 不可用，请切换 OCR";
  }
  return "";
}

async function copyNpcapPage() {
  const url = byId("btnNpcapHelp").title;
  try {
    await navigator.clipboard.writeText(url);
    showToast("已复制 Npcap 官网地址，安装后请点「重检」");
  } catch (_) {
    showToast("Npcap 官网 " + url);
  }
}

function renderPacketProbeCard(probe, stateHint) {
  const card = byId("packetProbeCard");
  const badgeEl = byId("packetProbeBadge");
  const sumEl = byId("packetProbeSummary");
  const btnRefresh = byId("btnProbeRefresh");
  if (!card || !badgeEl || !sumEl) return;

  if (btnRefresh) {
    btnRefresh.disabled = stateHint === "loading";
    btnRefresh.textContent = stateHint === "loading" ? "检测中" : "重检";
  }

  const help = byId("btnNpcapHelp");
  const issue = packetStartIssue(probe);
  const noNpcap = Boolean(issue) && resolveEffectivePacketSource().toLowerCase() === "live://npcap";
  if (help) help.hidden = !noNpcap;
  if (typeof syncControls === "function") syncControls();
  if (probe?.ok === false && selectedPacketEngine === "native") {
    card.className = "packet-probe-card is-warn";
    badgeEl.textContent = "抓包环境自检失败";
    sumEl.textContent = "驱动状态未知，请点「重检」或切换 OCR";
    sumEl.title = String(probe.error || sumEl.textContent);
    return;
  }
  if (issue && stateHint !== "loading") {
    card.className = "packet-probe-card is-warn";
    badgeEl.textContent = noNpcap ? "未检测到 Npcap 驱动" : "ETW 全网卡不可用";
    sumEl.textContent = noNpcap && probe.etw_ready
      ? (probe.is_admin ? "选「自动」可用 ETW，无需安装驱动" : "选「自动」可用 ETW，需管理员授权")
      : issue;
    sumEl.title = issue + (noNpcap ? "。如需 Npcap，请自行安装后点「重检」。" : "");
    const etw = byId("btnPktEtw");
    const npc = byId("btnPktNpc");
    if (etw) etw.classList.toggle("is-rec", Boolean(probe.etw_ready));
    if (npc) npc.classList.toggle("is-rec", Boolean(probe.npcap_ready));
    return;
  }
  if (stateHint === "loading") {
    card.className = "packet-probe-card";
    badgeEl.textContent = "自动监听 · TCP 6000–6009 / 6100–6109";
    sumEl.textContent = "正在检测本机网卡、Npcap 与免驱动 ETW 环境…";
    sumEl.title = sumEl.textContent;
    return;
  }

  const access = packetAccessHint(probe);
  const src = resolveEffectivePacketSource();
  const unavailable = (src === "live://npcap" && probe?.npcap_ready === false)
    || (src === "live://etw" && probe?.etw_ready === false);
  if (selectedPacketEngine === "node") {
    const node = probe?.node;
    card.className = "packet-probe-card" + (node?.available && !unavailable ? " is-ok" : " is-warn");
    badgeEl.textContent = node?.available ? "Node.js · 组件齐全" : "Node.js · 组件未就绪";
    sumEl.textContent = node?.available
      ? (access || "仅用于实机，数据过期时自动回退 OCR")
      : (node?.message || "请检查组件或切回原生后端");
    sumEl.title = node?.available
      ? [node.message, access, "数据过期时自动回退 OCR"].filter(Boolean).join(" · ")
      : sumEl.textContent;
    return;
  }

  if (!probe || typeof probe !== "object") {
    card.className = "packet-probe-card";
    badgeEl.textContent = "自动监听 · TCP 6000–6009 / 6100–6109";
    sumEl.textContent = "免填端口 · 进局自动识别 MuMu12 / PC 官服";
    sumEl.title = "自动监听卫戍协议端口（TCP 6000–6009 / 6100–6109），开启后进局自动识别";
    return;
  }

  const portsTxt = formatPacketPortsLabel(probe.ports_spec);
  const capturerReady = probe.capturer_ready !== false && probe.ok !== false;
  const npcapReady = Boolean(probe.npcap_ready);
  const etwReady = Boolean(probe.etw_ready);
  const tunDetected = Boolean(probe.tun_detected);
  const tunName = typeof probe.tun_name === "string" ? probe.tun_name.trim() : "";
  const emuDetected = Boolean(probe.emulator_detected);
  const emuName = typeof probe.emulator_name === "string" ? probe.emulator_name.trim() : "";
  const recBackend = String(probe.recommended_backend || "auto").trim().toLowerCase();
  const rawLabel = typeof probe.recommended_label === "string" ? probe.recommended_label.trim() : "";
  const recLabel = rawLabel.replace(/->/g, "→");
  const egressIp = typeof probe.egress_ip === "string" ? probe.egress_ip.trim() : "";
  const errTxt = typeof probe.error === "string" ? probe.error.trim() : "";
  const adapters = Array.isArray(probe.adapters) ? probe.adapters : [];

  let tone = "is-ok";
  let badgeTxt = `自动监听 · ${portsTxt}`;
  let summaryTxt = "";

  if (!capturerReady || (!etwReady && !npcapReady)) {
    tone = capturerReady ? "is-warn" : "is-err";
    badgeTxt = capturerReady ? "抓包后端未就绪 · 可切回 OCR" : "未找到原生抓包器";
    summaryTxt = errTxt || recLabel || "未检测到可用的 ETW 或 Npcap 驱动，可使用离线回放或切回 OCR";
  } else {
    if (recLabel) {
      if (emuDetected && emuName && !recLabel.toLowerCase().includes(emuName.toLowerCase())) {
        if (recLabel.startsWith("已识别 ")) {
          summaryTxt = `已识别 ${emuName} / ${recLabel.slice(4)}`;
        } else {
          summaryTxt = `${emuName} · ${recLabel}`;
        }
      } else {
        summaryTxt = recLabel;
      }
    } else if (recBackend === "etw") {
      const envTags = [];
      if (emuDetected) envTags.push(emuName || "MuMu12");
      if (tunDetected) envTags.push(tunName || "Meta TUN");
      summaryTxt = envTags.length
        ? `已识别 ${envTags.join(" / ")} → 推荐免驱动 ETW 全网卡`
        : "免驱动 ETW 全网卡就绪 · 进局自动识别";
    } else if (recBackend === "npcap") {
      summaryTxt = emuDetected
        ? `${emuName || "模拟器"} · Npcap 就绪，进局自动识别`
        : "Npcap 就绪 · 进局自动识别";
    } else {
      summaryTxt = "免填端口 · 进局自动识别 MuMu12 / PC 官服";
    }
  }

  if (capturerReady && access && src !== "live://auto") {
    if (unavailable) tone = "is-warn";
    summaryTxt = access;
  }

  card.className = "packet-probe-card " + tone;
  badgeEl.textContent = badgeTxt;
  sumEl.textContent = summaryTxt;

  const detailParts = [
    `监听端口：${portsTxt}`,
    `ETW：${etwReady ? "就绪" : "不可用"}`,
    `Npcap：${npcapReady ? "就绪" : "未安装"}`,
  ];
  if (egressIp) detailParts.push(`出网 IP：${egressIp}`);
  if (emuDetected) detailParts.push(`模拟器：${emuName || "已识别"}`);
  if (tunDetected) detailParts.push(`TUN/代理：${tunName || "已识别"}`);
  if (adapters.length) detailParts.push(`网卡数：${adapters.length}`);
  if (access) detailParts.push(access);
  sumEl.title = detailParts.join(" · ");

  const btnEtw = byId("btnPktEtw");
  const btnNpc = byId("btnPktNpc");
  if (btnEtw) {
    btnEtw.classList.toggle("is-rec", capturerReady && etwReady && recBackend === "etw");
    btnEtw.title = etwReady
      ? "免驱动 ETW 全网卡监听（兼容 MuMu12 模拟器与 Meta TUN）"
      : "当前环境未检测到可用 ETW 后端";
  }
  if (btnNpc) {
    btnNpc.classList.toggle("is-rec", capturerReady && npcapReady && recBackend === "npcap");
    btnNpc.title = npcapReady
      ? "Npcap 物理网卡 + 回环监听"
      : "未检测到 Npcap 驱动";
  }
}

async function probePacketEnvironment(forceRefresh) {
  if (packetProbeInFlight) return latestPacketProbe;
  if (!forceRefresh && packetProbeFetchedOnce && latestPacketProbe) {
    renderPacketProbeCard(latestPacketProbe);
    return latestPacketProbe;
  }
  packetProbeInFlight = true;
  if (forceRefresh || !packetProbeFetchedOnce) {
    renderPacketProbeCard(null, "loading");
  }
  try {
    const url = forceRefresh ? "/api/packet/probe?refresh=1" : "/api/packet/probe";
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) {
      latestPacketProbe = null;
      renderPacketProbeCard(null);
      return null;
    }
    const data = await res.json();
    packetProbeFetchedOnce = true;
    latestPacketProbe = (data && typeof data === "object") ? data : null;
    renderPacketProbeCard(latestPacketProbe);
    return latestPacketProbe;
  } catch (_e) {
    latestPacketProbe = null;
    renderPacketProbeCard(null);
    return null;
  } finally {
    packetProbeInFlight = false;
  }
}

function installPacketSourceStartHook() {
  if (typeof window === "undefined" || typeof window.startTask !== "function") return;
  if (window.startTask.__packetLiveSourceHooked) return;
  const origStartTask = window.startTask;
  const wrappedStartTask = async function () {
    const pktEl = byId("inpPacketSource");
    const rawBefore = pktEl ? String(pktEl.value || "") : "";
    const trimmedBefore = rawBefore.trim();
    const shouldInject = currentPerceptionMode === "packet_fast" && !trimmedBefore && Boolean(pktEl);
    if (shouldInject) {
      pktEl.value = resolveEffectivePacketSource();
    }
    try {
      return await origStartTask.apply(this, arguments);
    } finally {
      if (shouldInject && pktEl) {
        pktEl.value = rawBefore;
      }
    }
  };
  wrappedStartTask.__packetLiveSourceHooked = true;
  window.startTask = wrappedStartTask;
}

function savePerceptionPrefs() {
  // Only keep an explicit replay/custom address in this tab, including reload.
  // It must not become a default when the workbench starts a new session.
  try {
    const src = String(byId("inpPacketSource")?.value || "").trim();
    if (src) sessionStorage.setItem(PERCEPTION_STORAGE_KEY + "_source", src);
    else sessionStorage.removeItem(PERCEPTION_STORAGE_KEY + "_source");
  } catch (_e) { /* session storage may be disabled */ }
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(PERCEPTION_STORAGE_KEY, JSON.stringify({
      perceptionMode: currentPerceptionMode === "packet_fast" ? "packet_fast" : "ocr",
      packetEngine: selectedPacketEngine,
      packetLiveSource: normalizePacketLivePreset(selectedPacketLiveSource),
    }));
  } catch (_e) {
    // 忽略受限存储环境错误
  }
}

function loadPerceptionPrefs(saved) {
  try {
    if (!saved && typeof localStorage === "undefined") return;
    const parsed = saved || JSON.parse(localStorage.getItem(PERCEPTION_STORAGE_KEY) || "null");
    if (!parsed || typeof parsed !== "object") {
      syncPacketPresetUI();
      return;
    }
    selectedPacketEngine = parsed.packetEngine === "node" ? "node" : "native";
    if (typeof parsed.packetLiveSource === "string") {
      selectedPacketLiveSource = normalizePacketLivePreset(parsed.packetLiveSource);
    }
    let savedSrc = "";
    try {
      savedSrc = (sessionStorage.getItem(PERCEPTION_STORAGE_KEY + "_source") || "").trim();
    } catch (_e) { /* keep live settings available without session storage */ }
    if (savedSrc) {
      if (PACKET_LIVE_PRESETS.has(savedSrc.toLowerCase())) {
        selectedPacketLiveSource = normalizePacketLivePreset(savedSrc);
      } else {
        const srcInp = byId("inpPacketSource");
        if (srcInp && !srcInp.value) srcInp.value = savedSrc;
      }
    }
    syncPacketPresetUI();
    if (parsed.perceptionMode === "packet_fast") {
      setPerceptionMode("packet_fast", { skipSave: true, silent: true });
    }
  } catch (_e) {
    // 忽略损坏配置
  }
}

function setPerceptionMode(mode, opts) {
  const next = mode === "packet_fast" ? "packet_fast" : "ocr";
  currentPerceptionMode = next;
  if (typeof document !== "undefined" && document.body) {
    document.body.classList.toggle("perception-packet", next === "packet_fast");
  }

  const sw = byId("perceptionSwitch");
  if (sw) {
    sw.querySelectorAll("[data-perception]").forEach(btn => {
      const active = btn.getAttribute("data-perception") === next;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  const row = byId("packetSourceRow");
  if (row) row.hidden = next !== "packet_fast";

  renderPacketStatus(currentPacketStatus);
  if (next === "packet_fast") {
    syncPacketPresetUI();
    probePacketEnvironment(false);
  }

  renderExusiaiMascot(latestAiMemory, latestOverlayState);
  renderBattleAdvisor(latestAiMemory, latestOverlayState);

  if (!opts || !opts.skipSave) savePerceptionPrefs();
  if (typeof syncControls === "function") syncControls();
  if (!opts || !opts.silent) {
    const deferred = (packetTaskState === "running" && next === "ocr")
      || (packetTaskState === "ocr" && next === "packet_fast");
    if (deferred) {
      showToast("当前任务继续运行，下次启动使用" + (next === "ocr" ? " OCR 识图" : "抓包加速"));
    } else {
      showToast(next === "packet_fast"
        ? packetStartIssue() || "已选择抓包加速"
        : "已切换至「OCR 识图模式」");
    }
  }
}

function switchToOcrMode() {
  setPerceptionMode("ocr", { silent: true });
  showToast(packetTaskState === "running" ? "下次启动将使用 OCR，当前任务仍在运行" : "已切回 OCR 识图");
}

function renderPacketStatus(pkt) {
  const bar = byId("packetStatusBar");
  const txtEl = byId("packetStatusText");
  const fbBtn = byId("btnFallbackOcr");
  const badge = byId("topPerceptionBadge");
  if (!bar || !txtEl) return;

  bar.hidden = currentPerceptionMode !== "packet_fast";

  const state = String(pkt?.state || "idle").trim();
  const st = state !== "idle" ? state : (packetTaskState === "running" ? "waiting" : packetTaskState);
  const [baseMsg, cls] = PACKET_STATE_TEXT[st] || [st, "is-warn"];
  const msg = (pkt && pkt.last_error && (cls === "is-err" || cls === "is-warn"))
    ? `${baseMsg}：${pkt.last_error}`
    : (st === "active_plaintext" && pkt?.plaintext_events
      ? `旁路同步正常 · 已处理 ${pkt.plaintext_events} 帧`
      : (st === "listening" && pkt?.packets_seen
        ? `自动监听中 · 已捕获 ${pkt.packets_seen} 包`
        : baseMsg));

  bar.className = "packet-status-bar" + (cls ? " " + cls : "");
  const currentMsg = st === "npcap_unavailable" && pkt?.last_error ? String(pkt.last_error)
    : pkt?.source_kind === "node" && st === "active_plaintext" ? "Node.js · " + msg : msg;
  txtEl.textContent = currentMsg;
  txtEl.title = currentMsg;

  const needFallback = Boolean(
    pkt && (
      pkt.fallback_recommended
      || st === "encrypted_tls_unreadable"
      || st === "unsupported_binary_protocol"
      || st === "npcap_unavailable"
      || st === "permission_denied_admin_required"
      || st === "node_fallback"
      || st === "error"
    )
  );
  if (fbBtn) {
    fbBtn.hidden = bar.hidden || !needFallback;
    fbBtn.textContent = packetTaskState === "running" ? "下次用 OCR" : "切回 OCR";
  }
  if (badge) {
    // The selected preset configures the next launch. The badge describes the running task.
    const packet = packetTaskState === "running" ||
      (packetTaskState !== "ocr" && currentPerceptionMode === "packet_fast");
    const fallback = st === "node_fallback" || st === "node_waiting";
    badge.textContent = !packet ? "感知: OCR 识图" : fallback ? "感知: OCR 兜底"
      : needFallback ? "感知: 抓包受限" : "感知: 抓包快速";
    badge.classList.toggle("is-warn", packet && needFallback);
    badge.classList.toggle("is-packet", packet && !needFallback && !fallback);
  }
}

function isPlainAdvisorObj(val) {
  return Boolean(val && typeof val === "object" && !Array.isArray(val));
}

function hasAdvisorOwn(obj, key) {
  return Boolean(obj && Object.prototype.hasOwnProperty.call(obj, key));
}

function parseAdvisorRound(raw) {
  if (raw === null || raw === undefined || raw === "" || typeof raw === "boolean") return null;
  if (typeof raw === "string" && raw.trim() === "?") return 15;
  const n = Number(raw);
  return Number.isFinite(n) && n >= 1 ? Math.round(n) : null;
}

function normalizeAdvisorMapId(raw) {
  if (typeof raw !== "string") return "";
  return raw.trim().toLowerCase().replace(/^act\d+autochess_/i, "");
}

function extractAdvisorContext(src) {
  if (!isPlainAdvisorObj(src)) return { round: null, mapId: "" };
  const ocr = isPlainAdvisorObj(src.ocr) ? src.ocr : null;
  const match = isPlainAdvisorObj(src.match) ? src.match : null;
  const shadow = isPlainAdvisorObj(src.shadow) ? src.shadow : null;
  const pred = isPlainAdvisorObj(src.battle_prediction) ? src.battle_prediction : null;
  const advice = isPlainAdvisorObj(src.hand_advice) ? src.hand_advice : null;

  const round = (ocr && ocr.is_question_round ? 15 : null)
    ?? parseAdvisorRound(ocr && (ocr.round ?? ocr.round_num))
    ?? parseAdvisorRound(src.round ?? src.round_num)
    ?? parseAdvisorRound(shadow && (shadow.round ?? shadow.round_num))
    ?? parseAdvisorRound(pred && (pred.round_num ?? pred.round))
    ?? parseAdvisorRound(advice && (advice.round_num ?? advice.round));

  let mapId = "";
  if (match && match.map_locked !== false) {
    mapId = normalizeAdvisorMapId(match.map_id);
  }
  if (!mapId && src.map_locked !== false) {
    mapId = normalizeAdvisorMapId(src.map_id);
  }
  if (!mapId && shadow && shadow.map_locked === true) {
    mapId = normalizeAdvisorMapId(shadow.map_id);
  }
  return { round, mapId };
}

function hasAdvisorExplicitSchema(mem) {
  return isPlainAdvisorObj(mem) && mem.empty !== true && (
    hasAdvisorOwn(mem, "battle_prediction")
    || hasAdvisorOwn(mem, "hand_advice")
    || hasAdvisorOwn(mem, "exusiai_mood")
  );
}

function isSubstantiveAdvisorMem(mem) {
  if (!isPlainAdvisorObj(mem) || mem.empty === true) return false;
  if (hasAdvisorExplicitSchema(mem)) return true;
  const ctx = extractAdvisorContext(mem);
  if (ctx.round !== null || Boolean(ctx.mapId)) return true;
  for (const key of ["ocr", "match", "shadow", "board", "shop", "bench", "bench_slots", "equip_slots", "equip_bag", "decision", "phase"]) {
    const v = mem[key];
    if (Array.isArray(v) && v.length > 0) return true;
    if (isPlainAdvisorObj(v) && Object.keys(v).length > 0) return true;
    if (typeof v === "string" && v.trim() !== "") return true;
  }
  return false;
}

function isAdvisorItemCompatible(item, ctxRound, ctxMapId) {
  if (!isPlainAdvisorObj(item)) return false;
  const itemRound = parseAdvisorRound(item.round_num ?? item.round);
  if (ctxRound !== null && itemRound !== null && itemRound !== ctxRound) return false;
  const itemMapId = normalizeAdvisorMapId(item.map_id);
  if (ctxMapId && itemMapId && itemMapId !== ctxMapId) return false;
  return true;
}

function resolveAdvisorSnapshot(mem, ov) {
  const hasMem = isSubstantiveAdvisorMem(mem);
  const validMood = raw => (typeof raw === "string" && hasAdvisorOwn(EXUSIAI_MOOD_META, raw) ? raw : null);

  if (hasMem) {
    const memCtx = extractAdvisorContext(mem);
    if (hasAdvisorExplicitSchema(mem)) {
      const rawPred = isPlainAdvisorObj(mem.battle_prediction) ? mem.battle_prediction : null;
      const pred = isAdvisorItemCompatible(rawPred, memCtx.round, memCtx.mapId) ? rawPred : null;
      const predRound = parseAdvisorRound(pred && (pred.round_num ?? pred.round));
      const effRound = memCtx.round ?? predRound;
      const rawAdvice = isPlainAdvisorObj(mem.hand_advice) ? mem.hand_advice : null;
      const advice = isAdvisorItemCompatible(rawAdvice, effRound, memCtx.mapId) ? rawAdvice : null;
      const rejectedStale = Boolean((rawPred && !pred) || (rawAdvice && !advice));
      const explicitPredCleared = hasAdvisorOwn(mem, "battle_prediction") && !pred;
      let directMood = rejectedStale ? null : validMood(mem.exusiai_mood);
      if (explicitPredCleared && (directMood === "victory" || directMood === "alert")) {
        directMood = null;
      }
      return { pred, advice, directMood };
    }

    if (isPlainAdvisorObj(ov) && ov.empty !== true) {
      const ovCtx = extractAdvisorContext(ov);
      const roundSame = memCtx.round === null || (ovCtx.round !== null && ovCtx.round === memCtx.round);
      const mapCompatible = !memCtx.mapId || !ovCtx.mapId || ovCtx.mapId === memCtx.mapId;
      if (roundSame && mapCompatible) {
        const effRound = memCtx.round ?? ovCtx.round;
        const effMap = memCtx.mapId || ovCtx.mapId;
        const rawPred = isPlainAdvisorObj(ov.battle_prediction) ? ov.battle_prediction : null;
        const pred = isAdvisorItemCompatible(rawPred, effRound, effMap) ? rawPred : null;
        const rawAdvice = isPlainAdvisorObj(ov.hand_advice) ? ov.hand_advice : null;
        const advice = isAdvisorItemCompatible(rawAdvice, effRound, effMap) ? rawAdvice : null;
        const droppedAny = Boolean((rawPred && !pred) || (rawAdvice && !advice));
        const directMood = droppedAny ? null : validMood(ov.exusiai_mood);
        return { pred, advice, directMood };
      }
    }
    return { pred: null, advice: null, directMood: null };
  }

  if (isPlainAdvisorObj(ov) && ov.empty !== true) {
    const ovCtx = extractAdvisorContext(ov);
    const rawPred = isPlainAdvisorObj(ov.battle_prediction) ? ov.battle_prediction : null;
    const pred = isAdvisorItemCompatible(rawPred, ovCtx.round, ovCtx.mapId) ? rawPred : null;
    const predRound = parseAdvisorRound(pred && (pred.round_num ?? pred.round));
    const effRound = ovCtx.round ?? predRound;
    const rawAdvice = isPlainAdvisorObj(ov.hand_advice) ? ov.hand_advice : null;
    const advice = isAdvisorItemCompatible(rawAdvice, effRound, ovCtx.mapId) ? rawAdvice : null;
    const droppedAny = Boolean((rawPred && !pred) || (rawAdvice && !advice));
    const directMood = droppedAny ? null : validMood(ov.exusiai_mood);
    return { pred, advice, directMood };
  }

  return { pred: null, advice: null, directMood: null };
}

function inferExusiaiMood(mem, ov) {
  const { pred, directMood } = resolveAdvisorSnapshot(mem, ov);
  if (directMood) return directMood;

  if (!pred) {
    const ocr = isPlainAdvisorObj(mem) && isPlainAdvisorObj(mem.ocr) ? mem.ocr : null;
    return (ocr && !ocr.is_rest_phase && (ocr.round || ocr.is_question_round)) ? "battle" : "idle";
  }

  const threats = Array.isArray(pred.key_threats) ? pred.key_threats : [];
  const hasHigh = threats.some(t => t && t.severity === "high");
  const hasMed = threats.some(t => t && t.severity === "medium");
  const winProb = Number(pred.win_prob ?? 0);
  const hpAfter = Number(pred.projected_hp_after ?? 1);
  const expLoss = Number(pred.expected_hp_loss ?? 0);
  const power = Number(pred.combat_power_score ?? 0);
  const rnd = Number(pred.round_num ?? 1);

  if (hasHigh || winProb < 0.45 || hpAfter <= 0) return "alert";
  if (power > 0 && winProb >= 0.85 && expLoss <= 0.5 && !hasMed) return "victory";
  if (hasMed || rnd >= 10 || (power > 0 && winProb < 0.85)) return "battle";
  return "idle";
}

function buildExusiaiSpeech(mood, pred, advice, pkt) {
  if (pkt && pkt.fallback_recommended) {
    return "抓包暂不可用，请查看通道提示或切回 OCR 识图。";
  }
  const topAdv = advice && Array.isArray(advice.advices) && advice.advices[0];
  const topThreat = pred && Array.isArray(pred.key_threats) && pred.key_threats[0];
  if (mood === "alert") {
    if (topThreat && topThreat.message) return `防空拉响警报！${topThreat.message}`;
    if (topAdv && topAdv.title) return `注意漏怪风险！优先建议：${topAdv.title}`;
    return "Boss 或高危波次逼近，注意补齐防空与阻挡防线！";
  }
  if (mood === "victory") {
    const wp = pred ? Math.round(Number(pred.win_prob || 0) * 100) : 100;
    return `苹果派时间到～当波胜率 ${wp}%，阵型稳稳当当，继续保持！`;
  }
  if (mood === "battle") {
    if (topAdv && topAdv.title) return `弹匣已满！下一步建议：${topAdv.title}`;
    if (pred) return `火力交锋推演中，当波胜率 ${Math.round(Number(pred.win_prob || 0) * 100)}%。`;
    return "全弹装填完毕，随时准备掩护博士推进战线！";
  }
  if (topAdv && topAdv.title) return `随时待命中！推荐手操：${topAdv.title}`;
  return (typeof currentPerceptionMode === "string" && currentPerceptionMode === "packet_fast")
    ? "免填端口，支持 MuMu12 和 PC 官服。"
    : "企鹅物流随时待命！";
}

function renderExusiaiMascot(mem, ov) {
  const card = byId("exusiaiMascotCard");
  const img = byId("exusiaiAvatarImg");
  const tag = byId("exusiaiMoodTag");
  const speech = byId("exusiaiSpeech");
  if (!card || !img) return;

  const { pred, advice } = resolveAdvisorSnapshot(mem, ov);
  const pkt = currentPacketStatus;
  const archived = Boolean(mem?.packet_status && !pkt);
  const mood = archived ? "idle" : inferExusiaiMood(mem, ov);
  const meta = EXUSIAI_MOOD_META[mood] || EXUSIAI_MOOD_META.idle;

  card.classList.remove("mood-idle", "mood-battle", "mood-alert", "mood-victory");
  card.classList.add("mood-" + mood);

  if (img.dataset.mood !== mood) {
    img.dataset.mood = mood;
    img.dataset.fbApplied = "0";
    img.src = `/api/theme-asset?name=exusiai_${mood}.png`;
    img.onerror = () => onThemeImgError(img, `exusiai_${mood}`);
  }
  if (tag) {
    tag.textContent = meta.tag;
    tag.className = "exusiai-mood-tag" + (meta.cls ? " " + meta.cls : "");
  }
  if (speech) {
    const text = archived
      ? ({
          running: "正在等待本次抓包读数。",
          stopping: "正在停止任务。",
          offline: "服务断开，等待重新连接。",
        }[packetTaskState] || "上次对局 · 抓包未运行")
      : buildExusiaiSpeech(mood, pred, advice, pkt);
    speech.textContent = text;
    speech.title = text;
  }
}

function renderBattleAdvisor(mem, ov) {
  const { pred, advice } = resolveAdvisorSnapshot(mem, ov);
  latestAdvisorData = advice;

  const panelEl = byId("advisorPanel");
  const hasPredOrAdvice = Boolean(pred || (advice && Array.isArray(advice.advices) && advice.advices.length));
  if (panelEl) panelEl.classList.toggle("is-idle", !hasPredOrAdvice);

  const basisEl = byId("advisorBasisPill");
  const engineEl = byId("advisorEngineTag");
  const winEl = byId("advWinProb");
  const hpEl = byId("advHpDelta");
  const clearEl = byId("advClearProb");
  const powerEl = byId("advPowerScore");
  const threatsEl = byId("advisorThreats");
  const listEl = byId("advisorList");

  if (basisEl) {
    if (!pred) {
      basisEl.textContent = "等待对局数据";
    } else {
      basisEl.textContent = pred.sim_basis === "exact_wave"
        ? `R${pred.round_num || "-"} · 精确波次`
        : `R${pred.round_num || "-"} · 轮次加权推演`;
    }
  }
  if (engineEl) {
    const isPacketFast = typeof currentPerceptionMode === "string" && currentPerceptionMode === "packet_fast";
    engineEl.textContent = advice && advice.engine_name
      ? `建议引擎：${advice.engine_name}`
      : (isPacketFast ? "纯旁路实时推演" : "影子推演");
  }

  if (pred) {
    const winPct = Math.round(Number(pred.win_prob || 0) * 100);
    const clearPct = Math.round(Number(pred.projected_clear_prob || 0) * 100);
    const expLoss = Number(pred.expected_hp_loss || 0);
    const hpAfter = Number(pred.projected_hp_after ?? 0);
    const power = Math.round(Number(pred.combat_power_score || 0));

    if (winEl) {
      winEl.textContent = `${winPct}%`;
      winEl.className = "tnum " + (winPct >= 75 ? "is-ok" : (winPct >= 45 ? "is-amber" : "is-danger"));
    }
    if (hpEl) {
      hpEl.textContent = expLoss <= 0.1
        ? `保血 · 余 ${Math.round(hpAfter)}`
        : `-${expLoss.toFixed(1)} · 余 ${Math.round(hpAfter)}`;
      hpEl.className = "tnum " + (expLoss <= 0.1 ? "is-ok" : (hpAfter <= 5 ? "is-danger" : "is-amber"));
    }
    if (clearEl) {
      clearEl.textContent = `${clearPct}%`;
      clearEl.className = "tnum " + (clearPct >= 70 ? "is-ok" : (clearPct >= 40 ? "is-amber" : "is-danger"));
    }
    if (powerEl) {
      powerEl.textContent = `${power} / 100`;
      powerEl.className = "tnum is-halo";
    }

    if (threatsEl) {
      const threats = Array.isArray(pred.key_threats) ? pred.key_threats : [];
      if (threats.length) {
        threatsEl.innerHTML = threats.slice(0, 4).map(t => {
          const sev = String(t.severity || "medium");
          const laneTag = t.lane === "upper" ? "上路 · " : (t.lane === "lower" ? "下路 · " : "");
          return `<span class="threat-chip sev-${escHtml(sev)}">${escHtml(laneTag + (t.message || t.code || "威胁预警"))}</span>`;
        }).join("");
      } else {
        threatsEl.innerHTML = '<span class="threat-chip is-safe">防线稳固 · 当前候选波次无明显漏怪缺口</span>';
      }
    }
  } else {
    if (winEl) { winEl.textContent = "-"; winEl.className = "tnum"; }
    if (hpEl) { hpEl.textContent = "-"; hpEl.className = "tnum"; }
    if (clearEl) { clearEl.textContent = "-"; clearEl.className = "tnum"; }
    if (powerEl) { powerEl.textContent = "-"; powerEl.className = "tnum"; }
    if (threatsEl) {
      threatsEl.innerHTML = '<span class="threat-chip">暂无战斗推演快照 · 进入对局休整期或回放抓包后自动计算</span>';
    }
  }

  const advices = (advice && Array.isArray(advice.advices)) ? advice.advices.slice(0, 3) : [];
  if (!listEl) return;
  if (!advices.length) {
    listEl.innerHTML = '<div class="advisor-empty-note">等待本局手操建议。</div>';
    return;
  }
  listEl.innerHTML = advices.map((adv, i) => {
    const rank = Number(adv.rank || (i + 1));
    const kind = String(adv.kind || "").toLowerCase();
    const kindCn = ADVICE_KIND_LABELS[kind] || kind || "建议";
    const confPct = Math.round(Number(adv.confidence || 0) * 100);
    const wpDelta = adv.win_prob_delta !== null && adv.win_prob_delta !== undefined
      ? ` · 胜率 ${adv.win_prob_delta >= 0 ? "+" : ""}${Math.round(Number(adv.win_prob_delta) * 100)}%`
      : "";
    const target = adv.board_arrow?.to_cell;
    const location = Array.isArray(target) && target.length === 2
      ? " · 目标 (" + escHtml(target.join(", ")) + ")" : "";
    return (
      `<article class="adv-card rank-${rank}" data-adv-idx="${i}">` +
      `<div class="adv-card-top"><span class="adv-rank-pill">#${rank} ${escHtml(kindCn)}</span>` +
      `<span class="adv-conf tnum">${confPct}%${escHtml(wpDelta)}</span></div>` +
      `<div class="adv-title" title="${escHtml(adv.title || "")}">${escHtml(adv.title || "待决策")}${location}</div>` +
      `<div class="adv-reason" title="${escHtml(adv.reason || "")}">${escHtml(adv.reason || "基于当前 AI 评估排序")}</div>` +
      `</article>`
    );
  }).join("");
}

function applyOverlayStatusUI(st) {
  const btn = byId("btnOverlayToggle");
  const lbl = byId("overlayToggleLabel");
  if (!btn || !lbl) return;
  const resolved = (st && typeof st === "object" && st.status && typeof st.status === "object")
    ? { ...st.status, error: st.status.error || st.error || "" }
    : st;
  if (!resolved || typeof resolved !== "object") {
    btn.removeAttribute("aria-pressed");
    btn.className = "btn-overlay-toggle is-unavailable";
    lbl.textContent = "悬浮窗待接";
    return;
  }
  overlayAvailable = Boolean(resolved.available);
  overlayRunning = Boolean(resolved.running);
  btn.setAttribute("aria-pressed", String(overlayRunning));
  if (!overlayAvailable) {
    btn.className = "btn-overlay-toggle is-unavailable";
    btn.title = resolved.error || "当前环境未安装 PySide6 悬浮窗组件";
    lbl.textContent = "悬浮窗未就绪";
  } else if (overlayRunning) {
    btn.className = "btn-overlay-toggle is-running";
    btn.title = "点击关闭棋盘透明悬浮窗（游戏内支持 Ctrl+Shift+O / Ctrl+Shift+L）";
    lbl.textContent = "悬浮窗: 开";
  } else {
    btn.className = "btn-overlay-toggle";
    btn.title = "点击开启游戏棋盘透明悬浮窗";
    lbl.textContent = "悬浮窗: 关";
  }
}

async function pollOverlayStatus() {
  try {
    const res = await fetch("/api/overlay/status", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    applyOverlayStatusUI(data);
  } catch (_e) {
    // 后端未开启悬浮窗路由时静默忽略
  }
}

async function toggleDesktopOverlay() {
  const btn = byId("btnOverlayToggle");
  if (btn) btn.disabled = true;
  try {
    const res = await fetch("/api/overlay/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await res.json();
    const nextStatus = (data && typeof data.status === "object" && data.status) ? data.status : data;
    applyOverlayStatusUI(nextStatus);
    if (!res.ok || data.ok === false) {
      showToast(data.error || (nextStatus && nextStatus.error) || data.message || "悬浮窗切换未就绪");
    } else {
      const isRunning = Boolean(nextStatus && nextStatus.running);
      showToast(isRunning ? "棋盘透明悬浮窗已启动（Ctrl+Shift+L 切换穿透/拖拽）" : "棋盘透明悬浮窗已关闭");
    }
  } catch (_e) {
    showToast("悬浮窗控制接口暂不可用");
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function pollOverlayState() {
  try {
    const res = await fetch("/api/overlay-state", { cache: "no-store" });
    if (!res.ok) return;
    const ov = await res.json();
    if (!ov || typeof ov !== "object") return;
    latestOverlayState = ov;
    const curMem = typeof latestAiMemory !== "undefined" ? latestAiMemory : null;
    renderExusiaiMascot(curMem, ov);
    renderBattleAdvisor(curMem, ov);
  } catch (_e) {
    // 静默容错
  }
}

function syncAdvisorWithMemory(mem) {
  if (typeof latestAiMemory !== "undefined") {
    latestAiMemory = isSubstantiveAdvisorMem(mem) ? mem : null;
  }
  const curOv = typeof latestOverlayState !== "undefined" ? latestOverlayState : null;
  renderPacketStatus(currentPacketStatus);
  renderExusiaiMascot(mem, curOv);
  renderBattleAdvisor(mem, curOv);
}

function initExusiaiThemeUI() {
  installPacketSourceStartHook();
  loadPerceptionPrefs();
  syncPacketPresetUI();
  renderExusiaiMascot(latestAiMemory, latestOverlayState);
  renderBattleAdvisor(latestAiMemory, latestOverlayState);
  pollOverlayStatus();
  pollOverlayState();
}
