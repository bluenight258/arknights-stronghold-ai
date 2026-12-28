// Release descriptions are text. Requests identify a server-listed file by its SHA-256 only.
(() => {
  const el = id => document.getElementById(id);
  const dlg = el("programUpdates"), version = el("updateVersion"), file = el("updatePackage");
  const check = el("checkProgramUpdates"), download = el("updateDownload");
  const install = el("updateInstall"), cancel = el("updateCancel"), folder = el("updateFolder");
  const msg = el("updateMessage"), confirmBox = el("updateConfirmBox");
  let status = { releases: [] }, timer = 0, serial = 0, pending = false, confirmation = null;
  const mb = n => (n / 1e6).toFixed(1) + " MB";
  const selected = () => status.releases.find(r => r.tag === version.value);
  const asset = () => selected()?.packages.find(p => p.sha256 === file.value);

  function notice(text, failed = false, ok = false) {
    msg.classList.toggle("failed", failed);
    msg.classList.toggle("success", !failed && ok);
    msg.textContent = text;
  }

  function controls() {
    const p = asset(), busy = Boolean(status.busy || pending);
    const ready = p && status.ready === p.sha256;
    const confirming = confirmation !== null;
    version.disabled = file.disabled = check.disabled = busy || confirming;
    el("updateActions").hidden = confirming;
    cancel.hidden = !status.busy || !["check", "download", "unpack"].includes(status.action);
    cancel.disabled = pending;
    cancel.textContent = status.action === "download" ? "取消下载" : "取消操作";
    download.hidden = !p || busy || ready;
    folder.hidden = !ready || busy || !status.windows;
    install.hidden = !ready || busy || (p.kind === "portable" ? status.extracted : !status.windows);
    install.textContent = p?.kind === "portable" ? "解压到新目录" : "打开安装程序";
    el("updateLocation").hidden = !ready;
    if (ready) {
      el("updateLocation").textContent = "保存位置 · 下载 / StrongholdAI / " + selected().tag
        + (status.extracted && p.kind === "portable" ? " / Portable" : "");
    }
    el("updateTransfer").hidden = !status.busy || !status.total;
    if (status.busy && status.total) {
      const percent = Math.min(100, status.done / status.total * 100);
      el("updateProgress").value = percent;
      el("updatePercent").textContent = percent.toFixed(1) + "%   ·   " + mb(status.done) + " / " + mb(status.total);
    }
    el("openProgramUpdates").classList.toggle("busy", busy);
    check.textContent = status.action === "check" ? "正在检查…" : "检查更新";
    check.classList.toggle("btn-primary", !p);
  }

  function renderFile() {
    const r = selected(), p = asset();
    if (!r || !p) { controls(); return; }
    const direction = r.direction;
    const labels = [direction < 0 ? "历史版本" : direction === 0 ? "同版本号" : "可升级", "游戏 " + r.game];
    if (r.tag === status.releases[0].tag) labels.push("最新发布");
    el("updateBadge").textContent = labels.join("  ·  ");
    el("updateName").textContent = r.name || r.tag;
    el("updateDate").textContent = r.date;
    el("updateNotes").textContent = r.notes.replace(/^#{1,6}\s+/gm, "")
      .replace(/\[([^\]\n]+)\]\(https?:\/\/[^)\n]+\)/g, "$1")
      .replace(/\*{2}/g, "").replace(/\x60/g, "")
      .split("\n").filter(line => !/^\s*\|[\s:|-]+\|\s*$/.test(line))
      .map(line => /^\s*\|.*\|\s*$/.test(line)
        ? line.trim().slice(1, -1).split("|").map(cell => cell.trim()).join("  ·  ") : line)
      .join("\n") || "此版本没有提供更新说明。";
    el("updateNotes").scrollTop = 0;
    el("updateFileName").textContent = p.name + "  ·  " + mb(p.size);
    el("updateDigest").textContent = p.sha256;
    const warnings = [];
    if (direction < 0) warnings.push("所选版本较旧，请使用新目录并保留当前版本。");
    if (r.game !== status.game) warnings.push("适用游戏版本不同，请确认兼容性。");
    if (p.edition !== "demand") warnings.push("含内置模型，可能包含已下架的模型，也可能没有独立模型库和程序更新入口。");
    if (direction === 0 && status.demand && p.edition !== "demand") warnings.push("这是同版本号的其他发行包。");
    el("updateCompatibility").textContent = warnings.join("") || "按需版。升级前请保留模型库和预设，使用新目录安装。";
    el("updateCompatibility").classList.toggle("standard", !warnings.length);
    controls();
  }

  function renderPackages(prefer = "") {
    file.replaceChildren();
    const r = selected();
    if (!r) { controls(); return; }
    const editions = { demand: "按需版", full: "完整版", alphaark: "AlphaArk 版" };
    for (const p of r.packages) {
      const name = editions[p.edition] + " · " + (p.kind === "setup" ? "安装包" : "便携 ZIP");
      file.add(new Option(name + " · " + mb(p.size), p.sha256));
    }
    if (r.packages.some(p => p.sha256 === prefer)) file.value = prefer;
    renderFile();
  }

  function render(data) {
    const prevTag = version.value, prevSha = file.value;
    const rebuild = !version.options.length || JSON.stringify(status.releases) !== JSON.stringify(data.releases);
    status = data;
    el("updateCurrent").textContent = "当前 V" + data.current + (data.demand ? " · 按需版" : "");
    el("updateChoices").hidden = !data.releases.length;
    if (rebuild && data.releases.length) {
      version.replaceChildren();
      const prefer = data.busy && data.target ? data.target : prevSha || data.ready;
      for (const r of data.releases) {
        version.add(new Option("V" + r.version + " · " + r.game, r.tag));
      }
      const match = data.releases.find(r => r.packages.some(p => p.sha256 === prefer))
        || data.releases.find(r => r.tag === prevTag);
      if (match) version.value = match.tag;
      renderPackages(prefer);
    }
    const text = data.message || "点击「检查更新」获取可选版本。不会自动下载或安装。";
    notice(text, data.failed, Boolean(data.ready && !data.busy && data.ready === file.value));
    controls();
    if (data.busy) timer = setTimeout(() => refresh(), 550);
  }

  async function refresh(action, sha) {
    clearTimeout(timer);
    const id = ++serial;
    pending = true;
    controls();
    const url = "/api/program-updates";
    try {
      if (action) {
        const response = await fetch(url, {
          method: "POST", headers: { "Content-Type": "application/json", "X-Stronghold-Update": "1" },
          body: JSON.stringify(sha ? { action, sha256: sha } : { action })
        });
        const result = await response.json();
        if (!response.ok) throw Error(result.message || result.error || "请求失败");
      }
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) throw Error("请从本机工作台打开程序更新。");
      const data = await response.json();
      if (id !== serial) return;
      pending = false;
      render(data);
    } catch (err) {
      if (id !== serial) return;
      pending = false;
      notice(err.message || "读取更新状态失败，请重新打开更新窗口。", true);
      if (status.busy) timer = setTimeout(() => refresh(), 1500);
      controls();
    }
  }

  function ask(action) {
    const r = selected(), p = asset();
    if (!p || !r || status.busy || pending) return;
    confirmation = { action, sha: p.sha256 };
    const setup = p.kind === "setup";
    const prompt = action === "download"
      ? "将从 GitHub 下载 " + mb(p.size) + "，只保存并校验文件。"
      : setup ? "将启动 Windows 安装程序，请选新的空目录。保留原程序、预设和模型库。"
              : "将解压到下载目录下新建的 Portable 文件夹。保留旧版和原有数据。";
    el("updateWarning").textContent = "V" + r.version + " · " + file.selectedOptions[0].text + "。" + prompt;
    el("updateConfirm").textContent = action === "download" ? "确认下载" : setup ? "确认启动安装" : "确认解压";
    confirmBox.hidden = false;
    controls();
    el("updateBack").focus();
  }

  function resetConfirmation() {
    confirmation = null;
    confirmBox.hidden = true;
    controls();
  }

  function open() {
    resetConfirmation();
    if (!dlg.open) dlg.showModal();
    refresh();
  }
  el("openProgramUpdates").onclick = el("settingsProgramUpdates").onclick = open;
  el("closeProgramUpdates").onclick = () => dlg.close();
  dlg.onclose = resetConfirmation;
  version.onchange = () => { renderPackages(); notice("已选 V" + selected().version + "，请确认下载内容。"); };
  file.onchange = () => { renderFile(); notice("已选择 " + file.selectedOptions[0].text); };
  check.onclick = () => refresh("check");
  download.onclick = () => ask("download");
  install.onclick = () => ask("install");
  cancel.onclick = () => refresh("cancel");
  folder.onclick = () => refresh("folder", file.value);
  el("updateBack").onclick = resetConfirmation;
  el("updateConfirm").onclick = () => {
    const request = confirmation;
    resetConfirmation();
    if (request && request.sha === file.value) refresh(request.action, request.sha);
  };
})();
