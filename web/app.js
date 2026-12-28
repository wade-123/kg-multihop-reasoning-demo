const REPO_URL = "https://github.com/wade-123/kg-multihop-reasoning-demo";

const state = {
  modes: [],
  mode: "hybrid",
  samples: [],
  benchmark: null,
  running: false,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const FLAG_LABELS = {
  NO_EVIDENCE: "无证据路径",
  LOW_CONFIDENCE: "置信度偏低",
  WEAK_CONTRAST: "对比边界弱",
  ORDER_INCONSISTENT: "关系顺序不一致",
  ENTITY_NOT_LINKED: "实体未链接",
  TARGET_TYPE_UNKNOWN: "目标类型不明",
  TYPE_MISMATCH: "类型不匹配",
};

const TYPE_LABELS = {
  person: "学者",
  institution: "机构",
  city: "城市",
  field: "领域",
  paper: "论文",
  venue: "会议 / 期刊",
  award: "奖项",
};

const NODE_COLORS = {
  person: "#0d7468",
  institution: "#315d8b",
  city: "#607d6e",
  field: "#8d6a9f",
  paper: "#6c7c87",
  venue: "#b0654c",
  award: "#c59534",
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function switchTab(tab) {
  $$(".nav-link").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tab));
  $$(".view").forEach((view) => view.classList.toggle("active", view.id === `view-${tab}`));
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function initModes() {
  const grid = $("#mode-grid");
  grid.innerHTML = "";
  state.modes.forEach((mode) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `mode-btn${mode.id === state.mode ? " active" : ""}`;
    button.dataset.mode = mode.id;
    button.textContent = mode.label;
    button.title = mode.id;
    button.addEventListener("click", () => {
      state.mode = mode.id;
      $$(".mode-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === state.mode));
    });
    grid.appendChild(button);
  });
}

function initSamples() {
  const list = $("#sample-list");
  list.innerHTML = "";
  state.samples.slice(0, 7).forEach((query) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample";
    button.textContent = query;
    button.addEventListener("click", () => {
      $("#query-input").value = query;
      updateCharCount();
      runQuery();
    });
    list.appendChild(button);
  });
}

function updateCharCount() {
  const input = $("#query-input");
  $("#char-count").textContent = `${input.value.length} / 300`;
}

function flagClass(flag) {
  if (["LOW_CONFIDENCE", "ORDER_INCONSISTENT", "WEAK_CONTRAST", "NO_EVIDENCE"].includes(flag)) return "flag";
  return "flag neutral";
}

function renderFlags(result) {
  const container = $("#flags");
  container.innerHTML = "";
  const flags = result.risk_flags || [];
  if (!flags.length) {
    const chip = document.createElement("span");
    chip.className = "flag good";
    chip.textContent = result.abstained ? "未作答" : "证据校验通过";
    container.appendChild(chip);
  } else {
    flags.forEach((flag) => {
      const chip = document.createElement("span");
      chip.className = flagClass(flag);
      chip.textContent = FLAG_LABELS[flag] || flag;
      chip.title = flag;
      container.appendChild(chip);
    });
  }
  const meta = document.createElement("span");
  meta.className = "flag neutral";
  meta.textContent = `${result.trace?.visited ?? 0} 个搜索状态 · ${result.ranked_answers?.length ?? 0} 个候选`;
  container.appendChild(meta);
}

function svgEl(name, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, String(value)));
  return el;
}

function renderGraph(result) {
  const stage = $("#graph-stage");
  stage.innerHTML = "";
  const path = result.path;
  if (!path || !path.nodes?.length) {
    stage.innerHTML = `
      <div class="empty-graph">
        <div class="constellation" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
        <p>${result.abstained ? "没有找到可用证据路径，系统选择拒答。" : "暂无路径。"}</p>
      </div>`;
    $("#graph-caption").textContent = "等待新的证据路径";
    return;
  }
  const nodes = path.nodes;
  const step = 210;
  const width = Math.max(720, nodes.length * step + 90);
  const height = 240;
  const svg = svgEl("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "证据路径图" });
  const defs = svgEl("defs");
  const marker = svgEl("marker", {
    id: "arrow-head", viewBox: "0 0 10 10", refX: "8.5", refY: "5",
    markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse",
  });
  marker.appendChild(svgEl("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: "#8ba19b" }));
  defs.appendChild(marker);
  svg.appendChild(defs);

  const y = 128;
  const xs = nodes.map((_, index) => width / 2 + (index - (nodes.length - 1) / 2) * step);
  for (let i = 0; i < nodes.length - 1; i += 1) {
    const x1 = xs[i] + 68;
    const x2 = xs[i + 1] - 70;
    const line = svgEl("line", { x1, y1: y, x2, y2: y, stroke: "#8ba19b", "stroke-width": "1.7", "marker-end": "url(#arrow-head)" });
    svg.appendChild(line);
    const relation = path.relations[i] || "";
    const mid = (x1 + x2) / 2;
    const labelGroup = svgEl("g", { transform: `translate(${mid}, ${y - 31})` });
    const rectWidth = Math.max(68, relation.length * 14 + 22);
    labelGroup.appendChild(svgEl("rect", { x: -rectWidth / 2, y: -12, width: rectWidth, height: 25, rx: 12, fill: "#fffdf8", stroke: "#d9dfd8" }));
    const text = svgEl("text", { x: 0, y: 4, "text-anchor": "middle", "font-size": "11.5", fill: "#4e6360", "font-family": "Segoe UI, Microsoft YaHei, sans-serif", "font-weight": "600" });
    text.textContent = relation;
    labelGroup.appendChild(text);
    svg.appendChild(labelGroup);
  }
  nodes.forEach((node, index) => {
    const color = NODE_COLORS[node.type] || "#72817d";
    const isAnswer = index === nodes.length - 1;
    const group = svgEl("g", { transform: `translate(${xs[index]}, ${y})` });
    if (isAnswer) {
      group.appendChild(svgEl("rect", { x: -75, y: -43, width: 150, height: 88, rx: 19, fill: "rgba(217,107,56,.09)", stroke: "rgba(217,107,56,.36)", "stroke-dasharray": "4 4" }));
    }
    group.appendChild(svgEl("rect", { x: -66, y: -33, width: 132, height: 66, rx: 16, fill: "#fffdf8", stroke: color, "stroke-width": isAnswer ? "2.2" : "1.3" }));
    group.appendChild(svgEl("circle", { cx: -48, cy: 0, r: 13, fill: color }));
    const typeGlyph = svgEl("text", { x: -48, y: 4, "text-anchor": "middle", "font-size": "10", "font-weight": "700", fill: "#fff", "font-family": "Segoe UI, sans-serif" });
    typeGlyph.textContent = (TYPE_LABELS[node.type] || node.type || "?")[0];
    group.appendChild(typeGlyph);
    const nameText = svgEl("text", { x: 20, y: -1, "text-anchor": "middle", "font-size": "11.5", "font-weight": "700", fill: "#1c2c2a", "font-family": "Segoe UI, Microsoft YaHei, sans-serif" });
    nameText.textContent = node.name.length > 9 ? `${node.name.slice(0, 8)}…` : node.name;
    const title = svgEl("title");
    title.textContent = `${node.name}（${TYPE_LABELS[node.type] || node.type}）`;
    group.appendChild(title);
    group.appendChild(nameText);
    const subText = svgEl("text", { x: 20, y: 15, "text-anchor": "middle", "font-size": "9.5", fill: "#7e8d89", "font-family": "Segoe UI, Microsoft YaHei, sans-serif" });
    subText.textContent = TYPE_LABELS[node.type] || node.type;
    group.appendChild(subText);
    svg.appendChild(group);
  });
  stage.appendChild(svg);
  $("#graph-caption").textContent = result.abstained ? "路径已被风险门控拦截" : "橙色虚线框为最终答案";
}

function renderEvidence(result) {
  const evidenceList = $("#evidence-list");
  const rankList = $("#rank-list");
  evidenceList.innerHTML = "";
  rankList.innerHTML = "";
  const edges = result.path?.edges || [];
  if (!edges.length) {
    evidenceList.innerHTML = '<p class="muted">没有通过校验的证据链。</p>';
  } else {
    edges.forEach((edge, index) => {
      const item = document.createElement("div");
      item.className = "evidence-item";
      item.innerHTML = `
        <span class="evidence-num">${index + 1}</span>
        <div><strong>${escapeHtml(edge.source)} —${escapeHtml(edge.relation)}→ ${escapeHtml(edge.target)}</strong>
        <small>${escapeHtml(edge.evidence || "图谱事实")}</small></div>`;
      evidenceList.appendChild(item);
    });
  }
  const ranked = result.ranked_answers || [];
  if (!ranked.length) {
    rankList.innerHTML = '<p class="muted">当前问题没有候选答案。</p>';
  } else {
    ranked.slice(0, 5).forEach((item, index) => {
      const row = document.createElement("div");
      row.className = "rank-item";
      row.innerHTML = `
        <span class="rank-no">${String(index + 1).padStart(2, "0")}</span>
        <span class="rank-answer" title="${escapeHtml(item.relations.join(" → "))}">${escapeHtml(item.answer)}</span>
        <span class="rank-score">${Number(item.score).toFixed(3)}</span>`;
      rankList.appendChild(row);
    });
  }
}

function renderResult(result) {
  const abstained = result.abstained;
  $("#answer-kicker").textContent = abstained ? "风险门控已拦截" : "推理完成 · 答案";
  const answerValue = $("#answer-value");
  answerValue.textContent = abstained ? "拒绝作答" : result.answer;
  answerValue.classList.toggle("abstained", abstained);
  $("#answer-sub").textContent = abstained
    ? "证据不足或未通过校验，系统不猜测答案。"
    : `${TYPE_LABELS[result.path.answer_type] || result.path.answer_type} · 经过 ${result.path.relations.length} 跳证据路径`;
  const confidence = Number(result.confidence) * 100;
  $("#confidence-value").textContent = `${confidence.toFixed(0)}%`;
  $("#confidence-ring").style.setProperty("--p", Math.max(0, Math.min(100, confidence)));
  $("#mode-tag").textContent = result.mode_label || result.mode;
  $("#explanation").textContent = result.explanation;
  renderFlags(result);
  renderGraph(result);
  renderEvidence(result);
  $("#trace-line").innerHTML = `
    <span>模式：${escapeHtml(result.mode)}</span>
    <span>查询理解：${escapeHtml(result.anchors.map((item) => item.name).join(" / ") || "未链接")} → ${escapeHtml(TYPE_LABELS[result.target_type] || result.target_type || "未知")}</span>
    <span>延迟：${Number(result.latency_ms).toFixed(2)} ms</span>`;
}

async function runQuery() {
  if (state.running) return;
  const input = $("#query-input");
  const query = input.value.trim();
  if (!query) {
    input.focus();
    return;
  }
  state.running = true;
  const button = $("#run-button");
  button.disabled = true;
  button.querySelector(".run-text").textContent = "推理中…";
  $("#answer-kicker").textContent = "正在搜索证据路径";
  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode: state.mode }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "请求失败");
    renderResult(payload.result);
  } catch (error) {
    $("#answer-kicker").textContent = "请求失败";
    $("#answer-sub").textContent = error.message;
  } finally {
    state.running = false;
    button.disabled = false;
    button.querySelector(".run-text").textContent = "开始推理";
  }
}

function renderMetricCards(metrics) {
  const full = metrics.hybrid || {};
  const items = [
    [Number(full.hit1).toFixed(3), "完整混合 · Hit@1"],
    [Number(full.mrr).toFixed(3), "完整混合 · MRR"],
    [Number(full.unanswerable_rejection_rate).toFixed(3), "不可答拒答率"],
    [Number(full.hallucination_rate).toFixed(3), "已作答中的错误率"],
  ];
  $("#metric-cards").innerHTML = items
    .map(([value, label]) => `<div class="metric-card"><span>${value}</span><small>${label}</small></div>`)
    .join("");
}

function renderMetricTable(benchmark) {
  const metrics = benchmark.metrics || {};
  const order = ["greedy", "beam", "astar", "mcts", "ensemble", "ensemble_ga", "hybrid_nogate", "hybrid"];
  const tbody = $("#metric-table tbody");
  tbody.innerHTML = "";
  order.forEach((mode) => {
    const item = metrics[mode];
    if (!item) return;
    const row = document.createElement("tr");
    if (mode === "hybrid") row.className = "highlight";
    const label = benchmark.mode_labels?.[mode] || mode;
    row.innerHTML = `
      <td>${escapeHtml(label)}</td>
      <td>${Number(item.hit1).toFixed(3)}</td>
      <td>${Number(item.mrr).toFixed(3)}</td>
      <td>${Number(item.unanswerable_rejection_rate).toFixed(3)}</td>
      <td>${Number(item.hallucination_rate).toFixed(3)}</td>
      <td>${Number(item.selective_accuracy).toFixed(3)}</td>`;
    tbody.appendChild(row);
  });
}

function renderBars(benchmark) {
  const metrics = benchmark.metrics || {};
  const order = ["greedy", "beam", "astar", "ensemble", "ensemble_ga", "hybrid"];
  const shortNames = { greedy: "贪心", beam: "Beam", astar: "A*", ensemble: "集成", ensemble_ga: "集成+GA", hybrid: "完整" };
  const specs = [
    ["Hit@1（可答）", "hit1"],
    ["选择性准确率", "selective_accuracy"],
    ["不可答拒答率", "unanswerable_rejection_rate"],
  ];
  const container = $("#bar-chart");
  container.innerHTML = "";
  specs.forEach(([title, key]) => {
    const values = order.map((mode) => ({ mode, value: Number(metrics[mode]?.[key] ?? 0) }));
    const best = Math.max(...values.map((item) => item.value));
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `<div class="bar-row-head"><span>${title}</span><strong>${best.toFixed(3)}</strong></div>`;
    const bars = document.createElement("div");
    bars.className = "bars";
    values.forEach(({ mode, value }) => {
      const col = document.createElement("div");
      col.className = "bar-col";
      col.innerHTML = `
        <span class="bar-val">${value.toFixed(2)}</span>
        <div class="bar${mode === "hybrid" ? " acc" : ""}" style="height:${Math.max(3, value * 78)}px" title="${shortNames[mode]}：${value.toFixed(3)}"></div>
        <span class="bar-label">${shortNames[mode]}</span>`;
      bars.appendChild(col);
    });
    row.appendChild(bars);
    container.appendChild(row);
  });
}

async function boot() {
  $("#repo-link").href = REPO_URL;
  const [statsResponse, benchmarkResponse] = await Promise.all([
    fetch("/api/stats"),
    fetch("/api/benchmark"),
  ]);
  const statsPayload = await statsResponse.json();
  const benchmarkPayload = await benchmarkResponse.json();
  state.modes = statsPayload.modes || [];
  state.samples = statsPayload.samples || [];
  state.benchmark = benchmarkPayload.benchmark || {};
  $("#stat-nodes").textContent = statsPayload.stats.nodes;
  $("#stat-edges").textContent = statsPayload.stats.edges;
  $("#stat-modes").textContent = state.modes.length;
  initModes();
  initSamples();
  if (state.benchmark.metrics) {
    renderMetricCards(state.benchmark.metrics);
    renderMetricTable(state.benchmark);
    renderBars(state.benchmark);
  }
  updateCharCount();
  await runQuery();
}

$$(".nav-link").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
$("#query-input").addEventListener("input", updateCharCount);
$("#query-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    runQuery();
  }
});
$("#run-button").addEventListener("click", runQuery);

boot().catch((error) => {
  $("#answer-kicker").textContent = "系统加载失败";
  $("#answer-sub").textContent = error.message;
});
