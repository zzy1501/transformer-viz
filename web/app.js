"use strict";

/* Transformer 内部观测台 —— 前端
 *
 * 两个视图共用状态：
 *   细节   : 单模型 × 单层 × 单头 的注意力 + 输出分布 + logit lens
 *   流程对比: 同一输入喂多个模型，并排看逐层流程，可点层下钻回细节
 *
 * 性能约定：
 *   - 温度 / top-k 全在前端用已有概率重算，不打服务端
 *   - 注意力矩阵按 层×头 分片拉取；流程图用 24×24 缩略图
 */

const $ = (id) => document.getElementById(id);

const S = {
  text: "",
  models: [],
  mode: "mock",
  model: null,
  trace: null,
  layer: 0,
  head: 0,
  pattern: null,
  hover: null,
  temp: 0.8,
  topk: 10,
  busy: false,
  tab: "detail",
  cmpModels: [],
  cmp: null,
};

/* ---------------------------------------------------------------- 基础 */

async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function setBadge(text, cls) {
  const el = $("badge");
  el.textContent = text;
  el.className = "badge" + (cls ? " " + cls : "");
}

function setBusy(on) {
  S.busy = on;
  ["trace", "gen", "ablate", "compare"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = on;
  });
}

/* 0 -> 深蓝, 0.5 -> 青, 1 -> 黄 */
function ramp(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [[13, 20, 32], [31, 111, 139], [76, 201, 240], [255, 209, 102]];
  const x = t * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  const a = stops[i], b = stops[i + 1];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}

/* ------------------------------------------------------------ 模型列表 */

async function loadModels() {
  const res = await fetch("/api/models");
  const d = await res.json();
  S.models = d.models || [];
  S.mode = d.mode || "mock";
  if (!S.models.length) throw new Error("服务端没有可用模型");

  // 默认选层数最多的（信息量最大）
  S.model = S.models[S.models.length - 1].name;

  const sel = $("model-select");
  sel.innerHTML = "";
  S.models.forEach((m) => {
    const o = document.createElement("option");
    o.value = m.name;
    o.textContent = m.label;
    sel.append(o);
  });
  sel.value = S.model;

  S.cmpModels = S.models.slice(0, Math.min(2, S.models.length)).map((m) => m.name);
  renderPicker();
}

function renderPicker() {
  const el = $("model-picker");
  el.innerHTML = "";
  S.models.forEach((m) => {
    const b = document.createElement("div");
    b.className = "chip" + (S.cmpModels.includes(m.name) ? " on" : "");
    b.innerHTML = '<span class="dot"></span><span class="nm"></span>';
    b.querySelector(".nm").textContent = m.label;
    b.onclick = () => {
      if (S.cmpModels.includes(m.name)) {
        if (S.cmpModels.length > 1) S.cmpModels = S.cmpModels.filter((x) => x !== m.name);
      } else {
        if (S.cmpModels.length >= 4) return;
        S.cmpModels.push(m.name);
      }
      renderPicker();
    };
    el.append(b);
  });
}

/* ------------------------------------------------------ 细节：token/层/头 */

function renderTokens() {
  const el = $("tokens");
  el.innerHTML = "";
  S.trace.tokens.forEach((t, i) => {
    const d = document.createElement("div");
    d.className = "token";
    d.dataset.i = i;

    const txt = document.createElement("span");
    txt.className = "txt";
    txt.textContent = t.replace(/\n/g, "\\n").replace(/\t/g, "\\t");

    const idx = document.createElement("span");
    idx.className = "idx";
    idx.textContent = i;

    d.append(txt, idx);
    el.append(d);
  });
}

function highlightTokens(row, col) {
  document.querySelectorAll(".token").forEach((el) => {
    const i = Number(el.dataset.i);
    el.classList.toggle("query", i === row);
    el.classList.toggle("key", col != null && i === col && col !== row);
  });
}

function renderLayers() {
  const el = $("layers");
  el.innerHTML = "";
  const norms = S.trace.resid_norm || [];
  const mx = Math.max(...norms, 1);

  norms.forEach((n, L) => {
    const d = document.createElement("div");
    d.className = "layer" + (L === S.layer ? " active" : "");

    const ln = document.createElement("span");
    ln.className = "ln";
    ln.textContent = "L" + L;

    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    fill.style.width = ((n / mx) * 100).toFixed(1) + "%";
    track.append(fill);

    const val = document.createElement("span");
    val.className = "val";
    val.textContent = n.toFixed(1);

    d.append(ln, track, val);
    d.onclick = () => {
      S.layer = L;
      renderLayers();
      updateLH();
      loadAttn();
    };
    el.append(d);
  });
}

function renderHeads() {
  const el = $("heads");
  el.innerHTML = "";
  const n = S.trace.meta.n_heads;
  for (let h = 0; h < n; h++) {
    const b = document.createElement("button");
    b.className = "head" + (h === S.head ? " active" : "");
    b.textContent = h;
    b.onclick = () => {
      S.head = h;
      renderHeads();
      updateLH();
      loadAttn();
    };
    el.append(b);
  }
}

function updateLH() {
  $("lh").textContent = `L${S.layer}·H${S.head}`;
}

/* ---------------------------------------------------------- 注意力矩阵 */

async function loadAttn() {
  if (!S.trace) return;
  try {
    const d = await api("/api/attn", {
      text: S.text, model: S.model, layer: S.layer, head: S.head,
    });
    S.pattern = d.pattern;
    S.hover = null;
    drawHeat();
  } catch (e) {
    setBadge("注意力加载失败：" + e.message, "err");
  }
}

function drawHeat() {
  const mat = S.pattern;
  if (!mat || !mat.length) return;

  const cvs = $("heat");
  const T = mat.length;
  const cell = Math.max(9, Math.min(56, Math.floor(560 / T)));
  const W = cell * T;

  const dpr = window.devicePixelRatio || 1;
  cvs.width = Math.round(W * dpr);
  cvs.height = Math.round(W * dpr);
  cvs.style.width = W + "px";
  cvs.style.height = W + "px";

  const ctx = cvs.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, W);

  let mx = 0;
  for (let i = 0; i < T; i++) {
    for (let j = 0; j <= i; j++) if (mat[i][j] > mx) mx = mat[i][j];
  }
  mx = mx || 1;
  $("legend-max").textContent = mx.toFixed(3);

  for (let i = 0; i < T; i++) {
    for (let j = 0; j < T; j++) {
      const v = mat[i][j];
      ctx.fillStyle = v === 0 ? "#0b0e14" : ramp(Math.pow(v / mx, 0.45));
      ctx.fillRect(j * cell, i * cell, cell, cell);
    }
  }

  if (S.hover) {
    ctx.strokeStyle = "rgba(255,209,102,.95)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(S.hover.col * cell + 0.5, S.hover.row * cell + 0.5, cell - 1, cell - 1);
    ctx.strokeStyle = "rgba(76,201,240,.45)";
    ctx.strokeRect(0.5, S.hover.row * cell + 0.5, W - 1, cell - 1);
  }

  if (cell >= 14) {
    ctx.strokeStyle = "rgba(0,0,0,.3)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= T; i++) {
      ctx.beginPath(); ctx.moveTo(i * cell + 0.5, 0); ctx.lineTo(i * cell + 0.5, W); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i * cell + 0.5); ctx.lineTo(W, i * cell + 0.5); ctx.stroke();
    }
  }
}

/* -------------------------------------------------------------- 输出分布 */

function adjusted() {
  const lt = S.trace.logits_top;
  const T = Math.max(S.temp, 0.01);
  const scaled = lt.probs.map((p) => Math.pow(Math.max(p, 1e-12), 1 / T));
  const s = scaled.reduce((a, b) => a + b, 0) || 1;
  const arr = scaled.map((p, i) => ({ token: lt.tokens[i], p: p / s }));
  arr.sort((a, b) => b.p - a.p);
  const keep = arr.slice(0, S.topk);
  const tot = keep.reduce((a, b) => a + b.p, 0) || 1;
  return keep.map((o) => ({ token: o.token, p: o.p / tot }));
}

function renderBars() {
  if (!S.trace) return;
  const el = $("bars");
  el.innerHTML = "";
  const dist = adjusted();
  const mx = dist.length ? dist[0].p : 1;

  dist.forEach((o) => {
    const row = document.createElement("div");
    row.className = "bar-row";

    const lab = document.createElement("span");
    lab.className = "lab";
    lab.textContent = o.token.replace(/\n/g, "\\n");
    lab.title = o.token;

    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    fill.style.width = ((o.p / mx) * 100).toFixed(1) + "%";
    track.append(fill);

    const pct = document.createElement("span");
    pct.className = "pct";
    pct.textContent = (o.p * 100).toFixed(1) + "%";

    row.append(lab, track, pct);
    el.append(row);
  });
}

function renderLens() {
  const el = $("lens");
  el.innerHTML = "";
  const lens = S.trace.logit_lens || [];
  if (!lens.length) return;
  const finalTok = lens[lens.length - 1].token;

  lens.forEach((o) => {
    const d = document.createElement("div");
    d.className = "lens-item" + (o.token === finalTok ? " hit" : "");

    const ln = document.createElement("span");
    ln.className = "ln";
    ln.textContent = "L" + o.layer;

    const tok = document.createElement("span");
    tok.className = "tok";
    tok.textContent = o.token;

    const p = document.createElement("span");
    p.className = "p";
    p.textContent = (o.prob * 100).toFixed(1) + "%";

    d.append(ln, tok, p);
    el.append(d);
  });
}

/* -------------------------------------------------------------- 细节主流程 */

async function runTrace(text, model) {
  if (S.busy || !text.trim()) return;
  setBusy(true);
  try {
    S.text = text;
    if (model) S.model = model;
    $("model-select").value = S.model;

    const d = await api("/api/trace", { text, model: S.model, top_k: 20 });
    S.trace = d;
    S.layer = Math.min(S.layer, d.meta.n_layers - 1);
    S.head = Math.min(S.head, d.meta.n_heads - 1);

    setBadge(
      `${d.label} · ${d.meta.n_layers}L×${d.meta.n_heads}H · ${d.tokens.length} token` +
        (d.truncated ? " · 已截断" : ""),
      S.mode === "mock" ? "mock" : ""
    );

    renderTokens();
    renderLayers();
    renderHeads();
    renderBars();
    renderLens();
    updateLH();
    await loadAttn();
  } catch (e) {
    setBadge("失败：" + e.message, "err");
  } finally {
    setBusy(false);
  }
}

/* ---------------------------------------------------------------- 对比 */

function lockIn(lens) {
  if (!lens || !lens.length) return 0;
  const finalTok = lens[lens.length - 1].token;
  let last = -1;
  for (let i = 0; i < lens.length; i++) if (lens[i].token !== finalTok) last = i;
  return last + 1;
}

function drawThumb(cvs, thumb) {
  if (!thumb || !thumb.length) return;
  const n = thumb.length;
  const px = 44;
  const dpr = window.devicePixelRatio || 1;
  cvs.width = px * dpr;
  cvs.height = px * dpr;
  cvs.style.width = px + "px";
  cvs.style.height = px + "px";
  const ctx = cvs.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cell = px / n;
  for (let i = 0; i < n; i++) {
    const row = thumb[i];
    for (let j = 0; j < row.length; j++) {
      ctx.fillStyle = ramp(Math.pow(row[j] / 255, 0.45));
      ctx.fillRect(j * cell, i * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
}

function mkNode(kind, t1, t2) {
  const n = document.createElement("div");
  n.className = "node " + kind;
  const meta = document.createElement("div");
  meta.className = "meta";
  const a = document.createElement("div");
  a.className = "t1";
  a.textContent = t1;
  const b = document.createElement("div");
  b.className = "t2";
  b.textContent = t2;
  meta.append(a, b);
  n.append(meta);
  return n;
}

function buildFlow(r) {
  const el = document.createElement("div");
  el.className = "flow";

  const head = document.createElement("div");
  head.className = "flow-head";
  const nm = document.createElement("span");
  nm.className = "name";
  nm.textContent = r.label;
  const dm = document.createElement("span");
  dm.className = "dim2";
  dm.textContent = `${r.meta.n_layers}L×${r.meta.n_heads}H · d=${r.meta.d_model}`;
  head.append(nm, dm);
  el.append(head);

  el.append(mkNode("io", `Tokens · ${r.trace.tokens.length}`, r.trace.tokens.slice(0, 5).join("") || "—"));
  el.append(mkNode("io", "Embedding", `token + position → d=${r.meta.d_model}`));

  const lens = r.trace.logit_lens || [];
  const norms = r.trace.resid_norm || [];
  const mx = Math.max(...norms, 1);

  r.overview.layers.forEach((L, i) => {
    const n = document.createElement("div");
    n.className = "node block" + (r.model === S.model && i === S.layer ? " sel" : "");

    const cvs = document.createElement("canvas");
    cvs.className = "thumb";
    drawThumb(cvs, L.thumb);

    const meta = document.createElement("div");
    meta.className = "meta";

    const t1 = document.createElement("div");
    t1.className = "t1";
    t1.textContent = `L${i} → ${lens[i] ? lens[i].token : "?"}`;

    const t2 = document.createElement("div");
    t2.className = "t2";
    t2.textContent = `norm ${L.resid_norm.toFixed(1)} · 熵 ${L.entropy.toFixed(2)}`;

    const bar = document.createElement("div");
    bar.className = "bar-mini";
    const fill = document.createElement("i");
    fill.style.width = ((L.resid_norm / mx) * 100).toFixed(0) + "%";
    bar.append(fill);

    meta.append(t1, t2, bar);
    n.append(cvs, meta);
    n.title = "点击看这一层的注意力细节";
    n.onclick = () => drillDown(r.model, i);
    el.append(n);
  });

  el.append(mkNode("io", "LayerNorm → Unembed", `→ ${Number(r.meta.d_vocab).toLocaleString()} 维 logits`));

  const top = r.trace.logits_top;
  el.append(mkNode("term", `"${top.tokens[0]}"`, `p = ${(top.probs[0] * 100).toFixed(1)}%`));

  return el;
}

function renderFlows(d) {
  const wrap = $("flows");
  wrap.className = "flows n" + Math.min(d.results.length, 4);
  wrap.innerHTML = "";
  d.results.forEach((r) => wrap.append(buildFlow(r)));
}

function renderVerdict(d) {
  const el = $("verdict");
  el.innerHTML = "";
  if (!d.results.length) return;

  const tops = d.results.map((r) => r.trace.logits_top.tokens[0]);
  const same = tops.every((t) => t === tops[0]);

  const items = [
    {
      k: "下一 token 预测",
      html: same
        ? `<span class="ok">一致</span> → "${esc(tops[0])}"`
        : tops.map((t, i) => `${esc(d.results[i].label)}: <span class="no">"${esc(t)}"</span>`).join("<br>"),
    },
    {
      k: "何时锁定答案（Logit Lens）",
      html: d.results
        .map((r) => {
          const li = lockIn(r.trace.logit_lens);
          const n = r.trace.logit_lens.length;
          return `${esc(r.label)}: L${li}/${n} <span class="em">${Math.round((li / n) * 100)}% 深度</span>`;
        })
        .join("<br>"),
    },
    {
      k: "架构规模",
      html: d.results
        .map((r) => `${esc(r.label)}: ${r.meta.n_layers}L × ${r.meta.n_heads}H · d=${r.meta.d_model}`)
        .join("<br>"),
    },
    {
      k: "同一输入的分词数",
      html: d.results.map((r) => `${esc(r.label)}: ${r.trace.tokens.length} token`).join("<br>"),
    },
  ];

  items.forEach((o) => {
    const c = document.createElement("div");
    const k = document.createElement("div");
    k.className = "k";
    k.textContent = o.k;
    const v = document.createElement("div");
    v.className = "v";
    v.innerHTML = o.html;
    c.append(k, v);
    el.append(c);
  });
}

async function runCompare() {
  if (S.busy) return;
  // 以输入框当前内容为准：用户可能改了 prompt 但还没按 Trace
  const text = $("prompt").value;
  if (!text.trim()) return;
  setBusy(true);
  $("flows").innerHTML = '<div class="empty">计算中…</div>';
  try {
    const d = await api("/api/compare", { text, models: S.cmpModels });
    S.cmp = d;
    S.text = text; // 保持后续下钻、生成与对比用的是同一段文本
    renderFlows(d);
    renderVerdict(d);
  } catch (e) {
    $("flows").innerHTML = `<div class="empty">失败：${esc(e.message)}</div>`;
    $("verdict").innerHTML = "";
  } finally {
    setBusy(false);
  }
}

function drillDown(model, layer) {
  S.model = model;
  S.layer = layer;
  S.head = 0;
  $("model-select").value = model;
  switchTab("detail");
  runTrace(S.text || $("prompt").value, model);
}

/* ---------------------------------------------------------------- 视图切换 */

function switchTab(name) {
  S.tab = name;
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.tab === name);
  });
  $("view-detail").hidden = name !== "detail";
  $("view-compare").hidden = name !== "compare";
  $("tab-hint").textContent =
    name === "detail"
      ? "流程图里点任意一层，可下钻到该层的注意力细节"
      : "同一输入、多个模型、并排看逐层流程";
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  // 输入变了但对比结果还是旧的，必须重算
  const stale = !S.cmp || S.cmp.text !== ($("prompt").value || S.text);
  if (name === "compare" && stale) runCompare();
}

/* ---------------------------------------------------------------- 事件 */

$("trace").onclick = () => runTrace($("prompt").value, S.model);

$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    if (S.tab === "compare") runCompare();
    else runTrace($("prompt").value, S.model);
  }
});

$("model-select").onchange = (e) => {
  S.model = e.target.value;
  S.layer = 0;
  S.head = 0;
  runTrace($("prompt").value, S.model);
};

$("gen").onclick = () => {
  if (!S.trace) return;
  const dist = adjusted();
  let r = Math.random(), acc = 0, tok = dist[0].token;
  for (const o of dist) {
    acc += o.p;
    if (r <= acc) { tok = o.token; break; }
  }
  const next = S.text + tok;
  $("prompt").value = next;
  runTrace(next, S.model);
};

$("temp").oninput = (e) => {
  S.temp = Number(e.target.value);
  $("t-out").textContent = S.temp.toFixed(2);
  renderBars();
};

$("topk").oninput = (e) => {
  S.topk = Number(e.target.value);
  $("k-out").textContent = S.topk;
  renderBars();
};

$("ablate").onclick = async () => {
  if (!S.trace) return;
  const out = $("ablate-out");
  out.textContent = "消融中…";
  try {
    const d = await api("/api/ablate", {
      text: S.text, model: S.model, layer: S.layer, head: S.head,
    });
    const b = d.before[0], a = d.after[0];
    const judge = d.kl > 0.5 ? "影响大" : d.kl > 0.1 ? "有一定影响" : "几乎无影响";
    out.textContent =
      `L${d.layer}·H${d.head} 输出置零后\n` +
      `KL = ${d.kl.toFixed(4)}（${judge}）\n` +
      `top1 ${JSON.stringify(b.token)} ${(b.prob * 100).toFixed(1)}% → ` +
      `${JSON.stringify(a.token)} ${(a.prob * 100).toFixed(1)}%\n` +
      (d.changed ? "预测发生改变" : "预测未变");
  } catch (e) {
    out.textContent = "失败：" + e.message;
  }
};

$("compare").onclick = runCompare;

document.querySelectorAll(".tab").forEach((t) => {
  t.onclick = () => switchTab(t.dataset.tab);
});

const wrap = $("wrap");
$("heat").addEventListener("mousemove", (e) => {
  const mat = S.pattern;
  if (!mat || !mat.length) return;

  const T = mat.length;
  const rect = e.target.getBoundingClientRect();
  const cell = rect.width / T;
  const col = Math.floor((e.clientX - rect.left) / cell);
  const row = Math.floor((e.clientY - rect.top) / cell);
  if (row < 0 || row >= T || col < 0 || col >= T) return;

  S.hover = { row, col };
  const v = mat[row][col];
  const toks = S.trace.tokens;

  const tip = $("tip");
  tip.textContent =
    `${S.trace.label} · L${S.layer}·H${S.head}\n` +
    `Q[${row}] ${JSON.stringify(toks[row])}\n` +
    `K[${col}] ${JSON.stringify(toks[col])}\n` +
    `w = ${v.toFixed(4)}`;
  tip.classList.add("on");

  const wr = wrap.getBoundingClientRect();
  tip.style.left = Math.min(e.clientX - wr.left + 14, wr.width - 200) + "px";
  tip.style.top = e.clientY - wr.top + 14 + "px";

  highlightTokens(row, col);
  drawHeat();
});

$("heat").addEventListener("mouseleave", () => {
  $("tip").classList.remove("on");
  S.hover = null;
  highlightTokens(-1, -1);
  drawHeat();
});

/* ---------------------------------------------------------------- 启动 */

(async function init() {
  const params = new URLSearchParams(location.search);
  const q = params.get("q");
  if (q) $("prompt").value = q;

  try {
    await loadModels();
    // 允许 ?models=mock-tiny,mock 指定对比对象，方便分享某个对比结论
    const want = (params.get("models") || "").split(",").map((s) => s.trim()).filter(Boolean);
    const valid = want.filter((n) => S.models.some((m) => m.name === n));
    if (valid.length) S.cmpModels = valid.slice(0, 4);
    if (params.get("model") && S.models.some((m) => m.name === params.get("model"))) {
      S.model = params.get("model");
      $("model-select").value = S.model;
    }
    renderPicker();
    setBadge(
      `${S.mode === "mock" ? "MOCK 假数据" : "真模型"} · ${S.models.length} 个模型`,
      S.mode === "mock" ? "mock" : ""
    );
  } catch (e) {
    setBadge("服务未连接，请先启动 server/app.py", "err");
    return;
  }
  await runTrace($("prompt").value, S.model);
  if (location.hash === "#compare") switchTab("compare");
})();
