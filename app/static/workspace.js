"use strict";

const byId = (id) => document.getElementById(id);
const classes = ["N", "S", "V", "F"];
const labels = { N:"Normal / bundle-branch block", S:"Supraventricular ectopic", V:"Ventricular ectopic", F:"Fusion beat" };
const colors = { N:"#516e89", S:"#a65b0a", V:"#b43c50", F:"#7447a8" };
const pageSize = 15;
const state = { result:null, name:"", beat:null, view:"signal", offset:0, page:0, research:null,
  busy:false, reviewed:new Set(), accountMode:"login", account:null, accountEpoch:0, source:"reference",
  resultSource:null, evaluation:false };
const annotations = new Map();

function node(tag, value, className) {
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  if (className) el.className = className;
  return el;
}

function metric(title, value, note) {
  const item = node("div", undefined, "metric");
  item.append(node("span", title), node("strong", value), node("small", note));
  return item;
}

function percent(value, digits = 1) {
  return (100 * value).toFixed(digits) + "%";
}

function seconds(value) {
  return Number(value).toFixed(2) + " s";
}

function pill(label) {
  const el = node("span", label ?? "—", "pill");
  if (label) el.dataset.class = label;
  return el;
}

function status(message, kind = "") {
  const el = byId("status");
  el.textContent = message;
  el.dataset.state = kind;
  el.hidden = !message;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    if (response.status === 401 && state.account && !url.startsWith("/api/account/")) {
      setAccount(null);
      accountMessage("Your session ended. Sign in again.", true);
    }
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed (" + response.status + ").");
  }
  return response.status === 204 ? null : response.json();
}

function accountMessage(message, error = false) {
  const statusElement = byId("account-status");
  statusElement.textContent = message;
  statusElement.hidden = !message;
  statusElement.dataset.state = error ? "error" : "";
}

function configureAccountMode(mode) {
  const register = mode === "register";
  state.accountMode = mode;
  byId("access-title").textContent = register ? "Create your account" : "Sign in to Heartbeat";
  byId("account-submit").textContent = register ? "Create account" : "Sign in";
  byId("account-mode").textContent = register ? "Back to sign in" : "Create an account";
  byId("password").minLength = register ? 12 : 1;
  byId("password").autocomplete = register ? "new-password" : "current-password";
  byId("password-help").hidden = !register;
  accountMessage("");
}

function accountRequest(action, body) {
  return request("/api/account/" + action, {
    method:"POST", headers:{"X-ECG-Request":"1", "Content-Type":"application/json"},
    body:body ? JSON.stringify(body) : undefined,
  });
}

function configureEvaluation(enabled) {
  state.evaluation = Boolean(enabled);
  byId("evaluation-access").hidden = !enabled;
  byId("evaluation-notice").hidden = !enabled;
  byId("account-mode").hidden = enabled;
  for (const button of document.querySelectorAll('#navigation [data-page="cases"], #navigation [data-page="subjects"], #navigation [data-page="settings"]')) {
    button.hidden = enabled;
  }
  byId("save-case").hidden = enabled;
  byId("run-subject").closest("label").hidden = enabled;
}

function setAccount(username) {
  state.account = username;
  state.accountEpoch++;
  byId("access-page").hidden = Boolean(username);
  for (const id of ["navigation","account-bar","workspace"]) byId(id).hidden = !username;
  byId("account-name").textContent = username ?? "";
  if (!username) {
    resetLaboratory();
    state.result = null; state.beat = null; state.research = null; state.reviewed.clear();
    annotations.clear();
    byId("output").hidden = true;
    for (const id of ["metrics","rows","beat-detail","timing-detail","record-details","trace"]) {
      byId(id).replaceChildren();
    }
    const canvas = byId("wave");
    canvas.width = 1;
    byId("recording-title").textContent = "";
    byId("upload-form").reset();
    workflow("Awaiting recording", "intake");
    byId("record").replaceChildren();
    setBusy(false);
    configureAccountMode("login");
    byId("account-form").reset();
    return;
  }
  showSource("reference");
  showPage("analysis");
  loadLibrary();
  loadModels();
  if (!state.evaluation) loadSubjects();
  updateService();
}

async function updateService() {
  const statusElement = byId("service-state");
  try {
    const health = await request("/health");
    statusElement.textContent = health.status === "ok" ? "Engine ready" : "Engine unavailable";
    statusElement.dataset.ready = String(health.status === "ok");
    statusElement.title = health.model + " · " + health.runtime;
  } catch {
    statusElement.textContent = "Engine unavailable";
    statusElement.dataset.ready = "false";
  }
}

function workflow(message, step, kind = "") {
  for (const key of ["intake","review","export"]) {
    const item = byId("workflow-" + key);
    if (key === step) item.setAttribute("aria-current","step");
    else item.removeAttribute("aria-current");
  }
  const label = byId("recording-state");
  label.textContent = message;
  label.dataset.state = kind;
}

function reviewReasons(beat) {
  const reasons = [];
  if (beat.label !== "N") reasons.push("S, V or F prediction");
  if (beat.decision === "withheld") reasons.push("Withheld: " + beat.decision_reason);
  if (beat.reference && beat.reference !== beat.label) reasons.push("Reference disagreement");
  if (beat.neutral_rr && beat.neutral_rr.label !== beat.label) reasons.push("Label changes with neutral RR");
  if (beat.comparison_model && beat.comparison_model.label !== beat.label) reasons.push("Checkpoint disagreement");
  return reasons;
}

function pendingBeats() {
  return state.result.beats.filter((beat) => reviewReasons(beat).length && !state.reviewed.has(beat.sample));
}

function updateReviewState() {
  const pending = pendingBeats();
  const message = pending.length ? pending.length + " flagged for review" : "Ready to export";
  workflow(message, pending.length ? "review" : "export");
  byId("next-flag").disabled = !pending.length;
}

function setBusy(busy) {
  state.busy = busy;
  byId("reference-form").querySelector("button").disabled = busy || byId("record").options.length === 0 || !byId("main-model").value;
  byId("upload-form").querySelector("button").disabled = busy || !byId("main-model").value;
  byId("wfdb-form").querySelector("button").disabled = busy || !byId("main-model").value;
  byId("new-recording").disabled = busy;
  byId("intake").setAttribute("aria-busy", String(busy));
  updateImageControls();
}

async function runRecording(operation, name, source = state.source) {
  if (state.busy) return;
  const epoch = state.accountEpoch;
  setBusy(true);
  workflow("Analyzing recording", "intake");
  status("Processing recording…");
  try {
    const result = await operation();
    if (epoch !== state.accountEpoch) return;
    state.result = result;
    state.name = name;
    state.resultSource = source;
    byId("save-case").disabled = false;
    state.reviewed.clear();
    annotations.clear();
    state.beat = pendingBeats()[0] ?? result.beats[0] ?? null;
    state.offset = 0;
    state.view = "signal";
    state.page = 0;
    byId("filter").value = pendingBeats().length ? "flagged" : "all";
    byId("zoom").value = "10";
    document.querySelectorAll("[data-wave]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.wave === state.view)));
    status("");
    if (state.beat) state.offset = state.beat.time_s - visibleSeconds() / 2;
    byId("timing-test").open = false;
    renderRecording();
    byId("recording-title").focus();
  } catch (error) {
    if (epoch !== state.accountEpoch) return;
    status(error.message, "error");
    workflow("Analysis failed", "intake", "error");
  } finally {
    if (epoch === state.accountEpoch) setBusy(false);
  }
}

function showSource(source) {
  state.source = source;
  document.querySelectorAll("[data-source]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.source === source)));
  byId("reference-form").hidden = source !== "reference";
  byId("upload-form").hidden = source !== "upload";
  byId("wfdb-form").hidden = source !== "wfdb";
  byId("image-form").hidden = source !== "image";
  if (source === "image") drawStrip();
  if (!state.busy) status("");
}

function renderRecording() {
  const data = state.result;
  byId("output").hidden = false;
  byId("recording-title").textContent = state.name;
  byId("source-label").textContent = data.expert ? "ANNOTATED REFERENCE" :
    state.resultSource === "image" ? "DIGITIZED ECG IMAGE" : state.resultSource === "wfdb" ? "WFDB RECORDING" : "UPLOADED ECG SIGNAL";
  const comparison = byId("comparison-result");
  comparison.hidden = !data.model_comparison;
  if (data.model_comparison) {
    const paired = data.model_comparison;
    comparison.replaceChildren(node("h2", "Checkpoint comparison"),
      node("p", paired.label_disagreements + " of " + paired.paired_beats + " detected beats received different labels from " +
        data.model.name + " and " + paired.name + ". Select a beat to see both outputs."));
  }
  const s = data.summary;
  const match = data.comparison;
  byId("metrics").replaceChildren(
    metric("Recording length", s.duration_s + " s", data.trace.samples.toLocaleString() + " samples"),
    metric("Classified beats", s.beats, s.detected_peaks + " detected peaks"),
    metric("Estimated beat rate", s.heart_rate_bpm === null ? "—" : s.heart_rate_bpm + " bpm", "From median detected RR"),
    metric("Review queue", pendingBeats().length, match
      ? match.agree + " of " + match.matched + " matched agree" : "Flagged model outputs"),
  );
  const quality = byId("quality");
  const flaggedIntervals = data.quality_intervals?.length ?? 0;
  quality.hidden = s.beats >= 3 && !flaggedIntervals;
  quality.textContent = flaggedIntervals
    ? flaggedIntervals + " signal-quality interval(s) flagged. Overlapping beat windows were withheld."
    : "Few or no eligible beats were found. Check the sample rate, signal quality, and recording duration.";
  byId("reference-column").hidden = !data.expert;
  byId("filter").querySelector('[value="mismatch"]').hidden = !data.expert;
  byId("filter").querySelector('[value="model-mismatch"]').hidden = !data.model_comparison;
  renderTrace();
  renderTable();
  renderBeat();
  updateReviewState();
  drawWave();
}

function renderTrace() {
  const { summary, trace, comparison, sampling_hz, start_s, model } = state.result;
  byId("record-details").replaceChildren(...[
    ["Sampling rate", sampling_hz + " Hz"],
    ["Input sampling rate", state.result.input_hz + " Hz"],
    ["Lead", state.result.lead ?? "Single lead supplied"],
    ["Withheld candidates", summary.withheld],
    ["Window start", seconds(start_s)],
    ["Samples", trace.samples.toLocaleString()],
    ["Amplitude range", trace.signal_min + " to " + trace.signal_max],
    ["Unchanged adjacent samples", percent(trace.unchanged_samples_fraction)],
    ["Model run", model.name],
    ["Runtime", model.runtime],
    ["Processing time", trace.processing_ms + " ms"],
    ...(state.result.digitization ? [
      ["Digitization coverage", percent(state.result.digitization.quality.coverage)],
      ["Amplitude scale", state.result.digitization.amplitude_units],
    ] : []),
  ].flatMap(([key,value]) => [node("dt",key), node("dd",value)]));
  const steps = [
    ["Input verified", trace.samples.toLocaleString() + " samples at 360 Hz"],
    ["Baseline removed", "Two median filters · " + trace.baseline_rms.toFixed(4) + " RMS removed"],
    ["R peaks detected", summary.detected_peaks + " peaks; threshold factor " + trace.peak_threshold_factor +
      " over " + trace.peak_threshold_window_s + " s; median RR " + (trace.median_rr_ms === null ? "unavailable" : trace.median_rr_ms + " ms")],
    ["Beat windows scored", trace.before_samples + " samples before, " + trace.after_samples +
      " after; " + summary.unclassified_peaks + " peaks lacked full context"],
  ];
  if (comparison) steps.push(["Reference matched", comparison.matched + " matches within ±" + comparison.tolerance_ms + " ms · " + comparison.reference_without_match + " unmatched reference beats"]);
  byId("trace").replaceChildren(...steps.map(([title, description]) => {
    const li = node("li");
    li.append(node("strong", title), node("span", description));
    return li;
  }));
}

function renderBeat() {
  const beat = state.beat;
  const detail = byId("beat-detail");
  detail.replaceChildren();
  byId("inspector-actions").hidden = !beat;
  byId("timing-test").hidden = !beat?.neutral_rr;
  byId("attention-detail").hidden = !beat;
  byId("annotation-detail").hidden = !beat;
  byId("beat-position").textContent = beat ? "Recording time " + seconds(state.result.start_s + beat.time_s) : "Select a classified beat to view its evidence.";
  if (!beat) return;
  updateInspector(beat);
  byId("mark-reviewed").textContent = state.reviewed.has(beat.sample) ? "Reopen beat" : "Mark reviewed";
  const top = node("div", undefined, "beat-head");
  top.append(pill(beat.label), node("strong", beat.decision === "withheld" ? "Withheld · candidate " + labels[beat.label] : labels[beat.label]));
  detail.append(top);
  const reasons = reviewReasons(beat);
  if (reasons.length) detail.append(node("p", reasons.join(" · "), "review-reasons"));
  for (const label of classes) {
    const row = node("div", undefined, "score-row");
    row.dataset.class = label;
    const bar = node("progress");
    bar.max = 1;
    bar.value = (beat.calibrated_probabilities ?? beat.probabilities)[label];
    bar.setAttribute("aria-label", label + " model score");
    row.append(node("strong", label), bar, node("span", percent(bar.value)));
    detail.append(row);
  }
  if (state.result.expert) {
    const match = beat.reference ? beat.reference + " (" + beat.offset_ms + " ms offset)" : "No reference peak within ±100 ms";
    detail.append(node("p", "Reference · " + match, "reference-note"));
  }
  if (beat.comparison_model) {
    detail.append(node("p", state.result.model_comparison.name + " predicted " + beat.comparison_model.label, "reference-note"));
    const comparison = node("table"), header = node("tr"), values = node("tr");
    header.append(...classes.map((key) => node("th", key)));
    values.append(...classes.map((key) => node("td", percent(beat.comparison_model.probabilities[key]))));
    comparison.append(header, values);
    detail.append(comparison);
  }
  const rr = node("ul", undefined, "rr-values");
  ["Previous / recording mean", "Next / recording mean", "Previous / recent mean"].forEach((label, i) =>
    rr.append(node("li", label + " · " + beat.rr[i].toFixed(3))));
  detail.append(node("p", beat.calibrated_probabilities ? "Scores use validation-fitted temperature scaling." : "Raw model scores.", "reference-note"));
  detail.append(node("p", "RR interval ratios", "rr-label"), rr);
  if (beat.neutral_rr) renderTimingComparison(beat);
}

function renderTimingComparison(beat) {
  const alternate = beat.neutral_rr;
  const container = byId("timing-detail");
  const table = node("table"), head = node("thead"), header = node("tr"), body = node("tbody");
  header.append(...["Beat class","Observed RR","RR set to 1"].map((value) => node("th", value)));
  head.append(header);
  for (const label of classes) {
    const row = node("tr");
    row.append(...[label,percent(beat.probabilities[label]),percent(alternate.probabilities[label])].map((value) => node("td",value)));
    body.append(row);
  }
  table.append(head,body);
  container.replaceChildren(node("p","Same beat shape. Predicted class: " + beat.label + " with observed timing, " + alternate.label + " with neutral timing."),table);
}

function renderTable() {
  const filter = byId("filter").value;
  const beats = state.result.beats.filter((beat) => filter === "all" ||
    (filter === "flagged" && reviewReasons(beat).length && !state.reviewed.has(beat.sample)) ||
    (filter === "reviewed" && state.reviewed.has(beat.sample)) ||
    (filter === "model-mismatch" && beat.comparison_model && beat.label !== beat.comparison_model.label) ||
    (filter === "ectopic" && beat.label !== "N") ||
    (filter === "mismatch" && beat.reference && beat.reference !== beat.label) || filter === beat.label);
  const totalPages = Math.max(1, Math.ceil(beats.length / pageSize));
  state.page = Math.max(0, Math.min(totalPages - 1, state.page));
  const first = state.page * pageSize;
  const visible = beats.slice(first, first + pageSize);
  byId("table-count").textContent = visible.length ? (first + 1) + "–" + (first + visible.length) + " of " + beats.length + " beats" : "No beats match this filter.";
  byId("page-count").textContent = (state.page + 1) + " / " + totalPages;
  byId("page-prev").disabled = state.page === 0;
  byId("page-next").disabled = state.page + 1 === totalPages;
  byId("rows").replaceChildren(...visible.map((beat) => {
    const tr = node("tr");
    tr.dataset.selected = String(state.beat === beat);
    const link = node("button", seconds(state.result.start_s + beat.time_s));
    link.type = "button";
    link.addEventListener("click", () => selectBeat(beat, true, true));
    const time = node("td");
    const prediction = node("td");
    time.append(link);
    prediction.append(pill(beat.label));
    if (beat.decision === "withheld") prediction.append(node("span", " · Withheld", "review-pending"));
    tr.append(time, prediction, node("td", percent((beat.calibrated_probabilities ?? beat.probabilities)[beat.label])));
    if (state.result.expert) {
      const reference = node("td");
      reference.append(pill(beat.reference));
      tr.append(reference);
    }
    const reviewed = state.reviewed.has(beat.sample);
    const flagged = reviewReasons(beat).length;
    tr.append(node("td", reviewed ? "Reviewed" : flagged ? "Review" : "—",
      reviewed ? "review-complete" : flagged ? "review-pending" : undefined));
    return tr;
  }));
}

function selectBeat(beat, center, refocus = false) {
  state.beat = beat;
  if (center) state.offset = beat.time_s - visibleSeconds() / 2;
  renderBeat();
  renderTable();
  if (refocus) byId("rows").querySelector('[data-selected="true"] button')?.focus({preventScroll:true});
  drawWave();
}

function visibleSeconds() {
  const full = state.result.trace.samples / state.result.sampling_hz;
  return Math.min(full, Number(byId("zoom").value) || full);
}

function board(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = Math.max(1, Math.round(w * ratio));
  canvas.height = Math.max(1, Math.round(h * ratio));
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px system-ui";
  return {ctx, w, h};
}

function drawWave() {
  const data = state.result;
  const canvas = byId("wave");
  if (!data || !canvas.clientWidth) return;
  const fs = data.sampling_hz;
  const full = data.trace.samples / fs;
  const duration = visibleSeconds();
  const maxOffset = Math.max(0, full - duration);
  state.offset = Math.max(0, Math.min(maxOffset, state.offset));
  byId("viewport-start").max = maxOffset;
  byId("viewport-start").value = state.offset;
  byId("prev").disabled = state.offset <= 0;
  byId("next").disabled = state.offset >= maxOffset;
  const start = Math.round(state.offset * fs);
  const stop = Math.min(data.trace.samples, Math.round((state.offset + duration) * fs));
  byId("wave-range").textContent = seconds(data.start_s + start / fs) + " – " + seconds(data.start_s + stop / fs);
  const {ctx,w,h} = board(canvas);
  const left = 43, right = w - 12, top = 27, bottom = h - 24;
  const signal = data[state.view];
  let low = Infinity, high = -Infinity;
  for (let i = start; i < stop; i++) {
    low = Math.min(low, signal[i]); high = Math.max(high, signal[i]);
  }
  const span = Math.max(0.1, high - low);
  const x = (sample) => left + (sample - start) * (right - left) / (stop - start);
  const y = (value) => bottom - (value - low + span * .08) * (bottom - top) / (span * 1.16);
  ctx.fillStyle = "#f7fafb";
  ctx.fillRect(left, top, right - left, bottom - top);
  for (const interval of data.quality_intervals ?? []) {
    const begins = Math.max(start, interval.start_sample);
    const ends = Math.min(stop, interval.stop_sample);
    if (ends > begins) {
      ctx.fillStyle = "#fff0cd";
      ctx.fillRect(x(begins), top, x(ends) - x(begins), bottom - top);
    }
  }
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gridY = top + i * (bottom - top) / 4;
    const gridX = left + i * (right - left) / 4;
    ctx.strokeStyle = "#e2ebed";
    ctx.beginPath(); ctx.moveTo(left, gridY); ctx.lineTo(right, gridY);
    ctx.moveTo(gridX, top); ctx.lineTo(gridX, bottom); ctx.stroke();
    ctx.fillStyle = "#516872";
    ctx.fillText((low + span * (1.08 - i * .29)).toFixed(2), 1, gridY + 4);
    ctx.fillText((data.start_s + (start + (stop - start) * i / 4) / fs).toFixed(1), Math.min(gridX - 9, w - 29), h - 6);
  }
  ctx.fillText("Amplitude", 1, 13);
  ctx.fillText("s", w - 7, h - 6);
  ctx.strokeStyle = "#153e4e"; ctx.beginPath();
  const stride = Math.max(1, Math.floor((stop - start) / (right - left)));
  if (stride === 1) {
    for (let i = start; i < stop; i++) ctx.lineTo(x(i), y(signal[i]));
  } else {
    let previous = null;
    for (let i = start; i < stop; i += stride) {
      let min = signal[i], max = signal[i];
      for (let j = i + 1; j < Math.min(stop, i + stride); j++) {
        min = Math.min(min, signal[j]); max = Math.max(max, signal[j]);
      }
      const px = x(i);
      const middle = y((min + max) / 2);
      ctx.moveTo(px, y(min)); ctx.lineTo(px, y(max));
      if (previous) { ctx.moveTo(previous.x, previous.y); ctx.lineTo(px, middle); }
      previous = {x:px, y:middle};
    }
  }
  ctx.stroke();
  for (const peak of data.trace.peak_samples) {
    if (peak < start || peak >= stop) continue;
    ctx.fillStyle = "#a3b5bd"; ctx.fillRect(x(peak) - 1, top + 2, 2, 4);
  }
  for (const beat of data.beats) {
    if (beat.sample < start || beat.sample >= stop) continue;
    const px = x(beat.sample);
    if (beat === state.beat) {
      ctx.strokeStyle = colors[beat.label]; ctx.setLineDash([3,3]);
      ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, bottom); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.fillStyle = colors[beat.label];
    ctx.beginPath(); ctx.arc(px, top - 6, beat === state.beat ? 5 : 3.2, 0, Math.PI * 2); ctx.fill();
  }
  for (const point of data.expert ?? []) {
    if (point.sample < start || point.sample >= stop) continue;
    ctx.fillStyle = colors[point.label]; ctx.fillRect(x(point.sample) - 1, bottom - 6, 2, 6);
  }
  canvas.onclick = (event) => {
    const click = event.clientX - canvas.getBoundingClientRect().left;
    let best = null, distance = 12;
    for (const beat of data.beats) {
      if (beat.sample < start || beat.sample >= stop) continue;
      const delta = Math.abs(x(beat.sample) - click);
      if (delta < distance) { best = beat; distance = delta; }
    }
    if (best) selectBeat(best, false);
  };
}

function exportRecording(type) {
  const data = state.result;
  let payload, format;
  if (type === "csv") {
    const rows = data.beats.map((beat) => [
      (data.start_s + beat.time_s).toFixed(3), beat.sample, beat.label, beat.confidence,
      ...classes.map((label) => beat.probabilities[label]), ...beat.rr, beat.reference ?? "", beat.offset_ms ?? "",
      beat.neutral_rr?.label ?? "", beat.comparison_model?.label ?? "", state.reviewed.has(beat.sample),
      beat.decision, annotations.get(beat.sample)?.label ?? "",
    ].join(","));
    payload = ["time_s,sample_in_window,prediction,model_score,N,S,V,F,rr_previous,rr_next,rr_recent,reference,reference_offset_ms,neutral_rr_prediction,comparison_prediction,reviewed,decision,reviewer_label", ...rows].join("\n");
    format = "text/csv";
  } else {
    payload = JSON.stringify({recording:state.name, ...data, beats:data.beats.map((beat) =>
      ({...beat, review_reasons:reviewReasons(beat), reviewed:state.reviewed.has(beat.sample),
        annotation:annotations.get(beat.sample) ?? null}))});
    format = "application/json";
  }
  const file = URL.createObjectURL(new Blob([payload], {type:format}));
  const link = node("a");
  link.href = file;
  link.download = (data.record ? "mit-bih-" + data.record : "ecg-analysis") + "." + type;
  link.click();
  workflow("Results downloaded", "export");
  setTimeout(() => URL.revokeObjectURL(file), 1000);
}

function renderExperiments() {
  const random = byId("experiment-split").value === "intra";
  const rows = state.research.runs.filter((row) => (row.group === "leakage demo") === random);
  rows.sort((a,b) => Number(b.test_macro_f1) - Number(a.test_macro_f1));
  byId("experiments").replaceChildren(...rows.map((row) => {
    const tr = node("tr");
    if (row.run === state.research.model.name) tr.dataset.selected = "true";
    const group = random ? "Random beat split" : row.group;
    tr.append(...[row.run, group, Number(row.test_macro_f1).toFixed(4), percent(row.test_accuracy), row.epochs].map((value) => node("td", value)));
    return tr;
  }));
}

function drawTraining() {
  const canvas = byId("training-chart");
  if (!state.research || !canvas.clientWidth) return;
  const scores = state.research.history.val_macro_f1;
  const best = Math.max(...scores);
  const peak = scores.indexOf(best);
  byId("best-epoch").textContent = "Selected checkpoint · Epoch " + (peak + 1) + " · Validation macro-F1 " + best.toFixed(4);
  const {ctx,w,h} = board(canvas);
  const left = 34, top = 12, bottom = h - 23, right = w - 12;
  const x = (i) => left + i * (right - left) / Math.max(1, scores.length - 1);
  const y = (v) => bottom - v * (bottom - top);
  for (const tick of [0, .25, .5, .75, 1]) {
    ctx.strokeStyle = "#dce6e8"; ctx.beginPath(); ctx.moveTo(left, y(tick)); ctx.lineTo(right, y(tick)); ctx.stroke();
    ctx.fillStyle = "#516872"; ctx.fillText(tick.toFixed(2), 0, y(tick) + 4);
  }
  ctx.strokeStyle = "#006658"; ctx.lineWidth = 2; ctx.beginPath();
  scores.forEach((value, i) => ctx.lineTo(x(i), y(value))); ctx.stroke();
  scores.forEach((value, i) => {
    ctx.fillStyle = i === peak ? "#a65b0a" : "#006658";
    ctx.beginPath(); ctx.arc(x(i), y(value), i === peak ? 5 : 3, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#516872"; ctx.fillText(i + 1, x(i) - 4, h - 6);
  });
}

function renderResearch() {
  const model = state.research.model;
  const test = model.test_metrics;
  renderContinuous(state.research.continuous);
  const checks = state.research.quality_checks;
  byId("quality-benchmark").textContent = checks ? checks.flatline_flagged + "/" + checks.records +
    " injected flatlines and " + checks.synthetic_noise_flagged + "/" + checks.records +
    " injected noise windows were flagged. " + checks.original_windows_flagged + "/" + checks.records +
    " corresponding original windows were flagged. These checks use controlled faults." : "";
  byId("research-content").hidden = false;
  byId("research-metrics").replaceChildren(
    metric("Test macro-F1", test.macro_f1.toFixed(4), "Four equally weighted beat classes"),
    metric("Test accuracy", percent(test.accuracy), "Annotated beat windows"),
    metric("Held-out subjects", test.test_records.length, "No overlap with train or validation"),
    metric("Evaluated beats", classes.reduce((n,k) => n + test.per_class[k].support, 0).toLocaleString(), model.name + " · " + model.runtime),
  );
  byId("class-results").replaceChildren(...classes.map((label) => {
    const row = test.per_class[label];
    const tr = node("tr");
    const cell = node("td"); cell.append(pill(label)); tr.append(cell);
    tr.append(...[percent(row.precision), percent(row.recall), row.f1.toFixed(3), row.support.toLocaleString()].map((value) => node("td", value)));
    return tr;
  }));
  byId("model-limit").textContent = "Recall for S is " + percent(test.per_class.S.recall) + " and recall for F is " + percent(test.per_class.F.recall) + ". Agreement varies across classes. Results are for research and education.";
  const evidence = state.research.rr_ablation;
  const digitized = state.research.digitization;
  byId("image-evidence").hidden = !digitized;
  if (digitized) {
    byId("image-evidence-results").textContent = digitized.completed + " of " + digitized.images +
      " images digitized · median waveform correlation " + digitized.median_correlation.toFixed(4) +
      " · " + digitized.label_agreements + " of " + digitized.paired_predictions + " paired predictions agreed.";
  }
  byId("ablation-section").hidden = !evidence;
  if (evidence) {
    byId("ablation-description").textContent =
      evidence.label_switches.toLocaleString() + " of " + evidence.test_beats.toLocaleString() +
      " predictions changed when all three RR ratios were set to 1. The beat windows and model weights stayed fixed.";
    byId("ablation-results").replaceChildren(...[
      ["Observed RR", evidence.observed_rr], ["RR set to 1", evidence.neutral_rr],
    ].map(([label, metrics]) => {
      const row = node("tr");
      row.append(...[label,metrics.macro_f1.toFixed(4),percent(metrics.accuracy), ...["S","V","F"].map((k) =>
        percent(metrics.per_class[k].recall))].map((value) => node("td", value)));
      return row;
    }));
  }
  const head = node("thead"), header = node("tr"), body = node("tbody");
  header.append(...["True / predicted", ...classes].map((label) => node("th", label)));
  head.append(header);
  test.confusion.forEach((row, i) => {
    const tr = node("tr");
    tr.append(node("th", classes[i]));
    const max = Math.max(...row, 1);
    row.forEach((value) => {
      const cell = node("td", value.toLocaleString());
      cell.style.backgroundColor = "rgba(0,102,88," + (value / max * .18) + ")";
      tr.append(cell);
    });
    body.append(tr);
  });
  byId("confusion").replaceChildren(head, body);
  renderExperiments();
  drawTraining();
}

async function showPage(page) {
  document.querySelectorAll("#navigation [data-page]").forEach((button) => {
    if (button.dataset.page === page) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  for (const key of ["analysis","models","cases","research","subjects","reports","settings"]) byId("page-" + key).hidden = page !== key;
  if (page === "analysis") { drawWave(); return; }
  if (page === "cases") { await loadCases(); return; }
  if (page === "models") { renderModelLab(); return; }
  if (page === "subjects") { await loadSubjects(); return; }
  if (page === "reports") { renderReport(); return; }
  if (page === "settings") return;
  const message = byId("research-status");
  if (!state.research) {
    message.hidden = false;
    message.textContent = "Loading research results…";
    const epoch = state.accountEpoch;
    try {
      const research = await request("/api/research");
      if (epoch !== state.accountEpoch) return;
      state.research = research;
    }
    catch (error) { message.textContent = error.message; return; }
  }
  message.hidden = true;
  renderResearch();
}

document.querySelectorAll("[data-page]").forEach((button) => button.addEventListener("click", () => showPage(button.dataset.page)));
document.querySelectorAll("[data-source]").forEach((button) => button.addEventListener("click", () => showSource(button.dataset.source)));
document.querySelectorAll("[data-wave]").forEach((button) => button.addEventListener("click", () => {
  state.view = button.dataset.wave;
  document.querySelectorAll("[data-wave]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
  drawWave();
}));

byId("reference-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const record = byId("record").value;
  const start = Number(byId("start").value);
  const duration = Number(byId("duration").value);
  if (start + duration > 120) {
    status("Choose a window ending by 120 seconds.", "error");
    return;
  }
  runRecording(() => request("/api/reference/" + record + "?" + modelQuery({start_s:start, seconds:duration})), "MIT-BIH " + record);
});
byId("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = byId("file").files[0];
  if (!file) return;
  if (file.size > 2 * 1024 * 1024) {
    status("Choose a file of 2 MiB or less.", "error");
    return;
  }
  const form = new FormData();
  form.append("file", file);
  runRecording(() => request("/api/predict/record?" + modelQuery({fs:byId("input-hz").value}), {method:"POST", body:form}), file.name);
});
byId("new-recording").addEventListener("click", () => {
  state.result = null; state.beat = null;
  state.reviewed.clear();
  annotations.clear();
  resetImage();
  byId("output").hidden = true;
  byId("upload-form").reset();
  showSource("reference");
  workflow("Awaiting recording", "intake");
  byId("record").focus();
});
byId("filter").addEventListener("change", () => { state.page = 0; renderTable(); });
byId("page-prev").addEventListener("click", () => { state.page--; renderTable(); });
byId("page-next").addEventListener("click", () => { state.page++; renderTable(); });
byId("prev").addEventListener("click", () => { state.offset -= visibleSeconds(); drawWave(); });
byId("next").addEventListener("click", () => { state.offset += visibleSeconds(); drawWave(); });
byId("viewport-start").addEventListener("input", (event) => { state.offset = Number(event.target.value); drawWave(); });
byId("zoom").addEventListener("change", drawWave);
byId("experiment-split").addEventListener("change", renderExperiments);
byId("export-csv").addEventListener("click", () => exportRecording("csv"));
byId("export-json").addEventListener("click", () => exportRecording("json"));
byId("mark-reviewed").addEventListener("click", () => {
  const beat = state.beat;
  if (!beat) return;
  if (state.reviewed.has(beat.sample)) state.reviewed.delete(beat.sample);
  else state.reviewed.add(beat.sample);
  renderRecording();
});
byId("next-flag").addEventListener("click", () => {
  const pending = pendingBeats();
  const next = pending.find((item) => item.sample > (state.beat?.sample ?? -1)) ?? pending[0];
  if (next) selectBeat(next, true);
});
byId("account-mode").addEventListener("click", () => {
  configureAccountMode(state.accountMode === "login" ? "register" : "login");
  byId("username").focus();
});
byId("account-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = byId("account-submit");
  const toggle = byId("account-mode");
  submit.disabled = true;
  toggle.disabled = true;
  accountMessage(state.accountMode === "register" ? "Creating account…" : "Signing in…");
  try {
    const result = await accountRequest(state.accountMode, {
      username:byId("username").value.trim(), password:byId("password").value,
    });
    configureEvaluation(result.evaluation);
    byId("account-form").reset();
    setAccount(result.username);
  } catch (error) {
    accountMessage(error.message, true);
  } finally {
    submit.disabled = false;
    toggle.disabled = false;
  }
});
byId("sign-out").addEventListener("click", async () => {
  byId("sign-out").disabled = true;
  try {
    await accountRequest("logout");
    setAccount(null);
    byId("username").focus();
  } catch (error) {
    byId("service-state").textContent = error.message;
  } finally {
    byId("sign-out").disabled = false;
  }
});
new ResizeObserver(drawWave).observe(byId("wave"));
window.addEventListener("resize", drawTraining);

byId("legend").replaceChildren(...classes.map((label) => {
  const item = node("span");
  item.dataset.class = label;
  item.append(node("i", undefined, "dot"), document.createTextNode(label + " " + labels[label]));
  return item;
}), node("span", "Upper markers: model · Lower markers: reference"));

async function loadLibrary() {
  const epoch = state.accountEpoch;
  try {
    const library = await request("/api/reference");
    if (epoch !== state.accountEpoch) return;
    byId("record").replaceChildren(...library.records.map((record) => {
      const option = node("option", String(record));
      option.value = record;
      return option;
    }));
    byId("record").value = "233";
    setBusy(false);
  } catch (error) {
    if (epoch === state.accountEpoch) status(error.message, "error");
  }
}

request("/api/account/session").then((session) => {
  configureEvaluation(session.evaluation);
  if (session.username) setAccount(session.username);
}).catch((error) => accountMessage(error.message, true));
