"use strict";

const lab = {models:[], cases:[], activeCase:null, bitmap:null, imageFile:null,
  crop:{left:0,top:0,right:1,bottom:1}, drag:null, digitized:null, imageVersion:0, extracting:false};
const caseStates = {open:"Open", in_review:"In review", closed:"Closed"};
const sourceNames = {reference:"Reference",signal:"Signal file",image:"ECG image",wfdb:"WFDB"};

function modelQuery(extra = {}) {
  const params = new URLSearchParams(extra);
  params.set("model",byId("main-model").value);
  if (byId("compare-model").value) params.set("compare",byId("compare-model").value);
  return params;
}

function syncComparison() {
  const picked = byId("main-model").value;
  const comparison = byId("compare-model");
  Array.from(comparison.options).forEach((option) => option.disabled = option.value === picked && Boolean(picked));
  if (comparison.value === picked) comparison.value = "";
}

async function loadModels() {
  const epoch = state.accountEpoch;
  try {
    const models = await request("/api/models");
    if (epoch !== state.accountEpoch) return;
    lab.models = models;
    const primary = byId("main-model"), compare = byId("compare-model");
    const option = (entry) => {
      const item = node("option",entry.title);
      item.value = entry.id;
      return item;
    };
    primary.replaceChildren(...models.map(option));
    compare.replaceChildren(node("option","No comparison"),...models.map(option));
    compare.options[0].value = "";
    primary.disabled = compare.disabled = !models.length;
    syncComparison();
    renderModelLab();
    setBusy(state.busy);
  } catch (error) {
    if (epoch === state.accountEpoch) status(error.message,"error");
  }
}

function renderModelLab() {
  const current = byId("main-model").value;
  byId("model-rows").replaceChildren(...lab.models.map((entry) => {
    const row = node("tr");
    row.dataset.selected = String(entry.id === current);
    row.append(...[entry.title, entry.inputs, entry.metrics.parameters?.toLocaleString() ?? "—",
      entry.metrics.macro_f1.toFixed(4), percent(entry.metrics.accuracy)].map((value) => node("td",value)));
    const cell = node("td"), choose = node("button",entry.id === current ? "Selected" : "Use checkpoint");
    choose.type = "button";
    choose.disabled = entry.id === current;
    choose.addEventListener("click",() => {
      byId("main-model").value = entry.id;
      syncComparison();
      renderModelLab();
    });
    cell.append(choose); row.append(cell);
    return row;
  }));
  const model = lab.models.find((entry) => entry.id === current);
  if (!model) return;
  const cfg = model.config;
  byId("architecture-title").textContent = model.title;
  const chain = [["Input","256 samples at 360 Hz"]];
  if (model.architecture === "CNN") {
    cfg.channels.forEach((channels,i) => chain.push(["Conv block " + (i+1), channels + " channels · kernel " + cfg.kernel]));
    chain.push(["Global pooling","Temporal feature summary"]);
  } else chain.push(["Flatten and dense layers","Waveform mapped to a feature vector"]);
  if (cfg.use_rr) chain.push(["RR inputs",cfg.rr_branch ? "Three ratios · separate branch" : "Three ratios · feature concatenation"]);
  chain.push(["Output","Four class scores"]);
  byId("architecture-flow").replaceChildren(...chain.map(([title,value]) => {
    const li = node("li"); li.append(node("strong",title),node("span",value)); return li;
  }));
  byId("model-parameters").replaceChildren(...[
    ["Checkpoint",model.id],["Optimizer",cfg.optimizer],["Learning rate",cfg.lr],["Batch size",cfg.batch_size],
    ["Dropout",cfg.dropout],["Batch normalization",cfg.batchnorm ? "Enabled" : "Disabled"],
    ["Epochs run",model.metrics.epochs_run],["Held-out beats",Object.values(model.metrics.per_class).reduce((n,row) => n+row.support,0).toLocaleString()],
  ].map(([title,value]) => { const box=node("div"); box.append(node("dt",title),node("dd",value)); return box; }));
}

function imageMessage(message,error = false) {
  const target = byId("image-status");
  target.hidden = !message; target.textContent = message; target.dataset.state = error ? "error" : "";
}

function updateImageControls() {
  byId("classify-strip").disabled = !lab.digitized || !byId("main-model").value || state.busy || lab.extracting;
  byId("digitize-form").querySelector("button").disabled = !lab.imageFile || lab.extracting || state.busy;
}

function resetCrop() {
  lab.crop = {left:0,top:0,right:1,bottom:1};
  invalidateTrace();
}

function invalidateTrace() {
  lab.imageVersion++;
  lab.digitized = null;
  if (lab.bitmap) imageMessage("");
  updateImageControls();
  drawStrip();
}

function resetImage() {
  lab.bitmap?.close();
  lab.bitmap = null;
  lab.imageFile = null;
  lab.drag = null;
  byId("image-file").value = "";
  byId("image-workspace").hidden = true;
  resetCrop();
}

function drawStrip() {
  const canvas = byId("strip-canvas"), bitmap = lab.bitmap;
  if (!bitmap || !canvas.clientWidth) return;
  const scale = Math.min(canvas.clientWidth / bitmap.width, 420 / bitmap.height);
  canvas.width = Math.round(scale * bitmap.width);
  canvas.height = Math.round(scale * bitmap.height);
  canvas.style.width = Math.round(scale * bitmap.width) + "px";
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);
  const {left,top,right,bottom} = lab.crop;
  ctx.strokeStyle = "#12617a";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(left*canvas.width,top*canvas.height,(right-left)*canvas.width,(bottom-top)*canvas.height);
  if (lab.digitized) {
    const {crop,trace} = lab.digitized;
    ctx.beginPath(); ctx.strokeStyle = "#007d9a"; ctx.lineWidth = 2;
    trace.forEach((sample,x) => ctx.lineTo((crop.x + x)*scale,sample*scale));
    ctx.stroke();
  }
}

async function setImage(file, duration = "") {
  if (!file || file.size > 2 * 1024 * 1024) {
    status("Use a PNG or JPEG below 2 MiB.","error"); return;
  }
  const epoch = state.accountEpoch;
  const version = ++lab.imageVersion;
  try {
    const bitmap = await createImageBitmap(file);
    if (epoch !== state.accountEpoch || version !== lab.imageVersion) { bitmap.close(); return; }
    lab.bitmap?.close();
    lab.bitmap = bitmap;
    lab.imageFile = file;
    byId("image-workspace").hidden = false;
    byId("strip-canvas").style.width = "100%";
    byId("strip-seconds").value = duration;
    resetCrop();
    status("");
  } catch { if (epoch === state.accountEpoch) status("Choose a readable PNG or JPEG image.","error"); }
}

const stripCanvas = byId("strip-canvas");
function point(event) {
  const box = stripCanvas.getBoundingClientRect();
  const clamp = (value) => Math.max(0,Math.min(1,value));
  return {x:clamp((event.clientX-box.left)/box.width),y:clamp((event.clientY-box.top)/box.height)};
}
stripCanvas.addEventListener("pointerdown",event => {
  if (!lab.bitmap) return;
  lab.drag = point(event);
  stripCanvas.setPointerCapture(event.pointerId);
});
stripCanvas.addEventListener("pointermove",event => {
  if (!lab.drag) return;
  const end = point(event);
  if (Math.abs(end.x-lab.drag.x) < .025 || Math.abs(end.y-lab.drag.y) < .025) return;
  lab.crop = {left:Math.min(lab.drag.x,end.x),right:Math.max(lab.drag.x,end.x),
    top:Math.min(lab.drag.y,end.y),bottom:Math.max(lab.drag.y,end.y)};
  invalidateTrace();
});
["pointerup","pointercancel","lostpointercapture"].forEach(name => stripCanvas.addEventListener(name,() => {lab.drag = null;}));

byId("image-file").addEventListener("change",event => {
  if (event.target.files[0]) setImage(event.target.files[0]);
});
byId("load-strip").addEventListener("click",async () => {
  const epoch = state.accountEpoch;
  try {
    const response = await fetch("/assets/example-strip.png");
    if (!response.ok) throw new Error("The included ECG strip could not be loaded.");
    const file = new File([await response.blob()],"MIT-BIH 233 rendered strip.png",{type:"image/png"});
    if (epoch === state.accountEpoch) await setImage(file,10);
  } catch (error) { if (epoch === state.accountEpoch) status(error.message,"error"); }
});
byId("reset-crop").addEventListener("click",resetCrop);
["strip-seconds","strip-ink"].forEach(id => byId(id).addEventListener("input",invalidateTrace));
byId("digitize-form").addEventListener("submit",async event => {
  event.preventDefault();
  if (!lab.imageFile || lab.extracting) return;
  lab.extracting = true;
  invalidateTrace();
  const epoch = state.accountEpoch, version = lab.imageVersion;
  imageMessage("Extracting the waveform…");
  const form = new FormData();
  form.append("file",lab.imageFile);
  form.append("calibration",JSON.stringify({...lab.crop,seconds:Number(byId("strip-seconds").value),ink_cutoff:Number(byId("strip-ink").value)}));
  try {
    const trace = await request("/api/digitize",{method:"POST",body:form});
    if (epoch !== state.accountEpoch || version !== lab.imageVersion) return;
    lab.digitized = trace;
    const quality = trace.quality;
    imageMessage(percent(quality.coverage) + " trace coverage · " + quality.longest_gap_ms + " ms longest gap · " +
      quality.horizontal_pixels_per_second + " pixels/sec. Verify the overlay before classifying.");
    drawStrip();
  } catch (error) {
    if (epoch === state.accountEpoch && version === lab.imageVersion) imageMessage(error.message,true);
  } finally {
    lab.extracting = false;
    updateImageControls();
  }
});
byId("classify-strip").addEventListener("click",() => {
  if (!lab.digitized) return;
  const trace = lab.digitized;
  const input = lab.imageFile.name;
  runRecording(async () => {
    const result = await request("/api/predict/samples?" + modelQuery(),{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({signal:trace.signal}),
    });
    result.digitization = {crop:trace.crop,quality:trace.quality,amplitude_units:trace.amplitude_units};
    return result;
  },input,"image");
});

function caseStatus(message,error=false) {
  const output = byId("worklist-status");
  output.textContent = message;
  output.hidden = !message;
  output.dataset.state = error ? "error" : "";
}

function caseRequest(url, method, body) {
  return request(url,{method,headers:{"Content-Type":"application/json","X-ECG-Request":"1"},body:JSON.stringify(body)});
}

function renderCases() {
  const filter = byId("case-filter").value;
  const rows = lab.cases.filter(item => !filter || item.state === filter);
  byId("cases-empty").hidden = rows.length > 0;
  byId("cases-rows").replaceChildren(...rows.map(item => {
    const row = node("tr"), cell = node("td"), link = node("button",item.title);
    link.type = "button";
    link.addEventListener("click",() => openCase(item.id));
    cell.append(link);
    row.append(cell,...[sourceNames[item.source],item.model,caseStates[item.state],new Date(item.updated*1000).toLocaleString()]
      .map(value => node("td",value)));
    return row;
  }));
}

async function loadCases() {
  const epoch = state.accountEpoch;
  caseStatus("");
  try {
    const value = await request("/api/cases");
    if (epoch !== state.accountEpoch) return;
    lab.cases = value;
    renderCases();
  } catch(error) { if (epoch === state.accountEpoch) caseStatus(error.message,true); }
}

async function openCase(id) {
  const epoch = state.accountEpoch;
  try {
    const entry = await request("/api/cases/" + id);
    if (epoch !== state.accountEpoch) return;
    lab.activeCase = entry.id;
    byId("case-detail").hidden = false;
    byId("case-title").textContent = entry.title;
    byId("case-summary").textContent = (entry.subject_code ? entry.subject_code + " · " : "") +
      entry.beats + " candidates · " + entry.flagged + " flagged · " + entry.reviewed + " reviewed when saved";
    byId("case-state").value = entry.state;
    byId("case-notes").value = entry.notes;
    byId("case-events").replaceChildren(...entry.events.map(event =>
      node("li",event.event + " · " + caseStates[event.detail.state] + " · " + new Date(event.time*1000).toLocaleString())));
  } catch (error) { if (epoch === state.accountEpoch) caseStatus(error.message,true); }
}

byId("case-filter").addEventListener("change",renderCases);
byId("case-form").addEventListener("submit",async event => {
  event.preventDefault();
  const epoch = state.accountEpoch, id = lab.activeCase;
  const submit = event.currentTarget.querySelector("button");
  submit.disabled = true;
  try {
    await caseRequest("/api/cases/" + id,"PATCH",{state:byId("case-state").value,notes:byId("case-notes").value});
    if (epoch !== state.accountEpoch) return;
    await loadCases();
    await openCase(id);
    caseStatus("Review saved.");
  } catch(error) { if (epoch === state.accountEpoch) caseStatus(error.message,true); }
  finally { submit.disabled = false; }
});
byId("save-case").addEventListener("click",async () => {
  const result = state.result;
  if (!result) return;
  const epoch = state.accountEpoch;
  const source = state.resultSource === "upload" ? "signal" : state.resultSource;
  const reviewed = state.reviewed.size;
  const title = result.record ? "MIT-BIH " + result.record + " · " + result.start_s + " s" :
    source === "image" ? "ECG image review" : "ECG signal review";
  byId("save-case").disabled = true;
  try {
    const saved = await caseRequest("/api/cases","POST",{
      title,source,model:result.model.name,beats:result.beats.length,
      flagged:result.beats.filter(beat => reviewReasons(beat).length).length,reviewed,
      subject_id:byId("run-subject").value || null,
    });
    if (epoch !== state.accountEpoch) return;
    await showPage("cases");
    if (epoch === state.accountEpoch) await openCase(saved.id);
  } catch(error) {
    if (epoch === state.accountEpoch) { status(error.message,"error"); byId("save-case").disabled = false; }
  }
});

function resetLaboratory() {
  lab.models = []; lab.cases = []; lab.activeCase = null;
  byId("cases-rows").replaceChildren();
  byId("case-detail").hidden = true;
  byId("case-form").reset();
  byId("case-events").replaceChildren();
  byId("case-title").textContent = "";
  byId("case-summary").textContent = "";
  byId("run-subject").replaceChildren(new Option("Unassigned", ""));
  byId("subject-list").replaceChildren();
  byId("report-content").replaceChildren();
  byId("password-change").reset();
  byId("password-state").hidden = true;
  caseStatus("");
  resetImage();
}
byId("main-model").addEventListener("change",() => {syncComparison(); renderModelLab();});
window.addEventListener("resize",() => {
  if (lab.bitmap) {stripCanvas.style.width="100%"; drawStrip();}
});
