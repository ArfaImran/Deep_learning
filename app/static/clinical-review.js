"use strict";

let inspectorSerial = 0;
let evidenceResult = null;

function updateInspector(beat) {
  inspectorSerial++;
  byId("attention-wave").hidden = true;
  byId("attention-status").textContent = "";
  byId("run-attention").disabled = false;
  const saved = annotations.get(beat.sample);
  byId("manual-label").value = saved?.label ?? "";
  byId("manual-note").value = saved?.note ?? "";
}

byId("save-annotation").addEventListener("click", () => {
  if (!state.beat) return;
  const label = byId("manual-label").value;
  const note = byId("manual-note").value.trim();
  if (label || note) {
    annotations.set(state.beat.sample, {label,note});
    state.reviewed.add(state.beat.sample);
  } else annotations.delete(state.beat.sample);
  renderRecording();
});

byId("run-attention").addEventListener("click", async () => {
  const beat = state.beat;
  if (!beat) return;
  const serial = ++inspectorSerial;
  const output = byId("attention-status");
  byId("run-attention").disabled = true;
  output.textContent = "Comparing waveform regions…";
  const trace = state.result.trace;
  const signal = state.result.signal.slice(beat.sample - trace.before_samples, beat.sample + trace.after_samples);
  try {
    const evidence = await request("/api/explain/beat?model=" + encodeURIComponent(state.result.model.name),{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({signal,rr:beat.rr}),
    });
    if (serial !== inspectorSerial || !state.account) return;
    output.textContent = "Each region was masked in turn. Darker shading shows a larger decrease in the model’s score for " +
      evidence.label + ". This is a model sensitivity check.";
    const canvas = byId("attention-wave");
    canvas.hidden = false;
    const {ctx,w,h} = board(canvas);
    const x = (index) => 10 + index / evidence.window.length * (w-20);
    const peak = Math.max(...evidence.regions.map(r => r.logit_drop), .0001);
    for (const zone of evidence.regions) {
      const gain = Math.max(0,zone.logit_drop)/peak;
      ctx.fillStyle = "rgba(16,91,110," + (gain * .55) + ")";
      ctx.fillRect(x(zone.start),0,x(zone.end)-x(zone.start),h);
    }
    const max = Math.max(1,...evidence.window.map(Math.abs));
    ctx.strokeStyle = "#173747";
    ctx.beginPath();
    evidence.window.forEach((value,index) => ctx.lineTo(x(index),h/2-value/max*(h/2-6)));
    ctx.stroke();
  } catch (error) {
    if (serial === inspectorSerial && state.account) output.textContent = error.message;
  } finally {
    if (serial === inspectorSerial) byId("run-attention").disabled = false;
  }
});

byId("wfdb-form").addEventListener("submit", event => {
  event.preventDefault();
  const header = byId("wfdb-header").files[0], data = byId("wfdb-data").files[0];
  if (!header || !data) return;
  const body = new FormData();
  body.append("header",header);
  body.append("data",data);
  body.append("lead",byId("wfdb-lead").value);
  runRecording(() => request("/api/predict/wfdb?" + modelQuery(),{method:"POST",body}), header.name,"wfdb");
});

function subjectMessage(message,error=false) {
  const target = byId("subject-status");
  target.textContent = message;
  target.hidden = !message;
  target.dataset.state = error ? "error" : "";
}

async function loadSubjects() {
  const epoch = state.accountEpoch;
  const selector = byId("run-subject");
  const previous = selector.value;
  try {
    const result = await request("/api/cases/subjects");
    if (epoch !== state.accountEpoch) return;
    byId("subject-list").replaceChildren(...result.map(subject => node("li",subject.code)));
    const blank = node("option","Unassigned"); blank.value = "";
    selector.replaceChildren(blank,...result.map(subject => {
      const option = node("option",subject.code); option.value=subject.id; return option;
    }));
    if (result.some(subject => subject.id === previous)) selector.value = previous;
  } catch (error) { if (epoch === state.accountEpoch) subjectMessage(error.message,true); }
}

byId("subject-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const epoch = state.accountEpoch;
  try {
    await caseRequest("/api/cases/subjects","POST",{code:byId("subject-code").value.trim()});
    if (epoch !== state.accountEpoch) return;
    byId("subject-form").reset();
    await loadSubjects();
    subjectMessage("Study subject created.");
  } catch (error) { if (epoch === state.accountEpoch) subjectMessage(error.message,true); }
});

byId("delete-case").addEventListener("click",async () => {
  const id = lab.activeCase;
  if (!id || !window.confirm("Delete this review and its activity history?")) return;
  const epoch = state.accountEpoch;
  try {
    await request("/api/cases/" + id,{method:"DELETE",headers:{"X-ECG-Request":"1"}});
    if (epoch !== state.accountEpoch) return;
    lab.activeCase = null;
    byId("case-detail").hidden = true;
    await loadCases();
    caseStatus("Review deleted.");
  } catch (error) { if (epoch === state.accountEpoch) caseStatus(error.message,true); }
});

function renderReport() {
  const destination = byId("report-content");
  const run = state.result;
  byId("print-report").disabled = !run;
  destination.replaceChildren();
  if (!run) {
    destination.append(node("p","Analyze a recording to prepare a review report."));
    return;
  }
  const s = run.summary, subject = byId("run-subject");
  const subjectCode = subject.value ? subject.selectedOptions[0].textContent : "Unassigned";
  destination.append(node("h2", "Heartbeat ECG review"), node("p",
    "Research report · " + state.name + " · Study subject " + subjectCode +
    " · Prepared " + new Date().toLocaleString()));
  destination.append(node("p","Checkpoint " + run.model.name + " · " + run.model.runtime +
    " · Input " + run.input_hz + " Hz · Analysis 360 Hz · " + s.duration_s + " seconds · Lead " + (run.lead ?? "single lead")));
  destination.append(node("h3","Recording findings"),node("p",
    s.detected_peaks + " detected peaks · " + s.beats + " model candidates · " +
    s.withheld + " withheld · " + state.reviewed.size + " reviewed."));
  destination.append(node("p",classes.map(label => label + ": " + s.counts[label]).join(" · ") +
    " retained automatic beat categories."));
  if (run.quality_intervals.length) {
    const intervals = node("ul");
    run.quality_intervals.forEach(item => intervals.append(node("li",
      seconds(run.start_s + item.start_sample/360) + " to " + seconds(run.start_s + item.stop_sample/360) + " · " + item.reason)));
    destination.append(node("h3","Signal-quality intervals"),intervals);
  }
  const rows = run.beats.filter(beat => beat.decision === "withheld" || state.reviewed.has(beat.sample));
  destination.append(node("h3","Withheld and reviewed beats"));
  if (!rows.length) destination.append(node("p","There are no withheld or reviewed beats in this window."));
  else {
    const table = node("table",undefined,"report-table"), head=node("thead"), header=node("tr"), body=node("tbody");
    header.append(...["Time","Model candidate","State","Reviewer category","Observation"].map(value => node("th",value)));
    head.append(header);
    rows.forEach(beat => {
      const markup = annotations.get(beat.sample);
      const stateLabel = state.reviewed.has(beat.sample) ? "Reviewed" : "Withheld, pending review";
      const row = node("tr");
      row.append(...[seconds(run.start_s + beat.time_s),beat.label,stateLabel,markup?.label ?? "—",markup?.note || beat.decision_reason || "—"]
        .map(value => node("td",value)));
      body.append(row);
    });
    table.append(head,body); destination.append(table);
  }
  destination.append(node("h3","Scope"),node("p","The model classifies individual beats in supported single-lead signals. Interpret reviewer observations separately from automated outputs."));
}
byId("print-report").addEventListener("click", () => window.print());

function renderContinuous(evidence) {
  evidenceResult = evidence;
  byId("continuous-results").hidden = !evidence;
  if (!evidence) return;
  const key = byId("continuous-model").value || "batch_512";
  byId("continuous-model").replaceChildren(...Object.keys(evidence.models).map(name => {
    const o = node("option",name);o.value = name;return o;
  }));
  byId("continuous-model").value = key;
  const score = evidence.models[key];
  byId("continuous-meta").textContent = evidence.test_records.length + " held-out recordings · " +
    evidence.reference_beats.toLocaleString() + " annotated beats · " + evidence.matching_tolerance_ms + " ms matching tolerance";
  byId("continuous-summary").textContent = "End-to-end macro-F1 " + score.end_to_end_macro_f1.toFixed(4) +
    " · " + score.withheld.toLocaleString() + " withheld · coverage " + percent(score.coverage) +
    " · median processing " + Math.round(score.median_processing_ms_per_record).toLocaleString() + " ms per full recording";
  byId("continuous-rows").replaceChildren(...classes.map(name => {
    const row = node("tr"), value=score.per_class[name];
    row.append(...[name,value.support.toLocaleString(),percent(value.e2e_recall) + " (" + value.e2e_recall_ci95.map(x => percent(x)).join("–") + ")",
      percent(value.e2e_precision),percent(value.selective_e2e_recall),percent(value.matched_specificity),value.matched_average_precision.toFixed(3)]
      .map(value => node("td",value)));
    return row;
  }));
  const limits = classes.map(name => name + " " + (score.policy.thresholds[name] === null ? "withhold" : score.policy.thresholds[name].toFixed(2)));
  byId("continuous-calibration").textContent = "Validation-only thresholds · " + limits.join(" · ") +
    ". Matched-beat calibration error " + score.raw_calibration.ece.toFixed(3) + " raw, " +
    score.scaled_calibration.ece.toFixed(3) + " scaled. Classes without a qualifying threshold are withheld.";
}
byId("continuous-model").addEventListener("change",() => renderContinuous(evidenceResult));

byId("password-change").addEventListener("submit",async event => {
  event.preventDefault();
  const epoch = state.accountEpoch;
  const display = byId("password-state");
  const submit = event.currentTarget.querySelector("button");
  display.hidden = true;
  submit.disabled = true;
  try {
    await accountRequest("password",{password:byId("old-password").value,new_password:byId("new-password").value});
    if (epoch !== state.accountEpoch) return;
    byId("password-change").reset();
    display.textContent = "Password updated. Other sessions have been signed out.";
    display.dataset.state = "";
    display.hidden = false;
  } catch (error) {
    if (epoch !== state.accountEpoch) return;
    display.textContent = error.message;
    display.dataset.state = "error";
    display.hidden = false;
  } finally { submit.disabled = false; }
});
