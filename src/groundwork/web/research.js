"use strict";
const names = {sft:"Supervised", sft4:"Supervised 4-bit", dpo:"DPO", dpo4:"DPO 4-bit", base:"Untuned"};
const percent = x => x == null ? "N/A" : Number((100*x).toFixed(2)) + "%";
const definitions = {
  accuracy:"All 400 notes count. A correct note preserves every claim exactly once and gets every category and the overall status right.",
  schema:"Share of replies with valid JSON, all required fields and a consistent status.",
  coverage:"Share passing the schema and copying every original claim exactly once.",
  precision:"Of the claims flagged, how many were actual errors?",
  recall:"Of all actual errors, how many were flagged?",
  f1:"Harmonic mean of precision and recall for detecting either type of error."
};
let data;
let split = "standard";
let model = "sft";

function comparison() {
  const key = $("metric").value;
  $("definition").textContent = definitions[key] + (["precision","recall","f1"].includes(key)
    ? " Only scorable replies count. N/A means undefined." : "");
  $("bars").replaceChildren();
  for (const [id, title] of Object.entries(names)) {
    const value = data.models[id][split][key];
    const button = document.createElement("button");
    button.setAttribute("aria-pressed", id === model);
    button.innerHTML = `<span>${title}</span><span class="track"><i class="${id}"></i></span><b>${percent(value)}</b>`;
    button.querySelector("i").style.width = percent(value ?? 0);
    button.onclick = () => {
      model = id;
      details();
      caseView();
    };
    $("bars").append(button);
  }
  details();
}

function details() {
  [...$("bars").children].forEach((button,i) => button.setAttribute("aria-pressed", Object.keys(names)[i] === model));
  const s = data.models[model][split];
  $("selected").textContent = names[model];
  $("score").textContent = percent(s.accuracy);
  $("coverage").textContent = `${s.correct} of 400 fully correct · ${s.scorable} scorable`;
  $("metrics").innerHTML = ["precision","recall","f1"].map(k =>
    `<div><small>${k === "f1" ? "F1" : k}</small><strong>${percent(s[k])}</strong></div>`).join("");
  $("explain").textContent = s.scorable ? "Claim metrics cover only the scorable replies." :
    "No replies met all requirements. Claim metrics are undefined.";
  const c = s.calibration;
  $("confidenceSummary").textContent = s.valid
    ? `The model reported high confidence on ${s.high_confidence} of ${s.valid} schema-valid replies.`
    : "No replies passed the schema check, so confidence could not be evaluated.";
  $("calibrationModel").textContent = names[model] + " · " + $(split).textContent;
  $("calibration").textContent = c.mapped_notes
    ? `${c.mapped_notes} mapped notes · Brier ${c.brier.toFixed(3)} · Calibration gap ${(c.expected_calibration_error*100).toFixed(2)} points`
    : "No validation-mapped confidence scores available.";
  $("prediction").value = model;
}

function describe(target, answer) {
  // Reply strings are untrusted. Render only text, including malformed model output.
  target.replaceChildren();
  for (const [key, label] of [["supported_claims","Supported"],["unsupported_claims","Unsupported"],["contradicted_claims","Contradicted"]]) {
    for (const item of answer[key]) {
      const row = document.createElement("div");
      const tag = document.createElement("b");
      tag.className = label.toLowerCase();
      tag.textContent = label;
      row.append(tag, typeof item === "string" ? item : item.claim);
      target.append(row);
    }
  }
}

function caseView() {
  const index = Number($("case").value);
  const record = data.cases[split][index];
  const saved = record.predictions[model];
  $("caseSource").textContent = record.input.source;
  $("caseNote").textContent = record.input.generated_note;
  $("outcome").textContent = saved.status;
  $("raw").textContent = saved.text;
  describe($("gold"), record.gold);
  if (saved.status === "Invalid response") {
    $("predictionText").textContent = "No valid structured output. Expand the response below to inspect it.";
  } else {
    describe($("predictionText"), JSON.parse(saved.text));
  }
  $("prev").disabled = index === 0;
  $("next").disabled = index === data.cases[split].length - 1;
}

function changeSplit(id) {
  split = id;
  for (const key of ["standard","ood"]) $(key).setAttribute("aria-pressed", key === split);
  $("baselines").replaceChildren();
  for (const [key, value] of Object.entries(data.baselines[split])) {
    const title = key.includes("gemma") ? "Gemma 4 12B" : key.includes("Smol") ? "SmolLM2 360M" : "Qwen3 1.7B";
    const row = document.createElement("div");
    row.className = "line";
    row.innerHTML = `<span>${title}</span><strong>${value} / 400</strong>`;
    $("baselines").append(row);
  }
  comparison();
  caseView();
}

function curve() {
  const kind = $("training").value;
  const series = data.training[kind];
  const index = Number($("step").value);
  const max = Math.ceil(Math.max(...series.train,...Object.values(series.validation))*10)/10;
  const x = i => 44 + i*2.1;
  const y = v => 171 - v/max*152;
  const points = series.train.map((v,i) => [10*(i+1),v]);
  const valid = Object.entries(series.validation);
  const line = (list,color) => `<polyline fill="none" stroke="${color}" stroke-width="3"
    points="${list.map(([i,v]) => x(i)+","+y(v)).join(" ")}" />`;
  $("curve").innerHTML = `<svg viewBox="0 0 484 206" role="img" aria-label="Loss against training updates. Use the slider to inspect values.">
    <path d="M44 19H464 M44 95H464 M44 171H464" stroke="var(--rule)"/>
    <text x="0" y="24">${max}</text><text x="0" y="175">0</text>
    <text x="40" y="197">0</text><text x="237" y="197">100</text><text x="439" y="197">200</text>
    ${line(points,"var(--blue)")}${kind==="sft" ? line(valid,"var(--pink)") : ""}
    ${valid.map(([i,v]) => `<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="var(--pink)"/>`).join("")}
    <path d="M${x(index)} 12V177" stroke="var(--sub)" stroke-dasharray="4 4"/>
  </svg>`;
  $("stepValue").textContent = index;
  const format = v => v == null ? "unmeasured" : v.toFixed(4);
  $("loss").textContent = `Training ${format(series.train[index/10-1])} · Validation ${format(series.validation[index])}`;
  $("lossNote").textContent = "Training shows ten-update averages. " + (kind === "sft"
    ? "Supervised loss measures prediction error per response token."
    : "DPO loss measures preference ranking. Validation was measured only before and after training.");
}

function summarizeExperiment() {
  const {sft, sft4, dpo} = data.models;
  const before = sft.standard.accuracy;
  const change = value => Number(((value - before) * 100).toFixed(2));
  const difference = change(dpo.standard.accuracy);
  $("dpoChange").textContent = (difference > 0 ? "+" : "") + difference + " points";
  $("dpoSummary").textContent = `Standard accuracy was ${percent(before)} before DPO and ${percent(dpo.standard.accuracy)} after it. DPO returned invalid JSON for ${dpo.standard.invalid_json} of 400 notes.`;
  $("wordingSummary").textContent = `On 100 matched unfamiliar cases, the supervised model got ${sft.original} notes fully correct with the original wording and ${sft.rephrased} with familiar wording.`;
  $("quantizationSummary").textContent = `The 4-bit supervised model used ${percent(sft4.weights / sft.weights)} of the original parameter memory. Accuracy changed by ${change(sft4.standard.accuracy)} percentage points.`;
}

const phase8Rows = [
  ["Fully correct notes (all attempts)"],
  ["A_WA", "Familiar symptoms and wording (A_WA)"],
  ["A_WB", "Unfamiliar wording (A_WB)"],
  ["B_WA", "Unfamiliar symptoms (B_WA)"],
  ["B_WB", "Both unfamiliar (B_WB)"],
  ["unfamiliar", "Pooled unfamiliar (A_WB, B_WA, B_WB)"],
  ["style", "Unseen source style"],
  ["Other sealed test measures"],
  ["usable", "Usable replies (whole sealed test)"],
  ["mixed_flagged", "Mixed sentences not called supported"],
  ["recall_familiar", "Contradictions caught, familiar (A_WA)"],
  ["recall_unfamiliar", "Contradictions caught, pooled unfamiliar"],
  ["false_alarms_familiar", "False alarms, familiar (A_WA), lower is better"],
  ["false_alarms_unfamiliar", "False alarms, pooled unfamiliar, lower is better"],
  ["Earlier sets, strict common task"],
  ["v1_test", "Fully correct, v1 test"],
  ["v1_ood", "Fully correct, v1 unfamiliar (OOD)"]
];
const fraction = m => m && m.rate != null
  ? `${m.count} / ${m.of} (${Number((100*m.rate).toFixed(1))}%)` : "—";
const spread = r => !r ? "" : (r.seeds.length < 3 ? `Seeds ${r.seeds.join(", ")} only: ` : "Seed range ")
  + (r.min.of === r.max.of ? `${r.min.count}–${r.max.count} / ${r.min.of}`
    : `${r.min.count} / ${r.min.of} to ${r.max.count} / ${r.max.of}`);

function phase8() {
  const p = data.phase8;
  if (!p) return;
  $("phase8Label").textContent = `${p.label} ${p.hardware}.`;
  const columns = [{title:"Release", detail:"copy-v1 · v1 data · 200 updates", values:p.release || {}, range:{}},
    ...p.configs.map(c => ({title:`${c.contract} · ${c.data} data`, values:c.seed_42 || {}, range:c.range,
      detail:`${p.steps} updates · seed 42` + (c.name === p.candidate ? " · candidate" : "")}))];
  const head = $("phase8Head").insertRow();
  head.append(document.createElement("th"));
  for (const column of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    const small = document.createElement("small");
    small.textContent = column.detail;
    th.append(column.title, document.createElement("br"), small);
    head.append(th);
  }
  for (const [key, label] of phase8Rows) {
    const row = $("phase8Rows").insertRow();
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = label ?? key;
    row.append(name);
    if (label === undefined) {
      row.className = "group";
      name.colSpan = columns.length + 1;
      continue;
    }
    for (const column of columns) {
      const cell = row.insertCell();
      cell.textContent = fraction(column.values[key]);
      const range = spread(column.range[key]);
      if (range) {
        const small = document.createElement("small");
        small.textContent = range;
        cell.append(document.createElement("br"), small);
      }
    }
  }
  const c = p.criteria;
  $("phase8Verdict").textContent = c ? `Verdict: ${c.verdict}.`
    : "Not available yet. The verdict appears once every model has been scored on the sealed test.";
  for (const item of c ? c.results : []) {
    const li = document.createElement("li");
    const b = document.createElement("b");
    b.textContent = item.result;
    li.append(item.label + ": ", b);
    $("phase8Criteria").append(li);
  }
  const same = p.release_reproduces_phase6_v1_test;
  $("phase8Note").textContent = "The criteria and thresholds were fixed in results/phase8_preregistration.md before the sealed test was opened."
    + (same ? ` The release's Phase 8 replies on the v1 test were word-for-word identical to its Phase 6 replies on ${same.identical} of ${same.of} notes, so the pipeline reproduces the earlier run.` : "");
  $("phase8").hidden = false;
}

function initialize() {
  summarizeExperiment();
  phase8();
  for (const [id,title] of Object.entries(names)) {
    $("prediction").add(new Option(title,id));
    const m = data.models[id];
    const row = $("resources").insertRow();
    for (const value of [title,m.seconds.toFixed(2),m.gb.toFixed(2)+" GB",m.weights.toFixed(2)+" GB",percent(m.standard.accuracy)]) {
      row.insertCell().textContent = value;
    }
  }
  data.cases.standard.forEach((_,i) => $("case").add(new Option("Case "+(i+1),i)));
  $("prev").onclick = () => { $("case").selectedIndex--; caseView(); };
  $("next").onclick = () => { $("case").selectedIndex++; caseView(); };
  $("case").onchange = caseView;
  $("prediction").onchange = () => { model = $("prediction").value; details(); caseView(); };
  $("metric").onchange = comparison;
  $("standard").onclick = () => changeSplit("standard");
  $("ood").onclick = () => changeSplit("ood");
  $("training").onchange = $("step").oninput = curve;
  curve();
  changeSplit(split);
  $("fetchState").hidden = true;
  $("report").hidden = false;
}

let loading = false;
async function navigate(event) {
  const research = location.hash === "#benchmarks";
  $("checker").hidden = research;
  $("benchmarks").hidden = !research;
  document.title = (research ? "Benchmarks" : "Note checker") + " · Groundwork";
  document.querySelectorAll(".pages a").forEach(link => {
    if (link.hash === (research ? "#benchmarks" : "#checker")) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  });
  if (event) document.querySelector("main:not([hidden]) h1").focus({preventScroll:true});
  window.scrollTo(0,0);
  if (!research || data || loading) return;
  loading = true;
  try {
    const response = await fetch("./research.json?v=3");
    if (!response.ok) throw new Error();
    data = await response.json();
    initialize();
  } catch {
    data = null;
    $("fetchState").textContent = "Could not open the saved report. Open Groundwork through its local server or hosted site and reload.";
  } finally {
    loading = false;
  }
}
window.addEventListener("hashchange",navigate);
navigate();
