// Split compound sentences in the hand-labeled examples for one claim per sentence.
const examples = [
  ["Dizziness & temperature", "The patient reports dizziness. Temperature is 37°C.", [
    ["Supported", "The patient reports dizziness.", "The source confirms dizziness."],
    ["Unsupported", "The patient reports fatigue.", "The source does not mention fatigue."],
    ["Contradicted", "Temperature is 39°C.", "The source records a temperature of 37°C."]
  ]],
  ["Headache", "The patient reports a headache. No nausea.", [
    ["Supported", "The patient has a headache.", "The source confirms a headache."],
    ["Supported", "The patient denies nausea.", "The source states there is no nausea."]
  ]],
  ["Sore throat", "The patient reports a sore throat.", [
    ["Supported", "The patient reports a sore throat.", "The source confirms a sore throat."],
    ["Unsupported", "The patient reports a cough.", "The source does not mention a cough."]
  ]],
  ["Medication dose", "The prescribed dose of amlodipine is 5 mg.", [
    ["Contradicted", "The prescribed dose of amlodipine is 10 mg.", "The source specifies 5 mg."]
  ]],
  ["Pneumonia", "Pneumonia was ruled out.", [
    ["Contradicted", "Pneumonia was confirmed.", "The source rules out pneumonia."]
  ]]
];

const paths = {
  temperature:"M9 14V5a3 3 0 0 1 6 0v9a5 5 0 1 1-6 0 M12 9v9 M18 6h2 M18 10h2",
  pulse:"M2 12h5l3-8 4 16 3-8h5",
  throat:"M2 10v4 M6 7v10 M10 3v18 M14 9v6 M18 6v12 M22 10v4",
  dose:"M4 13l9-9a5 5 0 0 1 7 7l-9 9a5 5 0 0 1-7-7Z M8.5 8.5l7 7",
  lungs:"M12 3v8l-4 3 M12 11l4 3 M9 8Q5 6 2 17q-1 5 5 3l2-1Z M15 8q4-2 7 9 1 5-5 3l-2-1Z",
  file:"M14 3H5v18h14V8z M14 3v5h5 M9 12h6 M9 16h5",
  spark:"M10 5Q10 14 2 14Q10 14 10 22Q10 14 18 14Q10 14 10 5Z M18 2v7 M14.5 5.5h7",
  copy:"M9 9h11v12H9z M15 6V3H4v12h2",
  book:"M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14",
  down:"M6 9l6 6 6-6",
  lock:"M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 15v2",
  moon:"M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z",
  sun:"M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0 M12 2v2 M12 20v2 M2 12h2 M20 12h2 M5 5l1 1 M18 18l1 1 M5 19l1-1 M18 6l1-1",
  scan:"M8 3H4v5 M16 3h4v5 M4 16v5h4 M20 16v5h-4 M8 12l3 3 6-6",
  info:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v5 M12 7.5v.3",
  Supported:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M7 12l3 3 7-7",
  Unsupported:"M12 2 1 21h22Z M12 9v5 M12 17v.3",
  Contradicted:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M8.5 8.5l7 7 M8.5 15.5l7-7"
};
const $ = id => document.getElementById(id);
const icon = name => `<svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach(el => el.innerHTML = icon(el.dataset.icon));

function theme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  $("theme").innerHTML = icon(dark ? "sun" : "moon");
  $("theme").title = dark ? "Use light mode" : "Use dark mode";
  $("theme").setAttribute("aria-label", $("theme").title);
}
theme(matchMedia("(prefers-color-scheme: dark)").matches);
$("theme").onclick = () => theme(!document.documentElement.classList.contains("dark"));
$("about").onclick = () => document.querySelector("dialog").showModal();

let messageTimer;
function notify(message) {
  $("status").textContent = message;
  clearTimeout(messageTimer);
  messageTimer = setTimeout(() => $("status").textContent = "", 2300);
}

const fields = [$("source"), $("note")];
const noteText = claims => claims.map(item => item[1]).join(live ? " " : "\n");
const hosted = document.body.dataset.mode === "hosted";
const live = hosted || document.body.dataset.mode === "local" &&
  ["127.0.0.1", "localhost"].includes(location.hostname);
let current;
let busy = false;
let automatic = live;
let manualDraft = "";
let manualEdited = false;
let generated = "";
let selected = null;
const noReason = "The model gives no explanation.";
function showClaims(flagged) {
  $("all").setAttribute("aria-pressed", !flagged);
  $("flags").setAttribute("aria-pressed", flagged);
  $("claims").replaceChildren();
  for (const [type, text, evidence] of current[2]) {
    if (flagged && type === "Supported") continue;
    const row = document.createElement("div");
    row.className = "claim " + type.toLowerCase();
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.innerHTML = icon(type);
    tag.append(type);
    const claim = document.createElement("strong");
    claim.textContent = text;
    const detail = document.createElement("p");
    detail.textContent = evidence;
    if (evidence === noReason) detail.className = "quiet";
    const copy = document.createElement("div");
    copy.append(claim, detail);
    row.append(tag, copy);
    $("claims").append(row);
  }
}

function drawBreakdown(claims) {
  const total = claims.length;
  $("total").textContent = total;
  $("unit").textContent = total === 1 ? "claim" : "claims";
  $("ring").replaceChildren();
  $("legend").replaceChildren();
  let offset = 0;
  for (const type of ["Supported", "Unsupported", "Contradicted"]) {
    const count = claims.filter(item => item[0] === type).length;
    const label = document.createElement("div");
    label.className = type.toLowerCase();
    label.innerHTML = `<i></i>${type}<b>${count}</b>`;
    $("legend").append(label);
    if (!count) continue;
    const share = 100 * count / total;
    const gap = count === total ? 0 : 1.4;
    const arc = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    arc.setAttribute("class", label.className);
    arc.setAttribute("cx", 60);
    arc.setAttribute("cy", 60);
    arc.setAttribute("r", 51);
    arc.setAttribute("pathLength", 100);
    arc.setAttribute("stroke-dasharray", `${share - gap} ${100 - share + gap}`);
    arc.setAttribute("stroke-dashoffset", -offset - gap / 2);
    $("ring").append(arc);
    offset += share;
  }
}

function updateControls() {
  const source = $("source").value.trim();
  const missingNote = !automatic && !$("note").value.trim();
  const tooLong = automatic && [...source].length > 1200;
  $("check").disabled = busy || !source || missingNote || tooLong;
  $("clear").disabled = busy || fields.every(field => !field.value);
  if (!busy) $("check").querySelector("span").textContent = automatic ? "Generate & verify" : "Check note";
  return !source ? "Paste a synthetic source or import a file." :
    tooLong ? "Select a shorter excerpt. Generation accepts up to 1,200 characters." :
    missingNote ? "Add the note to verify in the second box." :
    automatic ? "Gemma 4 drafts the note, then Qwen3 checks it." : "Qwen3 checks the note against the source.";
}

function updateCounts() {
  for (const field of fields) {
    const count = field.value.trim().match(/\S+/g)?.length || 0;
    $(field.id + "Count").textContent = count + (count === 1 ? " word" : " words");
    document.querySelector(`[data-copy="${field.id}"]`).disabled = !count || busy;
  }
}

function update() {
  updateCounts();
  const hint = updateControls();
  if (live) {
    $("guidance").textContent = hint;
    current = null;
  } else {
    current = examples.find(([, source, claims]) =>
      source === $("source").value && noteText(claims) === $("note").value);
  }
  $("review").hidden = live;
  $("results").hidden = !current;
  [...$("cases").children].forEach((button, i) => {
    button.setAttribute("aria-pressed", examples[i] === (live ? selected : current));
  });
  $("empty").hidden = !!current;
  $("example").value = String(examples.indexOf(live ? selected : current));
  if (live) {
    $("caseTitle").textContent = selected ? selected[0] + " · Synthetic example" : (hosted ? "Cloud demo" : "Local mode") + " · Synthetic text only";
  } else {
    $("caseTitle").textContent = current ? current[0] + " · Hand-labeled example" : "Custom text · Preview only";
  }
  $("summary").hidden = $("jump").hidden = !current;
  if (!current) {
    $("claims").replaceChildren();
    $("empty").textContent = live ? (automatic ? "Start with a source document. Your draft and claim breakdown will appear here after both models run." : "Supply both documents. Use short sentences ending in periods.") : "Live checking is unavailable in this preview. Load an example to see its hand-labeled claims.";
    $("review").querySelector("span").textContent = "Load example";
    return;
  }
  renderClaims();
}

function renderClaims() {
  $("results").hidden = $("summary").hidden = $("jump").hidden = false;
  $("empty").hidden = true;
  const claims = current[2];
  const count = claims.filter(item => item[0] !== "Supported").length;
  $("flags").disabled = !count;
  $("review").querySelector("span").textContent = count ? "Review flags" : "Review claims";
  $("summaryText").textContent = count ? `${count} ${count === 1 ? "claim needs" : "claims need"} review` : "All claims supported";
  drawBreakdown(claims);
  showClaims(false);
}
function load(index) {
  const [, source, claims] = examples[index];
  $("source").value = source;
  selected = examples[index];
  generated = "";
  manualEdited = false;
  manualDraft = noteText(claims);
  $("note").value = automatic ? "" : manualDraft;
  update();
}
$("example").add(new Option("Load example", ""));
$("example").options[0].disabled = true;
const symbols = ["temperature", "pulse", "throat", "dose", "lungs"];
if (live) {
  examples.unshift(["Cough & nausea", "The 62-year-old reports cough for 10 days. They also report headache. They deny nausea.", [
    ["Contradicted", "The patient reports nausea.", "The source says the patient denies nausea."],
    ["Supported", "The patient reports cough for 10 days.", "The source confirms the cough and duration."],
    ["Unsupported", "The patient reports sore throat.", "The source does not mention sore throat."]
  ]]);
  symbols.unshift("lungs");
}
examples.forEach(([name, , claims], i) => {
  $("example").add(new Option(name, i));
  const button = document.createElement("button");
  const flags = claims.filter(item => item[0] !== "Supported").length;
  button.innerHTML = `<i>${icon(symbols[i])}</i><span>${name}
    <small>${claims.length} ${claims.length === 1 ? "claim" : "claims"} · ${flags ? flags + " flagged" : "All supported"}</small></span>`;
  button.title = name;
  button.onclick = () => load(i);
  $("cases").append(button);
});
$("example").onchange = event => load(event.target.value);
fields.forEach(field => field.oninput = () => {
  selected = null;
  if (field === $("source")) {
    generated = "";
    if (automatic) {
      // Never pair a new source with a draft from the previous one.
      $("note").value = manualDraft = "";
      manualEdited = false;
    }
  } else {
    manualDraft = field.value;
    manualEdited = !!manualDraft.trim();
  }
  update();
});
$("clear").onclick = () => {
  manualEdited = false;
  generated = manualDraft = "";
  selected = null;
  fields.forEach(field => field.value = "");
  update();
  $("source").focus();
};
$("all").onclick = () => showClaims(false);
$("flags").onclick = () => showClaims(true);
$("jump").onclick = $("review").onclick = () => {
  if (!current) {
    if ($("cases").offsetWidth) {
      $("cases").firstElementChild.focus();
      notify("Select a sample case to replace the text.");
      return;
    }
    $("example").focus();
    if ($("example").showPicker) $("example").showPicker();
    else notify("Choose a case from the example menu.");
    return;
  }
  showClaims(!$("flags").disabled);
  $("heading").focus({preventScroll:true});
  $("results").scrollIntoView({block:"nearest", behavior:matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
};
document.querySelectorAll("[data-copy]").forEach(button => {
  button.onclick = async () => {
    const field = $(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(field.value);
      notify("Copied to clipboard");
    } catch {
      field.select();
      notify("Text selected. Use your device’s Copy command.");
    }
  };
});
load(0);

function modelClaims(output) {
  const items = [
    ...output.supported_claims.map(text => ["Supported", text, "The model marked this claim as supported."]),
    ...output.unsupported_claims.map(item => ["Unsupported", item.claim, item.reason]),
    ...output.contradicted_claims.map(item => ["Contradicted", item.claim, "According to the model, the source says “" + item.source_says + "”"])
  ];
  return items.sort((a, b) => $("note").value.indexOf(a[1]) - $("note").value.indexOf(b[1]));
}

// ids-v2 returns one label per numbered sentence. The text comes from the server's split.
const labelNames = {supported:"Supported", unsupported:"Unsupported", contradicted:"Contradicted"};
function idClaims(output) {
  const valid = Array.isArray(output.claims) && output.claims.every(item => item && typeof item === "object");
  const claims = valid ? [...output.claims].sort((a, b) => a.id - b.id) : [];
  const rows = claims.map((item, i) => {
    if (item.id !== i + 1 || typeof item.text !== "string" || !Object.hasOwn(labelNames, item.label)) return null;
    return [labelNames[item.label], item.text, noReason];
  });
  const flagged = rows.some(row => row && row[0] !== "Supported");
  if (!rows.length || rows.includes(null) || output.status !== (flagged ? "requires_review" : "ok")) {
    throw new Error("The server returned an unreadable verdict. No verdict is available.");
  }
  return rows;
}

function setMode(auto) {
  if (auto === automatic && $("note").readOnly === auto) return;
  automatic = auto;
  $("auto").setAttribute("aria-pressed", auto);
  $("manual").setAttribute("aria-pressed", !auto);
  $("note").readOnly = auto;
  $("note").value = auto ? generated : manualDraft;
  $("note").placeholder = auto ? "Gemma’s draft will appear here." : "Enter the note you want to check…";
  const label = document.querySelector("label[for=note]");
  label.lastChild.textContent = auto ? "Generated note" : "Existing note";
  [...$("cases").children].forEach(button => {
    button.querySelector("small").textContent = auto ? "Synthetic source" : "Synthetic note pair";
  });
  update();
}

function lockControls(locked) {
  busy = locked;
  for (const control of document.querySelectorAll("#cases button, #example, #clear, #auto, #manual, #upload, #check, textarea")) {
    control.disabled = locked;
  }
  updateCounts();
  updateControls();
}

function stage(title, message) {
  current = null;
  $("results").hidden = $("summary").hidden = $("jump").hidden = true;
  $("empty").hidden = false;
  $("claims").replaceChildren();
  $("empty").textContent = message;
  $("guidance").textContent = message;
  $("caseTitle").textContent = title;
  $("check").querySelector("span").textContent = title;
}

async function post(path, payload) {
  const file = payload instanceof File;
  // Modal may redirect long requests to a result on the same origin.
  const response = await fetch("./api/" + path, {
    method:"POST", mode:"same-origin", redirect:hosted ? "follow" : "error",
    headers:{"Content-Type":file ? "application/octet-stream" : "application/json"},
    body:file ? payload : JSON.stringify(payload)
  });
  const result = await response.json().catch(() => { throw new Error("The server returned an unreadable response. Try again."); });
  if (!response.ok) throw new Error(result.error || "The request failed.");
  return result;
}

async function runCheck() {
  if (!live || busy || $("check").disabled) return;
  lockControls(true);
  const source = $("source").value;
  let timing = "";
  const started = Date.now();
  let timer;
  try {
    if (automatic) {
      $("note").value = generated = "";
      updateCounts();
      stage("Generating…", hosted ? "Step 1 of 2 · Gemma 4 is drafting. First use can take a few minutes while the GPU starts." : "Step 1 of 2 · Gemma 4 is writing a draft on your Mac.");
      if (hosted) timer = setInterval(() => {
        const elapsed = Math.floor((Date.now() - started) / 1000);
        $("guidance").textContent = "Waiting for Gemma 4 · " + elapsed + " s · First use can take a few minutes.";
      }, 5000);
      const draft = await post("generate", {source});
      clearInterval(timer);
      $("note").value = generated = draft.generated_note;
      timing = "Gemma 4 · " + draft.seconds.toFixed(2) + " s  /  ";
      if (!manualEdited) manualDraft = generated;
      updateCounts();
    }
    stage("Verifying…", (automatic ? "Step 2 of 2 · " : "") + "Qwen3 is comparing each claim with the source.");
    const result = await post("check", {source, generated_note:$("note").value});
    const claims = result.output.contract === "ids-v2" ? idClaims(result.output) : modelClaims(result.output);
    current = [hosted ? "Cloud prediction" : "Local prediction", source, claims];
    $("caseTitle").textContent = timing + "Qwen3 prediction · " + result.seconds.toFixed(2) + " s";
    $("guidance").textContent = "Check complete. Review the draft and source for omissions and errors.";
    renderClaims();
  } catch (error) {
    const message = error instanceof TypeError ? (hosted ? "Connection interrupted. Please retry." : "Check that the local server is running.") : error.message;
    const recovery = manualEdited ? " Copy this draft before switching modes. Your edited note is preserved." :
      " Switch to Verify existing note to edit the unverified draft.";
    stage("Check incomplete", message + (automatic && generated ? recovery : ""));
  } finally {
    clearInterval(timer);
    lockControls(false);
  }
}

async function importSource(file) {
  if (!live || busy || !file) return;
  lockControls(true);
  stage("Reading…", hosted ? "Extracting document text on Modal." : "Extracting document text locally.");
  try {
    const kind = file.name.split(".").pop().toLowerCase();
    if (!["pdf","docx","txt"].includes(kind)) throw new Error("Select a PDF, DOCX or TXT document.");
    if (file.size > 5 * 1024 * 1024) throw new Error("Select a document up to 5 MB.");
    const result = await post("import/" + kind, file);
    $("source").value = result.source;
    $("source").oninput();
    $("caseTitle").textContent = "Document imported · Review the extracted text before continuing";
  } catch (error) {
    const reason = error instanceof TypeError ? (hosted ? "Connection interrupted. Please retry." : "Check that the local server is running.") : error.message;
    stage("Import failed", reason + " Previous text was kept.");
  } finally {
    $("file").value = "";
    lockControls(false);
  }
}

if (live) {
  $("pipeline").hidden = $("runBar").hidden = $("importBar").hidden = false;
  $("auto").onclick = () => setMode(true);
  $("manual").onclick = () => {
    setMode(false);
  };
  $("upload").onclick = () => $("file").click();
  $("file").onchange = () => importSource($("file").files[0]);
  $("check").onclick = runCheck;
  const modeName = hosted ? "Cloud demo" : "Local mode";
  $("about").querySelector("span").textContent = modeName;
  $("about").title = $("dialogTitle").textContent = modeName;
  $("about").setAttribute("aria-label", "About " + modeName.toLowerCase());
  $("instructions").textContent = "Gemma 4 drafts a note from your synthetic source. Qwen3 checks the draft or a note you supply. Read the extracted text first. Both models can miss errors and omit details.";
  if (hosted) $("instructions").textContent += " Text and uploads are sent to Modal. Use synthetic examples only. The GPU sleeps between visits.";
  setMode(true);
}
