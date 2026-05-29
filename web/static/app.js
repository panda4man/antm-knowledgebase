const form = document.getElementById("search-form");
const input = document.getElementById("search-input");
const button = document.getElementById("search-button");
const loader = document.getElementById("loader");
const result = document.getElementById("result");
const answerEl = document.getElementById("answer");
const sourcesEl = document.getElementById("sources");
const errorEl = document.getElementById("error");

function setBusy(busy) {
  button.disabled = busy;
  loader.hidden = !busy;
}

function escapeHtml(s) {
  const div = document.createElement("div");
  div.textContent = s;
  return div.innerHTML;
}

function renderSources(sources) {
  if (!sources || sources.length === 0) {
    sourcesEl.innerHTML = "";
    return;
  }
  const items = sources
    .map(
      (s) => `
      <div class="source">
        <div class="source-title">
          <span class="source-num">[${s.n}]</span>
          <a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.title)}</a>
        </div>
        <a class="source-url" href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.url)}</a>
        <p class="source-snippet">“${escapeHtml(s.snippet)}”
          <span class="source-score">· score ${s.score.toFixed(3)}</span>
        </p>
      </div>`
    )
    .join("");
  sourcesEl.innerHTML = `<h2>Sources</h2>${items}`;
}

async function ask(question) {
  errorEl.hidden = true;
  result.hidden = true;
  setBusy(true);
  try {
    const resp = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!resp.ok) throw new Error(`Server returned ${resp.status}`);
    const data = await resp.json();
    answerEl.textContent = data.answer;
    renderSources(data.sources);
    result.hidden = false;
  } catch (err) {
    errorEl.textContent = `Something went wrong: ${err.message}`;
    errorEl.hidden = false;
  } finally {
    setBusy(false);
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) {
    input.focus();
    return;
  }
  ask(q);
});
