// Seventh screen: code to copy, and the citation.
const section = document.getElementById("start");
const COLOURS = /(#.*$)|("[^"]*")|\b(import|from|for|in|as)\b|^(git|cd|pip|hf)\b/gm;
function paint(code) { // comments, strings and keywords
  const text = code.textContent, parts = []; let at = 0;
  for (const m of text.matchAll(COLOURS)) {
    const s = document.createElement("span"); s.className = m[1] ? "comment" : m[2] ? "string" : "word"; s.textContent = m[0];
    parts.push(text.slice(at, m.index), s); at = m.index + m[0].length;
  }
  code.replaceChildren(...parts, text.slice(at));
}
section.querySelectorAll("pre:not([hidden]) code").forEach(paint);

for (const b of section.querySelectorAll(".copy")) {
  const name = b.textContent, code = b.closest(".block").querySelector("pre code"); let back;
  b.addEventListener("click", async () => { await navigator.clipboard.writeText(code.textContent); b.textContent = "Copied"; clearTimeout(back); back = setTimeout(() => (b.textContent = name), 1600); });
}

const species = [...section.querySelectorAll(".species button")], code = section.querySelector("#infer pre code"), words = ["human", "mouse"];
species.forEach((b, i) => b.addEventListener("click", () => {
  species.forEach((x, k) => x.setAttribute("aria-pressed", String(k === i)));
  code.textContent = code.textContent.replaceAll(words[1 - i], words[i]); paint(code);
}));
