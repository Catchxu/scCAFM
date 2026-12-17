export const COLORS = {
  Ductal: "#8fe6c4", "Ngn3 low EP": "#ffb79b", "Ngn3 high EP": "#ffd58a", "Pre-endocrine": "#ff9447",
  Beta: "#cdf27e", Alpha: "#62b6ff", Delta: "#a98bff", Epsilon: "#f0a6e4",
};
// The same cell types on a light ground.
export const DAY = {
  Ductal: "#2f9c7c", "Ngn3 low EP": "#e07a5f", "Ngn3 high EP": "#e39a1b", "Pre-endocrine": "#dd5f1a",
  Beta: "#74a31a", Alpha: "#2a78c8", Delta: "#6f4cc0", Epsilon: "#c255a8",
};
export const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const cellName = (type) => `${type} cell`.replace("EP cell", "endocrine progenitor");

// One button per cell type; `pick` receives the type index.
export function legend(list, names, colors, pick) {
  list.append(...names.map((name, t) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.type = "button"; b.style.setProperty("--c", colors[name]);
    b.append(document.createElement("i"), name);
    b.addEventListener("click", () => pick(t));
    li.append(b);
    return li;
  }));
  const buttons = [...list.querySelectorAll("button")];
  return (active) => buttons.forEach((b, t) => b.setAttribute("aria-pressed", String(t === active)));
}
