// Sixth screen: the lanterns light up one after another when the string comes into view.
const garland = document.getElementById("garland");
const arrive = new IntersectionObserver(([e]) => { if (e.isIntersecting) { arrive.disconnect(); garland.classList.add("lit"); } }, { rootMargin: "0px 0px -30% 0px" });
arrive.observe(garland);
