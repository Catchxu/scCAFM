// One clock for all scenes. A scene draws only while it is on screen, at most about 165 times a second,
// and asks for fewer pixels when the device stays below 25 frames a second.
export function loop(draw, fewerPixels) {
  let id = 0, last = 0, late = 0;
  const tick = (now) => {
    id = requestAnimationFrame(tick);
    const gap = now - last;
    if (gap < 6) return; // a 240 Hz screen gets every second frame
    last = now;
    if (gap < 250) late = gap > 40 ? late + 1 : Math.max(0, late - 2); // a covered window is slowed by the browser, not by us
    if (late > 45) { late = -60; fewerPixels(); }
    draw(Math.min(gap / 1000, 0.05));
  };
  return {
    start() { if (!id) { last = performance.now(); id = requestAnimationFrame(tick); } },
    stop() { cancelAnimationFrame(id); id = 0; },
  };
}
