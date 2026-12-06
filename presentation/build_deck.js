// EECS 442 final presentation deck: Google Sans / JetBrains Mono, LaTeX math, works cited.
//   python presentation/make_grid_assets.py && python presentation/make_math.py
//   FIG_THEME=paper python scripts/make_presentation_figures.py
//   cd presentation && npm install && node build_deck.js && python fix_fonts.py HoopVision_EECS442.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");

const FIG = path.join(__dirname, "figures_paper");
const MATH = path.join(FIG, "math");
const MM = JSON.parse(fs.readFileSync(path.join(MATH, "math.json")));
const OUT = path.join(__dirname, "HoopVision_EECS442.pptx");

const SERIF = "Google Sans", SANS = "Google Sans", MONO = "JetBrains Mono";
const DISPLAY_SCALE = 0.8; // Google Sans is much wider than the old condensed serif
const THEME = {
  name: "HoopVision Grid", headFontFace: SERIF, bodyFontFace: SANS,
  colors: { dk1: "141414", lt1: "F0EBDE", dk2: "4A4740", lt2: "E6E0CE", accent1: "E8590C", accent2: "141414",
    accent3: "8C867A", accent4: "D3CCBA", accent5: "F2A06B", accent6: "4A4740", hlink: "E8590C", folHlink: "4A4740" },
};
const HEX = { paper: "F0EBDE", ink: "141414", soft: "4A4740", muted: "8C867A", faint: "CFC8B5", orange: "E8590C" };
const L = 0.6, R = 12.733, CW = R - L;

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.author = "Dhruv Hegde";
  pres.title = "HoopVision: metric 3-D shot tracking and make/miss prediction from one phone";
  pres.theme = { headFontFace: SERIF, bodyFontFace: SANS };
  const C = pres.SchemeColor;

  // ------------------------------------------------------------ layouts
  const frame = [
    { rect: { x: L, y: 0.3, w: CW, h: 0.02, fill: { color: HEX.ink } } },
    { rect: { x: L, y: 7.18, w: CW, h: 0.02, fill: { color: HEX.ink } } },
    { text: { text: "HOOPVISION  /  EECS 442  /  FALL 2026", options: { x: L, y: 6.86, w: 5, h: 0.22, fontFace: MONO,
      fontSize: 8, color: HEX.muted, margin: 0, charSpacing: 1 } } },
  ];
  const slideNumber = { x: R - 0.8, y: 6.86, w: 0.8, h: 0.22, fontFace: MONO, fontSize: 9, color: C.text1, align: "right", margin: 0 };
  pres.defineSlideMaster({ title: "GRID_COVER", background: { path: path.join(FIG, "grid_bg.png") }, objects: frame, slideNumber });
  pres.defineSlideMaster({
    title: "GRID_CONTENT", background: { path: path.join(FIG, "grid_bg.png") }, margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      ...frame,
      { rect: { x: L, y: 1.52, w: CW, h: 0.02, fill: { color: HEX.ink } } },
      { placeholder: { options: { name: "kicker", type: "body", x: L, y: 0.5, w: 9.0, h: 0.24, fontSize: 9, bold: true,
        color: C.accent1, charSpacing: 2.5, margin: 0, fontFace: SANS }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: L, y: 0.72, w: 8.9, h: 0.74, fontSize: 30, bold: false,
        color: C.text1, margin: 0, valign: "bottom", align: "left", fontFace: SERIF }, text: "" } },
      { placeholder: { options: { name: "tag", type: "body", x: 9.6, y: 1.2, w: R - 9.6, h: 0.22, fontSize: 8.5,
        color: C.text1, align: "right", margin: 0, fontFace: MONO, charSpacing: 1 }, text: "" } },
    ],
    slideNumber,
  });

  // ------------------------------------------------------------ helpers
  const T = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, color: HEX.ink, fontFace: SANS, fontSize: 11.5, valign: "top", ...o });
  const serif = (s, t, o) => T(s, t, { fontFace: SERIF, ...o, fontSize: Math.round(((o && o.fontSize) || 11.5) * DISPLAY_SCALE * 2) / 2 });
  const mono = (s, t, o) => T(s, t, { fontFace: MONO, fontSize: 9, ...o });
  const label = (s, t, o) => T(s, t, { fontSize: 8.5, bold: true, charSpacing: 2, ...o });
  const hrule = (s, x, y, w, strong = false, name = "rule") => s.addShape(pres.shapes.LINE, { x, y, w, h: 0,
    line: { color: strong ? HEX.ink : HEX.faint, width: strong ? 1.5 : 1 }, objectName: name });
  const vrule = (s, x, y, h, name = "vrule") => s.addShape(pres.shapes.LINE, { x, y, w: 0, h, line: { color: HEX.faint, width: 1 }, objectName: name });
  const deco = (s, file, x, y, w, h, name) => s.addImage({ path: path.join(FIG, file), x, y, w, h, objectName: name, altText: "decorative" });
  // LaTeX equation image at its rendered size (shrunk only if wider than maxW); returns {w,h}
  const eq = (s, name, x, y, maxW = 99, alt = "", align = "left") => {
    const m = MM[name]; const k = Math.min(1, maxW / m.w); const w = m.w * k, h = m.h * k;
    const xx = align === "right" ? x + maxW - w : align === "center" ? x + (maxW - w) / 2 : x;
    s.addImage({ path: path.join(MATH, name + ".png"), x: xx, y, w, h, objectName: "eq " + name, altText: alt || name });
    return { w, h };
  };
  async function figure(s, file, bx, by, bw, bh, alt, name, align = "center") {
    const m = await sharp(path.join(FIG, file)).metadata();
    const a = m.width / m.height;
    let w = bw, h = bw / a;
    if (h > bh) { h = bh; w = bh * a; }
    const x = align === "left" ? bx : bx + (bw - w) / 2, y = by + (bh - h) / 2;
    s.addImage({ path: path.join(FIG, file), x, y, w, h, objectName: name, altText: alt });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { type: "none" }, line: { color: HEX.ink, width: 1.25 }, objectName: name + " frame" });
    return { x, y, w, h };
  }
  function stat(s, big, lab, x, y, w, hot, name) {
    serif(s, big, { x, y, w, h: 0.62, fontSize: 40, color: hot ? HEX.orange : HEX.ink, objectName: name + " value" });
    T(s, lab, { x, y: y + 0.66, w, h: 0.5, fontSize: 10.5, color: HEX.soft, objectName: name + " label" });
  }
  // the "in plain words" callout used on every result slide
  function plain(s, txt, x, y, w, h, name = "plain") {
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: HEX.paper }, line: { color: HEX.ink, width: 1 }, objectName: name + " box" });
    label(s, "IN PLAIN WORDS", { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.2, fontSize: 8, color: HEX.orange, objectName: name + " label" });
    serif(s, txt, { x: x + 0.15, y: y + 0.36, w: w - 0.3, h: h - 0.44, fontSize: 16.5, italic: true, objectName: name + " text" });
  }
  const content = (section, kicker, title, tag) => {
    const s = pres.addSlide({ masterName: "GRID_CONTENT", sectionTitle: section });
    s.addText(kicker, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    s.addText(tag, { placeholder: "tag" });
    return s;
  };
  const meta = JSON.parse(fs.readFileSync(path.join(FIG, "hero_meta.json")));

  // ============================================================ 1 cover
  pres.addSection({ title: "Intro" });
  let s = pres.addSlide({ masterName: "GRID_COVER", sectionTitle: "Intro" });
  deco(s, "qr_a.png", L, 0.6, 0.62, 0.62, "qr patch");
  mono(s, "UNIVERSITY OF MICHIGAN\nDECEMBER 2026", { x: L + 0.8, y: 0.7, w: 3, h: 0.45, fontSize: 8, color: HEX.soft, objectName: "cover meta" });
  label(s, "EECS 442 · COMPUTER VISION · FINAL PROJECT", { x: L, y: 1.6, w: 6, h: 0.25, color: HEX.orange, objectName: "cover kicker" });
  serif(s, "HoopVision", { x: L - 0.03, y: 1.85, w: 6.0, h: 1.4, fontSize: 96, objectName: "cover title" });
  serif(s, "Metric 3-D shot tracking and make/miss prediction from a single phone video", { x: L, y: 3.45, w: 5.6, h: 0.95,
    fontSize: 25, italic: true, color: HEX.soft, objectName: "cover subtitle" });
  hrule(s, L, 4.5, 5.6, true, "cover stat rule");
  [["6.6 cm", "rim-entry error, called 0.2 s early"], ["0.81", "make/miss AUC on real phone video"], ["41,455", "NBA shots analysed"]].forEach(([b, l], i) => {
    const x = L + i * 1.9;
    if (i) vrule(s, x - 0.14, 4.68, 1.25, "cover stat divider " + i);
    mono(s, "0" + (i + 1), { x, y: 4.65, w: 0.5, h: 0.2, fontSize: 8, color: HEX.muted, objectName: "cover stat num " + i });
    serif(s, b, { x, y: 4.86, w: 1.75, h: 0.55, fontSize: 34, color: i === 0 ? HEX.orange : HEX.ink, objectName: "cover stat value " + i });
    T(s, l, { x, y: 5.45, w: 1.65, h: 0.5, fontSize: 10, color: HEX.soft, objectName: "cover stat label " + i });
  });
  mono(s, "DHRUV HEGDE  ·  dhegde", { x: L, y: 6.35, w: 5, h: 0.25, fontSize: 10, color: HEX.ink, objectName: "author" });
  const hb = await figure(s, "hero_crop.png", 6.65, 0.6, 4.95, 5.85, "Rendered shot: tracked ball, fitted arc, predicted path to the rim", "hero");
  mono(s, "FIG. 1  tracked ball · fitted 3-D arc · predicted path (dashed) to the rim", { x: hb.x, y: hb.y + hb.h + 0.08, w: 4.9, h: 0.3,
    fontSize: 7.5, color: HEX.soft, objectName: "hero caption" });
  deco(s, "glitch_orange.png", R - 0.95, 0.45, 0.95, 6.2, "cover glitch");
  s.addNotes("SCRIPT (0:00–0:08) Hi, I'm Dhruv. This is HoopVision: from one phone video of a basketball shot, it recovers the ball's real 3-D path in metres and calls make or miss before the ball reaches the rim.");

  // ============================================================ 2 motivation + problem
  pres.addSection({ title: "Motivation" });
  s = content("Motivation", "01 — MOTIVATION + PROBLEM", "Why one phone, and what exactly we solve", "§ PROBLEM FORMULATION");
  label(s, "WHY IT MATTERS", { x: L, y: 1.78, w: 5.6, h: 0.2, objectName: "why label" });
  const why = [
    ["Tracking needs a camera rig", "Arena systems use six or more calibrated cameras [10]. A phone on a tripod is all most players have."],
    ["Coaching needs metric numbers", "Release angle, entry angle, and how far short or long a miss lands are physical quantities, not pixels."],
    ["A call before the rim is useful", "Predicting while the ball is still in the air enables live feedback, broadcast graphics and in-play analytics."],
  ];
  why.forEach(([h, b], i) => {
    const y = 2.1 + i * 1.12;
    mono(s, "0" + (i + 1), { x: L, y: y + 0.06, w: 0.4, h: 0.2, color: HEX.muted, objectName: "why num " + i });
    serif(s, h, { x: L + 0.45, y, w: 5.2, h: 0.42, fontSize: 22, objectName: "why title " + i });
    T(s, b, { x: L + 0.45, y: y + 0.46, w: 5.2, h: 0.55, fontSize: 10.5, color: HEX.soft, objectName: "why body " + i });
    hrule(s, L, y + 1.03, 5.65, false, "why rule " + i);
  });
  vrule(s, 6.55, 1.8, 4.75, "motivation divider");
  label(s, "PROBLEM FORMULATION", { x: 6.85, y: 1.78, w: 5.8, h: 0.2, objectName: "problem label" });
  const PX = 6.85, PW = R - PX;
  s.addShape(pres.shapes.RECTANGLE, { x: PX, y: 2.1, w: PW, h: 3.25, fill: { color: HEX.paper }, line: { color: HEX.ink, width: 1 }, objectName: "problem box" });
  label(s, "INPUT", { x: PX + 0.2, y: 2.25, w: 1, h: 0.2, fontSize: 8, color: HEX.orange, objectName: "input label" });
  eq(s, "in_seq", PX + 0.2, 2.5, 1.6, "frames I_1..I_T");
  T(s, "video from one static phone; focal length unknown; no markers", { x: PX + 1.55, y: 2.55, w: PW - 1.75, h: 0.4, fontSize: 10.5, color: HEX.soft, valign: "middle", objectName: "input text" });
  hrule(s, PX + 0.2, 3.07, PW - 0.4, false, "io rule");
  label(s, "OUTPUT", { x: PX + 0.2, y: 3.17, w: 1, h: 0.2, fontSize: 8, color: HEX.orange, objectName: "output label" });
  [["out_X", "metric 3-D ball trajectory"], ["out_rel", "release point and velocity"], ["out_entry", "rim-plane entry offset and angle"],
    ["out_p", "make probability, called before the rim"]].forEach(([n, d], i) => {
    const y = 3.45 + i * 0.45;
    const e = eq(s, n, PX + 0.2, y, i === 3 ? 2.9 : 1.6, d);
    T(s, d, { x: i === 3 ? PX + 0.3 + e.w : PX + 1.95, y, w: i === 3 ? PW - 0.5 - e.w : PW - 2.15, h: e.h, fontSize: 10.5, color: HEX.soft, valign: "middle", objectName: "output text " + i });
  });
  plain(s, "Film a shot on a phone; get the ball's real 3-D path in metres and a make/miss call before it reaches the rim.", PX, 5.5, PW, 1.1, "motivation plain");
  T(s, "Proposal goal: metric 3-D tracking + make/miss prediction from a smartphone — delivered, evaluated on synthetic, real phone and NBA data.",
    { x: L, y: 5.55, w: 5.65, h: 0.9, fontSize: 10.5, color: HEX.ink, objectName: "proposal line" });
  s.addNotes("SCRIPT (0:08–0:28) Why does this matter? Real ball tracking today needs a rig of six or more calibrated arena cameras. Most players only have a phone. And coaching needs metric numbers, like entry angle or how far short a miss was, not pixels. So the problem: input, video from one static phone with an unknown focal length. Output, the ball's metric 3-D path, the release, where and at what angle it crosses the rim, and a make probability before it gets there.");

  // ============================================================ 3 related work
  s = content("Motivation", "02 — RELATED WORK", "Prior systems need rigs, or skip the physics", "§ HOW WE COMPARE");
  const RC = [[L, 2.55, "APPROACH"], [3.3, 2.95, "SETUP"], [6.4, 3.2, "OUTPUT"], [9.75, R - 9.75, "WHAT WE ADD"]];
  RC.forEach(([x, w, h], i) => label(s, h, { x, y: 1.75, w, h: 0.2, objectName: "rw head " + i }));
  hrule(s, L, 2.02, CW, true, "rw head rule");
  const RW = [
    ["Hawk-Eye [7]", "Several fixed, calibrated high-speed cameras", "3-D ball path by triangulation", "Same physics from one phone"],
    ["SportVU optical tracking [10]", "Six calibrated arena cameras", "Player and ball positions at 25 Hz", "No arena install needed"],
    ["DeepSportradar ball 3-D [11]", "One broadcast camera, calibration given", "Ball 3-D from apparent size, per frame", "Self-calibration + dynamics over time"],
    ["Phone shot-tracking apps [12]", "One phone", "Make/miss and shot-location logging", "Metric arc + call before the rim"],
    ["This work", "One uncalibrated, static phone", "Metric 3-D arc, release, rim entry, P(make) 0.2 s early", "—"],
  ];
  RW.forEach((r, i) => {
    const y = 2.12 + i * 0.72, last = i === RW.length - 1;
    serif(s, r[0], { x: L, y, w: 2.55, h: 0.55, fontSize: 17, color: last ? HEX.orange : HEX.ink, objectName: "rw name " + i });
    T(s, r[1], { x: 3.3, y: y + 0.03, w: 2.9, h: 0.55, fontSize: 10.5, color: HEX.soft, objectName: "rw setup " + i });
    T(s, r[2], { x: 6.4, y: y + 0.03, w: 3.15, h: 0.55, fontSize: 10.5, color: last ? HEX.ink : HEX.soft, bold: last, objectName: "rw out " + i });
    if (!last) T(s, [{ text: "→ ", options: { color: HEX.orange, bold: true } }, { text: r[3], options: {} }], { x: 9.75, y: y + 0.03, w: R - 9.75, h: 0.55, fontSize: 10.5, objectName: "rw add " + i });
    hrule(s, L, y + 0.64, CW, last, "rw rule " + i);
  });
  T(s, "Built on classical tools: pinhole calibration [1, 2], RANSAC [3], Canny edges [4], Kalman filtering + RTS smoothing [5, 6], Levenberg–Marquardt [8], ellipse fitting [9], basketball flight physics [13].",
    { x: L, y: 5.85, w: CW, h: 0.5, fontSize: 10.5, color: HEX.soft, objectName: "rw tools" });
  s.addNotes("SCRIPT (0:28–0:38) Prior work either needs a camera rig, like Hawk-Eye or the NBA's SportVU, or skips the physics, like apps that just log makes. HoopVision calibrates itself from one phone and adds physics over time.");

  // ============================================================ 4 key idea: three priors
  pres.addSection({ title: "Method" });
  s = content("Method", "03 — KEY IDEA", "One phone has no depth, so borrow scale", "§ THREE PHYSICAL PRIORS");
  const cues = [
    ["Backboard", "1.83 × 1.07 m", "Known corners and the 3.05 m rim calibrate the camera: intrinsics K and pose R, t.", "board", "DLT → PnP → Levenberg–Marquardt on SO(3)"],
    ["Ball size", "23.8 cm", "Apparent diameter gives a depth cue; moments of the alpha matte make it blur-invariant.", "ball", "Z depth, f focal, D true and d image diameter"],
    ["Gravity", "9.81 m/s²", "Scaling the arc about the camera scales its acceleration, so a known g fixes metric scale.", "gravity", "‖g‖ = 9.81 m/s² pins the scale s"],
  ];
  const cw = 3.82, cg = 0.33;
  cues.forEach(([h, v, body, e, note], i) => {
    const x = L + i * (cw + cg);
    if (i) vrule(s, x - cg / 2, 1.85, 4.0, "cue divider " + i);
    mono(s, "0" + (i + 1), { x, y: 1.82, w: 0.6, h: 0.2, color: HEX.muted, objectName: "cue num " + i });
    serif(s, h, { x, y: 2.05, w: cw, h: 0.5, fontSize: 30, objectName: "cue title " + i });
    serif(s, v, { x, y: 2.6, w: cw, h: 0.55, fontSize: 30, color: HEX.orange, objectName: "cue value " + i });
    T(s, body, { x, y: 3.25, w: cw - 0.15, h: 0.8, fontSize: 10.5, color: HEX.soft, objectName: "cue body " + i });
    hrule(s, x, 4.15, cw - 0.1, false, "cue rule " + i);
    label(s, "KEY EQUATION", { x, y: 4.27, w: cw, h: 0.2, fontSize: 8, color: HEX.muted, objectName: "cue eq label " + i });
    eq(s, e, x, 4.6, cw - 0.15, h + " equation");
    mono(s, note, { x, y: 5.35, w: cw - 0.1, h: 0.3, fontSize: 8, color: HEX.soft, objectName: "cue note " + i });
  });
  hrule(s, L, 5.9, CW, true, "idea rule");
  serif(s, [{ text: "Fit a physical trajectory, then call the rim crossing ", options: {} }, { text: "before the ball gets there.", options: { color: HEX.orange } }],
    { x: L, y: 6.02, w: CW, h: 0.5, fontSize: 24, italic: true, objectName: "idea line" });
  s.addNotes("SCRIPT (0:38–0:53) The key idea: one camera has no depth, so I borrow scale from the world. The regulation backboard calibrates the camera. The ball's known size gives a rough depth. And gravity, 9.81 metres per second squared, fixes the scale of the whole arc.");

  // ============================================================ 5 pipeline ledger
  s = content("Method", "04 — PIPELINE", "From pixels to a prediction in five stages", "NUMPY · 85 UNIT TESTS");
  [[L, 0.45, "#"], [1.1, 1.6, "STAGE"], [2.75, 3.5, "METHOD"], [6.4, 3.75, "KEY MATH"], [10.4, R - 10.4, "RESULT"]].forEach(([x, w, h], i) =>
    label(s, h, { x, y: 1.75, w, h: 0.2, objectName: "ledger head " + i }));
  hrule(s, L, 2.02, CW, true, "ledger head rule");
  const rows = [
    ["Calibrate", "Canny edges → RANSAC board lines → DLT homography; focal from the image of the absolute conic; PnP + LM with rim and focal prior [1–4, 8, 9]", "p_calib", "31 / 32 views calibrated; focal error 1.4 %"],
    ["Detect", "Colour + motion mask, alpha matte against the median background, blur-invariant moments (or fine-tuned YOLOv8 [14])", "p_detect", "19.2 px vs 18.9 px true under 5.4 px blur"],
    ["Track", "Constant-acceleration Kalman filter, χ² gating, multi-hypothesis start, backward pass + RTS smoother [5, 6]", "p_track", "98.6 % of flight frames tracked"],
    ["Fit physics", "Gravity-fixed RANSAC + IRLS, then quadratic-drag ODE fitted by LM with exact sensitivities (RK4 + variational eq.) [13]", "p_fit", "6.6 cm rim-entry error"],
    ["Predict", "Rim-plane crossing by implicit differentiation; Monte-Carlo P(make) with the effective-hoop rule", "p_predict", "AUC 0.84 synthetic · 0.87 NBA"],
  ];
  const rh = 0.88;
  rows.forEach(([stage, method, e, res], i) => {
    const y = 2.1 + i * rh;
    mono(s, "0" + (i + 1), { x: L, y: y + 0.06, w: 0.4, h: 0.2, color: HEX.muted, objectName: "row num " + i });
    serif(s, stage, { x: 1.1, y, w: 1.6, h: 0.45, fontSize: 22, color: i === 4 ? HEX.orange : HEX.ink, objectName: "row stage " + i });
    T(s, method, { x: 2.75, y: y + 0.03, w: 3.5, h: rh - 0.12, fontSize: 9, color: HEX.soft, objectName: "row method " + i });
    eq(s, e, 6.4, y + 0.06, 3.8, stage + " equation");
    T(s, [{ text: "→ ", options: { color: HEX.orange, bold: true } }, { text: res, options: {} }], { x: 10.4, y: y + 0.03, w: R - 10.4, h: rh - 0.12, fontSize: 10, objectName: "row result " + i });
    hrule(s, L, y + rh - 0.06, CW, false, "row rule " + i);
  });
  T(s, "All geometry, filtering and optimisation implemented from first principles in NumPy; analytic Jacobians verified against finite differences.",
    { x: L, y: 6.5, w: CW, h: 0.25, fontSize: 9, color: HEX.soft, objectName: "pipeline footnote" });
  s.addNotes("SCRIPT (0:53–1:07) The pipeline has five stages: calibrate the camera from the board, detect the ball, track it with a Kalman filter, fit a trajectory with gravity and air drag, and predict where it crosses the rim. All the maths, here on the right, is written from scratch in NumPy and checked by 85 unit tests.");

  // ============================================================ 6 CV breakdown
  s = content("Method", "05 — COMPUTER VISION", "What the system sees on one shot", "SYNTHETIC · GROUND TRUTH");
  const panels = [
    ["cv_edges.png", "6a", "Edges + board model", "Canny edges (grey), fitted board model (black), 8 sub-pixel keypoints (orange): 0.42 px median error."],
    ["cv_calibration.png", "6b", "Calibrated overlay", "1 m floor grid and court lines reprojected through the recovered camera; 1.4 % median focal error."],
    ["cv_ball_blur.png", "6c", "Motion-blurred ball", `Alpha-matte moments recover a ${meta.d_est.toFixed(1)} px diameter (true ${meta.d_true.toFixed(1)} px) under ${meta.blur_px.toFixed(1)} px of blur.`],
    ["cv_rim_plane.png", "6d", "Rim-plane prediction", `Called ${meta.cutoff_before_rim_s.toFixed(2)} s early, ${meta.entry_err_cm.toFixed(1)} cm from the true entry, with 1σ / 2σ ellipses.`],
  ];
  const pw = 2.86, pg = 0.23;
  for (const [i, [f, fig, h, cap]] of panels.entries()) {
    const x = L + i * (pw + pg);
    await figure(s, f, x, 1.8, pw, 2.75, h, "panel image " + i);
    mono(s, "FIG. " + fig, { x, y: 4.72, w: pw, h: 0.2, fontSize: 8, color: HEX.orange, objectName: "panel fig " + i });
    serif(s, h, { x, y: 4.93, w: pw, h: 0.45, fontSize: 22, objectName: "panel title " + i });
    hrule(s, x, 5.45, pw, false, "panel rule " + i);
    T(s, cap, { x, y: 5.55, w: pw, h: 1.05, fontSize: 10, color: HEX.soft, objectName: "panel caption " + i });
  }
  s.addNotes("SCRIPT (1:07–1:22) Here's one shot through the vision stack. The board model locks onto Canny edges. That gives the calibrated court overlay. For a motion-blurred ball, image moments still recover its true size. And on the right, the rim entry is predicted a fifth of a second early, about 4 centimetres off.");

  // ============================================================ 7 accuracy + ablation
  pres.addSection({ title: "Results" });
  s = content("Results", "06 — ACCURACY + ABLATION", "Every physical prior earns its place", "397 SHOTS · 16 CAMERAS");
  s.addChart(pres.charts.BAR, [{ name: "Entry-point error (cm)", labels: ["Full method", "No apparent-size cue", "Homography-only calibration", "No air-drag model", "No gravity prior"],
    values: [6.6, 9.5, 21.4, 26.8, 41.7] }], {
    x: L, y: 1.75, w: 7.5, h: 4.35, barDir: "bar", objectName: "ablation chart",
    showTitle: true, title: "Ablation: rim entry-point error ε (cm), lower is better", titleFontSize: 12, titleColor: HEX.ink,
    titleFontFace: "+mn-lt", chartColors: [HEX.orange, HEX.ink, HEX.ink, HEX.ink, HEX.ink], invertedColors: [HEX.orange],
    catAxisOrientation: "maxMin", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 48, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: HEX.ink, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
    dataLabelFormatCode: "0.0", barGapWidthPct: 70, showLegend: false,
  });
  label(s, "METRIC", { x: L, y: 6.2, w: 1, h: 0.2, fontSize: 8, color: HEX.muted, objectName: "metric label" });
  eq(s, "err", L + 0.8, 6.15, 4, "entry error definition");
  vrule(s, 8.45, 1.8, 4.75, "ablation divider");
  stat(s, "6.6 cm", "median rim-entry error of the full method (6.3× better than no gravity)", 8.75, 1.8, R - 8.75, true, "ablation stat 0");
  stat(s, "0.84", "make/miss AUC from fitted features (physics rule alone: 0.62)", 8.75, 3.05, R - 8.75, false, "ablation stat 1");
  eq(s, "auc", 8.75, 4.25, R - 8.75, "AUC definition");
  plain(s, "Physics is what makes one camera work: without gravity, the 3-D guess is off by almost a full hoop width.", 8.75, 4.75, R - 8.75, 1.8, "ablation plain");
  s.addNotes("SCRIPT (1:22–1:40) On 397 simulated shots where I know the exact answer, the full method predicts the rim entry within 6.6 centimetres. The ablation shows every prior matters: drop gravity and the error is six times worse, drop air drag, four times. In plain words, physics is what makes one camera work.");

  // ============================================================ 8 real video
  s = content("Results", "07 — REAL VIDEO", "Someone else's phone video: 23 real shots", "5 CLIPS · 960×540 [19]");
  const rb = await figure(s, "real_shot_C1.jpg", L, 1.8, 7.75, 4.25, "Third-party tripod video: tracked ball, fitted arc and predicted continuation to the calibrated rim; a make", "real frame", "left");
  mono(s, "FIG. 8  clip C, shot 1: arc fitted before the cutoff (green), continuation (orange), actual MAKE", { x: L, y: rb.y + rb.h + 0.08, w: 7.75, h: 0.2,
    fontSize: 7.5, color: HEX.soft, objectName: "real caption" });
  vrule(s, 8.68, 1.8, 4.75, "real divider");
  stat(s, "10.3 m/s²", "gravity measured from video alone (true 9.81; +5 %), all 23 shots fitted", 8.95, 1.8, R - 8.95, false, "real stat 0");
  stat(s, "0.81 AUC", "physics P(make) ranks makes above misses 0.29 s before the rim", 8.95, 3.05, R - 8.95, true, "real stat 1");
  plain(s, "It works on footage I didn't make — once the backboard is located. The odds rank shots well but run too low.", 8.95, 4.4, R - 8.95, 2.15, "real plain");
  s.addNotes("SCRIPT (1:40–1:58) I didn't have time to film my own session, so I ran it on 23 real shots from other people's phone videos. Gravity measured purely from the video comes out at 10.3, within 5 percent of the truth, and the make probability separates makes from misses with AUC 0.81, about a third of a second before the rim.");

  // ============================================================ 9 Durant
  pres.addSection({ title: "Real NBA data" });
  s = content("Real NBA data", "08 — REAL NBA TRACKING · KEVIN DURANT", "Ignoring air drag invents a flaw", "SPORTVU 2015-16 [10]");
  await figure(s, "durant_drag.png", L, 1.8, 7.75, 4.55, "Durant rim-plane entries: drag-free parabola vs drag fit", "durant figure", "left");
  vrule(s, 8.68, 1.8, 4.75, "durant divider");
  stat(s, "+2.1 → −0.2 in", "where his 367 makes centre: parabola vs drag model", 8.95, 1.8, R - 8.95, true, "durant stat 0");
  label(s, "DRAG MODEL", { x: 8.95, y: 3.05, w: 2, h: 0.2, fontSize: 8, color: HEX.muted, objectName: "drag label" });
  eq(s, "drag", 8.95, 3.3, R - 8.95, "quadratic drag ODE");
  T(s, "misses short / long: 19 % / 47 % without drag → 34 % / 35 % with drag", { x: 8.95, y: 3.75, w: R - 8.95, h: 0.45, fontSize: 10.5, color: HEX.soft, objectName: "durant split" });
  plain(s, "A drag-free model says Durant misses long. With air drag his makes centre on the rim and misses split evenly.", 8.95, 4.4, R - 8.95, 2.15, "durant plain");
  s.addNotes("SCRIPT (1:58–2:12) On real NBA tracking data for Kevin Durant, a plain parabola says he misses long. Add air drag and that flaw disappears: his makes centre on the rim, and his misses split evenly short and long.");

  // ============================================================ 10 live
  s = content("Real NBA data", "09 — LIVE PREDICTION", "Calling the shot while the ball is in the air", "STREAMING EKF · 1.8 MS / UPDATE");
  s.addChart(pres.charts.LINE, [{ name: "Durant (real, cross-validated)", labels: ["0.9", "0.7", "0.5", "0.4", "0.3", "0.2", "0.1", "0.0"],
    values: [0.551, 0.586, 0.703, 0.784, 0.821, 0.867, 0.878, 0.893] }], {
    x: L, y: 1.75, w: 5.9, h: 3.7, objectName: "auc chart", showTitle: true, title: "Make/miss AUC vs seconds before the rim (Durant, cross-validated)",
    titleFontSize: 11, titleColor: HEX.ink, titleFontFace: "+mn-lt", chartColors: [HEX.orange], lineSize: 3, lineDataSymbol: "square",
    lineDataSymbolSize: 7, valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    valAxisLabelColor: HEX.soft, catAxisLabelColor: HEX.soft, valAxisLabelFontSize: 10, catAxisLabelFontSize: 10,
    valAxisLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valGridLine: { color: HEX.faint, size: 0.75 },
    catGridLine: { style: "none" }, showLegend: false, showValue: false, catAxisLineColor: HEX.ink, valAxisLineShow: false,
  });
  await figure(s, "live_traces.png", 6.85, 1.8, R - 6.85, 3.6, "Live P(make) for one made and one missed Durant shot", "live traces");
  hrule(s, L, 5.6, CW, true, "live rule");
  label(s, "EKF UPDATE", { x: L, y: 5.72, w: 2, h: 0.2, fontSize: 8, color: HEX.muted, objectName: "ekf label" });
  eq(s, "ekf", L, 5.98, 3.3, "EKF measurement update");
  serif(s, "0.87", { x: 4.25, y: 5.7, w: 1.1, h: 0.6, fontSize: 36, color: HEX.orange, objectName: "live stat value" });
  T(s, "AUC 0.2 s before the rim; 93 % accurate on the 41 % of shots it commits to early", { x: 5.35, y: 5.75, w: 2.4, h: 0.8, fontSize: 9.5, color: HEX.soft, objectName: "live stat label" });
  plain(s, "A third of a second before the rim, it is right far more often than chance.", 7.95, 5.7, R - 7.95, 0.95, "live plain");
  s.addNotes("SCRIPT (2:12–2:27) Run live, an extended Kalman filter on the drag model updates the make probability every frame in under 2 milliseconds. Accuracy climbs from near chance at 0.9 seconds out to AUC 0.87 at 0.2 seconds before the rim.");

  // ============================================================ 11 what fell short
  pres.addSection({ title: "Analysis" });
  s = content("Analysis", "10 — WHAT FELL SHORT, AND WHY", "Physics holds; board-finding is the gap", "§ HONEST ANALYSIS");
  [[L, 2.6, "WHAT FELL SHORT"], [3.4, 3.7, "WHY"], [7.3, 2.75, "EVIDENCE"], [10.25, R - 10.25, "NEXT STEP"]].forEach(([x, w, h], i) =>
    label(s, h, { x, y: 1.75, w, h: 0.2, objectName: "fs head " + i }));
  hrule(s, L, 2.02, CW, true, "fs head rule");
  const FS = [
    ["Auto-calibration on real clips", "Fences and a non-regulation board fool the edge-based board finder", "failed on every real view; corners placed by hand (31/32 on synthetic)", "Learn board keypoints from labelled real frames"],
    ["P(make) too low on real video", "Uncertainty covers the arc fit but not calibration error (10–40 cm at the rim)", "AUC 0.81, yet every P < 0.5", "Propagate calibration covariance"],
    ["Learned detector, no 3-D gain", "Boxes run ~4 % small, which biases depth through Z = fD/d", "ball AP 0.95 vs 0.62; error 13 vs 12 cm", "Size-calibrated detector head"],
    ["Arc precision as a forecast", "Season FG% already captures most shooter skill", "r 0.30 vs 0.34 over 41,455 NBA shots", "Combine both in one model"],
  ];
  FS.forEach((r, i) => {
    const y = 2.12 + i * 0.86;
    serif(s, r[0], { x: L, y, w: 2.7, h: 0.75, fontSize: 18, objectName: "fs what " + i });
    T(s, r[1], { x: 3.4, y: y + 0.03, w: 3.6, h: 0.7, fontSize: 10, color: HEX.soft, objectName: "fs why " + i });
    T(s, r[2], { x: 7.3, y: y + 0.03, w: 2.7, h: 0.7, fontSize: 10, objectName: "fs ev " + i });
    T(s, [{ text: "→ ", options: { color: HEX.orange, bold: true } }, { text: r[3], options: {} }], { x: 10.25, y: y + 0.03, w: R - 10.25, h: 0.7, fontSize: 10, objectName: "fs next " + i });
    hrule(s, L, y + 0.78, CW, false, "fs rule " + i);
  });
  plain(s, "The physics and maths hold up on real data. The open problem is finding the backboard automatically in messy real scenes.", L, 5.65, CW, 0.95, "fs plain");
  s.addNotes("SCRIPT (2:27–2:37) What fell short: automatic calibration failed on every real clip, because fences and a non-standard board fooled it, so I placed the corners by hand. And the probabilities run low because they ignore calibration error.");

  // ============================================================ 12 closing
  pres.addSection({ title: "Wrap-up" });

  // ============================================================ 12 simple takeaways
  s = content("Wrap-up", "11 — IN SIMPLE WORDS", "What improved, and what it unlocks", "§ TAKEAWAYS");
  label(s, "HOW MUCH BETTER · RIM ERROR ON 397 TEST SHOTS", { x: L, y: 1.75, w: 5.3, h: 0.2, objectName: "imp label" });
  [["−84 %", "Gravity physics", "41.7 → 6.6 cm error"], ["−75 %", "Air-drag model", "26.8 → 6.6 cm error"],
   ["−69 %", "Full self-calibration", "21.4 → 6.6 cm vs. a simple homography"], ["−31 %", "Ball-size depth cue", "9.5 → 6.6 cm error"]].forEach(([p, h, d], i) => {
    const y = 2.08 + i * 0.8;
    serif(s, p, { x: L, y, w: 1.75, h: 0.6, fontSize: 40, color: HEX.orange, valign: "middle", objectName: "imp pct " + i });
    T(s, h, { x: L + 1.85, y: y + 0.04, w: 3.3, h: 0.28, fontSize: 13, bold: true, objectName: "imp head " + i });
    T(s, d, { x: L + 1.85, y: y + 0.33, w: 3.3, h: 0.25, fontSize: 10, color: HEX.soft, objectName: "imp detail " + i });
    if (i < 3) hrule(s, L, y + 0.72, 5.3, false, "imp rule " + i);
  });
  vrule(s, 6.15, 1.8, 3.5, "simple divider");
  label(s, "BEFORE", { x: 6.45, y: 1.75, w: 2.8, h: 0.2, color: HEX.muted, objectName: "before label" });
  label(s, "NOW, WITH HOOPVISION", { x: 9.75, y: 1.75, w: R - 9.75, h: 0.2, color: HEX.orange, objectName: "now label" });
  [["Metric 3-D shot tracking needed a multi-camera arena rig", "One phone on a tripod"],
   ["Make or miss known only after the ball arrives", "Called 0.2 s early (AUC 0.87, real NBA shots)"],
   ["Phone video gives pixels, not metres", "Metres: gravity measured within 5 % on real video"],
   ["Simple parabola fits invent a ‘misses long’ bias", "Drag model removes it (+2.1 → −0.2 in)"]].forEach(([b, n], i) => {
    const y = 2.08 + i * 0.8;
    T(s, b, { x: 6.45, y, w: 2.85, h: 0.6, fontSize: 10.5, color: HEX.soft, valign: "middle", objectName: "before " + i });
    T(s, "→", { x: 9.35, y, w: 0.3, h: 0.6, fontSize: 14, bold: true, color: HEX.orange, valign: "middle", objectName: "arrow " + i });
    T(s, n, { x: 9.75, y, w: R - 9.75, h: 0.6, fontSize: 11, bold: true, valign: "middle", objectName: "now " + i });
    if (i < 3) hrule(s, 6.45, y + 0.72, R - 6.45, false, "ba rule " + i);
  });
  hrule(s, L, 5.42, CW, true, "simple band rule");
  const bw = (CW - 0.6) / 3;
  [["WHAT WE DID", "Turned one phone video into the ball's real 3-D path, release and rim entry, plus a make/miss call before the rim."],
   ["WHY IT MATTERS", "Coaching numbers (entry angle, short vs. long misses) for anyone with a phone; live graphics and in-play analytics without a rig."],
   ["WHAT'S NEXT", "Find the backboard automatically in real gyms, record my own 30–50-shot session, and run it live as a phone app."]].forEach(([h, b], i) => {
    const x = L + i * (bw + 0.3);
    if (i) vrule(s, x - 0.15, 5.55, 1.05, "band divider " + i);
    label(s, h, { x, y: 5.55, w: bw, h: 0.2, color: i === 2 ? HEX.orange : HEX.ink, objectName: "band label " + i });
    T(s, b, { x, y: 5.8, w: bw, h: 0.8, fontSize: 10.5, color: HEX.soft, objectName: "band text " + i });
  });
  s.addNotes("SCRIPT (2:37–2:53) In simple terms: adding gravity physics cut the error by 84 percent, air drag by 75, and self-calibration by 69. Before, metric shot tracking needed an arena camera rig; now one phone does it, and calls the shot 0.2 seconds early. That puts real coaching numbers in anyone's pocket. Next: find the backboard automatically and run it live as an app.");
  s = pres.addSlide({ masterName: "GRID_COVER", sectionTitle: "Wrap-up" });
  deco(s, "glitch_ink.png", L, 0.45, 0.95, 6.2, "closing glitch");
  deco(s, "qr_b.png", R - 0.62, 0.6, 0.62, 0.62, "qr patch");
  label(s, "12 — CONCLUSION", { x: 2.0, y: 0.75, w: R - 2.85, h: 0.25, color: HEX.orange, align: "right", objectName: "closing kicker" });
  serif(s, [{ text: "One phone. Real physics.", options: { breakLine: true } }, { text: "A call ", options: {} },
    { text: "before the rim.", options: { color: HEX.orange } }], { x: 2.0, y: 1.2, w: R - 2.0, h: 2.2, fontSize: 64, align: "right",
    lineSpacingMultiple: 0.92, objectName: "closing title" });
  hrule(s, 2.0, 3.75, R - 2.0, true, "closing rule");
  const tk = [
    ["Physics makes one camera metric", "Gravity fixes scale; the drag model removes a 0.5 m extrapolation error and a false ‘misses long’ bias."],
    ["Prediction works in flight", "AUC 0.87 a fifth of a second before the rim on real NBA shots, at 1.8 ms per update."],
    ["Calibration is the bottleneck", "Real clips needed hand-placed board corners. Next: learn board keypoints from labelled real frames."],
  ];
  const tw = (R - 2.0 - 0.7) / 3;
  tk.forEach(([h, b], i) => {
    const x = 2.0 + i * (tw + 0.35);
    if (i) vrule(s, x - 0.175, 3.95, 2.1, "takeaway divider " + i);
    mono(s, "0" + (i + 1), { x, y: 3.95, w: 0.5, h: 0.2, color: HEX.muted, objectName: "takeaway num " + i });
    serif(s, h, { x, y: 4.2, w: tw, h: 0.8, fontSize: 24, objectName: "takeaway title " + i });
    T(s, b, { x, y: 5.05, w: tw, h: 1.0, fontSize: 10.5, color: HEX.soft, objectName: "takeaway body " + i });
  });
  mono(s, "code: github.com/thedhruvhegde/hoopvision  ·  AI-assisted code, slides and figures, documented per course policy", { x: 2.0, y: 6.42, w: R - 2.0, h: 0.22,
    fontSize: 8, color: HEX.soft, align: "right", objectName: "closing footnote" });
  s.addNotes("SCRIPT (2:53–2:58) One phone, real physics, a call before the rim. Thank you.");

  // ============================================================ 13 works cited
  s = content("Wrap-up", "WORKS CITED", "References", "§ BIBLIOGRAPHY");
  const refs = [
    "R. Hartley, A. Zisserman. Multiple View Geometry in Computer Vision, 2nd ed. Cambridge Univ. Press, 2004.",
    "Z. Zhang. A flexible new technique for camera calibration. IEEE TPAMI 22(11):1330–1334, 2000.",
    "M. A. Fischler, R. C. Bolles. Random sample consensus. Communications of the ACM 24(6):381–395, 1981.",
    "J. Canny. A computational approach to edge detection. IEEE TPAMI 8(6):679–698, 1986.",
    "R. E. Kalman. A new approach to linear filtering and prediction problems. J. Basic Engineering 82(1):35–45, 1960.",
    "H. E. Rauch, F. Tung, C. T. Striebel. Maximum likelihood estimates of linear dynamic systems. AIAA J. 3(8):1445–1450, 1965.",
    "N. Owens, C. Harris, C. Stennett. Hawk-Eye tennis system. Int. Conf. on Visual Information Engineering, 182–185, 2003.",
    "J. J. Moré. The Levenberg–Marquardt algorithm: implementation and theory. Numerical Analysis, LNM 630:105–116, 1978.",
    "R. Halíř, J. Flusser. Numerically stable direct least squares fitting of ellipses. WSCG, 1998.",
    "SportVU player-tracking data, NBA 2015–16 season. Public archive: github.com/sealneaward/nba-movement-data.",
    "G. Van Zandycke et al. DeepSportradar-v1: Computer vision dataset for sports understanding. ACM MMSports, 2022.",
    "NEX Team Inc. HomeCourt basketball app. homecourt.ai.",
    "P. J. Brancazio. Physics of basketball. American Journal of Physics 49(4):356–365, 1981.",
    "G. Jocher, A. Chaurasia, J. Qiu. Ultralytics YOLOv8, 2023. github.com/ultralytics/ultralytics.",
    "J. Redmon, S. Divvala, R. Girshick, A. Farhadi. You only look once: unified, real-time object detection. CVPR, 2016.",
    "T.-Y. Lin et al. Microsoft COCO: Common objects in context. ECCV, 2014.",
    "E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson. Comparing areas under correlated ROC curves. Biometrics 44(3):837–845, 1988.",
    "G. W. Brier. Verification of forecasts expressed in terms of probability. Monthly Weather Review 78(1):1–3, 1950.",
    "chonyy. basketball-shot-detection and AI-basketball-analysis (test videos). github.com/chonyy.",
    "avishah3. AI-Basketball-Shot-Detection-Tracker (basketball YOLO weights, evaluation only). GitHub.",
  ];
  const half = Math.ceil(refs.length / 2), colW = (CW - 0.5) / 2;
  refs.forEach((r, i) => {
    const col = i < half ? 0 : 1, row = i % half;
    const x = L + col * (colW + 0.5), y = 1.78 + row * 0.49;
    mono(s, `[${i + 1}]`, { x, y, w: 0.45, h: 0.4, fontSize: 8, color: HEX.orange, objectName: "ref num " + i });
    T(s, r, { x: x + 0.48, y, w: colW - 0.48, h: 0.45, fontSize: 9, color: HEX.ink, objectName: "ref " + i });
  });
  s.addNotes("Works cited (not presented aloud).");

  // ============================================================ backups
  pres.addSection({ title: "Backup" });
  s = content("Backup", "BACKUP A — LEAGUE SCALE · 632 GAMES", "Misses are short/long more than left/right", "41,455 SHOTS · 412 PLAYERS");
  await figure(s, "league_stars.png", L, 1.75, CW, 3.6, "Rim-plane entries for Curry, Durant and Thompson", "league figure");
  hrule(s, L, 5.55, CW, true, "league rule");
  [["41,455", "tracked jump shots, drag-refitted"], ["1.4×", "depth spread vs lateral spread, league-wide", true], ["#1 · #2", "Curry and Durant in depth precision"]].forEach(([b, l, hot], i) => {
    const x = L + i * 2.95;
    if (i) vrule(s, x - 0.15, 5.7, 0.95, "league divider " + i);
    serif(s, b, { x, y: 5.66, w: 2.7, h: 0.55, fontSize: 34, color: hot ? HEX.orange : HEX.ink, objectName: "league stat " + i });
    T(s, l, { x, y: 6.25, w: 2.7, h: 0.4, fontSize: 10, color: HEX.soft, objectName: "league label " + i });
  });
  plain(s, "Shooters miss by distance, not aim.", 9.55, 5.7, R - 9.55, 0.95, "league plain");
  s.addNotes("Backup for questions: league-wide SportVU analysis.");

  s = content("Backup", "BACKUP B — LEARNED COMPONENTS", "Learned detector: finds more, not better", "Q&A ONLY");
  s.addChart(pres.charts.BAR, [{ name: "Ball AP@0.5", labels: ["YOLOv8n fine-tuned (ours)", "Third-party basketball YOLO", "Classical colour + motion", "COCO ‘sports ball’ [16]"],
    values: [0.946, 0.712, 0.619, 0.222] }], {
    x: L, y: 1.75, w: 7.5, h: 4.6, barDir: "bar", objectName: "detector chart",
    showTitle: true, title: "Ball detection AP @ IoU 0.5 (3,022 rendered frames)", titleFontSize: 12, titleColor: HEX.ink,
    titleFontFace: "+mn-lt", chartColors: [HEX.orange, HEX.ink, HEX.ink, HEX.ink], invertedColors: [HEX.orange],
    catAxisOrientation: "maxMin", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1.1, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: HEX.ink, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
    dataLabelFormatCode: "0.00", barGapWidthPct: 70, showLegend: false,
  });
  vrule(s, 8.45, 1.8, 4.75, "learned divider");
  stat(s, "13 vs 12 cm", "3-D entry error, fine-tuned YOLO [14] vs classical; boxes ~4 % small bias depth", 8.75, 1.8, R - 8.75, true, "learned stat 0");
  stat(s, "0.05 %", "focal agreement with DeepSportradar's official calibration on a real arena frame [11]", 8.75, 3.15, R - 8.75, false, "learned stat 1");
  stat(s, "19 / 23", "real shots where YOLOv8-pose located the release", 8.75, 4.5, R - 8.75, false, "learned stat 2");
  mono(s, "fine-tune: 1 CPU epoch on rendered frames; fires on clutter in real video · 12 shots, differences not significant", { x: L, y: 6.45, w: CW, h: 0.2,
    fontSize: 8, color: HEX.soft, objectName: "learned footnote" });
  s.addNotes("Backup for questions: learned detector, pose network and DeepSportradar cross-check.");

  s = content("Backup", "BACKUP C — REAL-VIDEO PHYSICS CHECKS", "Recovered 3-D arcs pass physics checks", "Q&A ONLY · 23 SHOTS");
  const sb = await figure(s, "real_side_view.png", L, 1.8, 7.2, 3.3, "Side view of the 23 recovered arcs, made in green and missed in red", "side view", "left");
  mono(s, "FIG. C1  all 23 recovered arcs, release to rim (green made, red missed)", { x: L, y: sb.y + sb.h + 0.08, w: 7.2, h: 0.2, fontSize: 7.5, color: HEX.soft, objectName: "side caption" });
  label(s, "FREE-FALL CHECK", { x: L, y: 5.45, w: 3, h: 0.2, fontSize: 8, color: HEX.orange, objectName: "gfree label" });
  eq(s, "gfree", L, 5.72, 7.2, "free acceleration fit");
  T(s, "Clip A2 gave ‖ĝ‖ ≈ 40 m/s² at its nominal 30 fps: it had been sped up 2×. At the true 15 fps it gives 9.4–10.9 m/s².",
    { x: L, y: 6.12, w: 7.2, h: 0.5, fontSize: 10, objectName: "speedup note" });
  const chk = [["free-fall ‖ĝ‖ (median, IQR)", "10.27 m/s² (10.13–10.44)"], ["fitted acceleration vs vertical", "2.9°"], ["arc reprojection RMSE", "0.65 px"],
    ["release height · speed · angle", "2.31 m · 7.6 m/s · 52°"], ["entry angle (median)", "46°"], ["entry offset, makes vs misses", "20 cm vs 32 cm"], ["±10 % focal → entry angle", "± 0.7°"]];
  const tx = 8.2, tw2 = R - tx;
  label(s, "CHECK", { x: tx, y: 1.8, w: 2.4, h: 0.2, objectName: "check head 0" });
  label(s, "VALUE", { x: tx + 2.45, y: 1.8, w: tw2 - 2.45, h: 0.2, align: "right", objectName: "check head 1" });
  hrule(s, tx, 2.07, tw2, true, "check head rule");
  chk.forEach(([k, v], i) => {
    const y = 2.17 + i * 0.6;
    T(s, k, { x: tx, y, w: 1.9, h: 0.45, fontSize: 10, color: HEX.soft, valign: "middle", objectName: "check key " + i });
    mono(s, v, { x: tx + 1.95, y, w: tw2 - 1.95, h: 0.45, fontSize: 9.5, align: "right", valign: "middle", objectName: "check value " + i });
    hrule(s, tx, y + 0.52, tw2, false, "check rule " + i);
  });
  s.addNotes("Backup for questions: physics sanity checks on the 23 real-video shots.");

  await pres.writeFile({ fileName: OUT });
  fs.writeFileSync(OUT + ".theme.json", JSON.stringify(THEME));  // applied by fix_fonts.py
  console.log("wrote", OUT);
}
main().catch((e) => { console.error(e); process.exit(1); });
