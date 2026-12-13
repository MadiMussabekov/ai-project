// Final defense deck. Run: node build_deck.js  -> ../Defense_Adaptive_Retrieval_Routing.pptx
// Same palette as the Week 7 proposal deck.
const pptxgen = require("pptxgenjs");
const path = require("path");

const FIG = (f) => path.join(__dirname, "..", "..", "results", "figures", f);
const OUT = path.join(__dirname, "..", "Defense_Adaptive_Retrieval_Routing.pptx");

const NAVY = "1E2430", INK = "1E2430", MUTED = "5B6170", LINE = "D9D6CC", CARD = "F2F0EA",
  BG = "FBFAF7", BLUE = "2E5E8E", ORANGE = "C1631F", GRAY = "A9B0BC", WHITE = "FFFFFF", GREEN = "2E7D4F";
const FONT = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Adaptive Retrieval Routing for RAG: final defense";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

// ------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK", background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.55, w: 8.8, h: 0.3, fontSize: 10, bold: true, color: "A9B0BC", charSpacing: 1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.95, w: 8.8, h: 1.2, fontSize: 34, bold: true, color: WHITE, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: BG },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.5, y: 0.28, w: 7.5, h: 0.25, fontSize: 9, bold: true, color: MUTED, charSpacing: 1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.52, w: 9.0, h: 0.55, fontSize: 24, bold: true, color: INK, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "Adaptive Retrieval Routing for RAG · final defense", options: { x: 0.5, y: 5.25, w: 6, h: 0.22, fontSize: 8, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.22, fontSize: 8, color: MUTED, align: "right" },
});

// ------------------------------------------------------------- helpers
const T = (s, text, o) => s.addText(text, { isTextBox: true, fontFace: FONT, color: INK, margin: 0, valign: "top", ...o });
const card = (s, x, y, w, h, fill = CARD, line = LINE) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: line, width: 0.75 }, rectRadius: 0.06 });
const content = (kicker, title, speaker, notes) => {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  s.addNotes(`[${speaker}] ${notes}`);
  return s;
};
const pill = (s, x, y, text, color) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.25, h: 0.26, fill: { color }, line: { color }, rectRadius: 0.13 });
  T(s, text, { x, y, w: 1.25, h: 0.26, fontSize: 9, bold: true, color: WHITE, align: "center", valign: "middle" });
};
const chartBase = {
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT,
  catAxisLabelFontSize: 10, valAxisLabelFontSize: 9, dataLabelFontFace: FONT, dataLabelFontSize: 9, dataLabelColor: INK,
  valGridLine: { color: "E3E1DA", size: 0.5 }, catGridLine: { style: "none" }, legendFontFace: FONT, legendFontSize: 10,
  legendColor: INK, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  catAxisLineShow: true, valAxisLineShow: false, barGapWidthPct: 60,
};

// ===================================================================== 1
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("SIS TEAM PROJECT · FINAL DEFENSE · WEEK 15", { placeholder: "kicker" });
  s.addText("Adaptive Retrieval Routing for RAG", { placeholder: "title" });
  T(s, "Can an agent learn which retriever to use for each question?", { x: 0.6, y: 2.05, w: 8.8, h: 0.4, fontSize: 16, color: "CADCFC" });
  T(s, "Team", { x: 0.6, y: 3.45, w: 8.8, h: 0.25, fontSize: 10, bold: true, color: "A9B0BC", charSpacing: 1 });
  T(s, "Madi Mussabekov · Azat Amen · Altair Kabdrakhmanov\nAzat Abutalifov · Aslanbek Assylbekov · Shyngys Utzhanov",
    { x: 0.6, y: 3.75, w: 8.8, h: 0.7, fontSize: 14, color: WHITE, paraSpaceAfter: 2 });
  T(s, "Introduction to Artificial Intelligence · KBTU · Fall 2026 · Prof. A. Zh. Akzhalova", { x: 0.6, y: 4.95, w: 8.8, h: 0.25, fontSize: 9, color: "A9B0BC" });
  s.addNotes("[Speaker 1] Good morning. We are six students; each of us will introduce the part we built. Our question: can an agent learn, per question, whether to use keyword search, embedding search or both, and is it worth it once you count the time it costs? Short answer up front: the headroom is large, but most of it cannot be predicted from the question. We will show why, and what we built instead, which does beat the best fixed retriever.");
}

// ===================================================================== 2 agenda
{
  const s = content("Agenda", "What we will show", "Speaker 1",
    "Here is the order. Each block is presented by the person who built it, so you can direct questions to the owner. The live code demo comes near the end.");
  const rows = [["1", "Broader context and claims", "why one retriever is not enough"], ["2", "Literature review", "what others route, and how"],
    ["3", "System, agents and algorithms", "reflex, supervised, bandits, LLM, Q-learning"], ["4", "Data and experimental design", "three corpora, statistics"],
    ["5", "Results, critique, and what we built from it", "what failed, why, and the better system"], ["6", "Reliability check and live demo", "NIST AI RMF, code run"],
    ["7", "Conclusion and questions", ""]];
  rows.forEach(([n, t, w], i) => {
    const y = 1.3 + i * 0.53;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.38, h: 0.38, fill: { color: i === 4 ? ORANGE : BLUE }, line: { color: i === 4 ? ORANGE : BLUE } });
    T(s, n, { x: 0.6, y, w: 0.38, h: 0.38, fontSize: 12, bold: true, color: WHITE, align: "center", valign: "middle" });
    T(s, t, { x: 1.15, y: y + 0.04, w: 4.4, h: 0.32, fontSize: 15, bold: true });
    T(s, w, { x: 5.6, y: y + 0.07, w: 3.9, h: 0.3, fontSize: 12, color: MUTED });
  });
}

// ===================================================================== 3 context
{
  const s = content("1 · Broader context", "RAG systems use one retriever for every question", "Speaker 1",
    "A RAG system retrieves documents first and answers from them, so retrieval caps answer quality. Keyword search, BM25, matches exact tokens: great for json.dumps or an error code. Dense search compares embeddings: great for paraphrases. Hybrid runs both and fuses the lists, the usual industry default. Our own measurements surprised us: the expensive part is not the search, it is embedding the question, about 11 to 17 milliseconds. So hybrid costs almost nothing over dense, and BM25 is 20 to 40 times cheaper than either.");
  const cols = [["BM25 (keyword)", "Exact names, error codes, identifiers", "“How do I make json.dumps sort the keys?”", "0.3–0.7 ms"],
    ["Dense (embeddings)", "Paraphrased, conceptual questions", "“How can I run many slow jobs at once?”", "11–22 ms"],
    ["Hybrid (RRF fusion)", "Mixed questions; runs both, most robust", "“Why does copytree fail on existing dirs?”", "12–23 ms"]];
  cols.forEach(([h, b, e, ms], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.3, 2.85, 2.65, WHITE);
    T(s, h, { x: x + 0.2, y: 1.45, w: 2.5, h: 0.35, fontSize: 15, bold: true });
    T(s, "BEST FOR", { x: x + 0.2, y: 1.85, w: 2.5, h: 0.2, fontSize: 8, bold: true, color: MUTED });
    T(s, b, { x: x + 0.2, y: 2.05, w: 2.5, h: 0.5, fontSize: 12 });
    T(s, e, { x: x + 0.2, y: 2.6, w: 2.5, h: 0.55, fontSize: 11, italic: true, color: MUTED });
    T(s, ms, { x: x + 0.2, y: 3.25, w: 2.5, h: 0.45, fontSize: 22, bold: true, color: i === 0 ? BLUE : ORANGE });
    T(s, "measured latency / question", { x: x + 0.2, y: 3.65, w: 2.5, h: 0.2, fontSize: 9, color: MUTED });
  });
  T(s, [{ text: "Broader point: ", options: { bold: true } },
    { text: "BEIR (Thakur et al., 2021) showed no retriever wins on every dataset. If the best choice depends on the question, an agent could choose per question and pay for hybrid only when needed." }],
  { x: 0.5, y: 4.2, w: 9.0, h: 0.75, fontSize: 12 });
}

// ===================================================================== 4 claims
{
  const s = content("1 · Problem statement and claims", "Routing as a decision under uncertainty", "Speaker 1",
    "Formally: the state is the question's feature vector, the action is the retriever, and the reward is nDCG at 10 minus lambda times latency. Lambda is the price of time. We only see the reward of the action we take, which makes this a contextual bandit. We set out four claims, and we will tell you honestly which ones survived: headroom yes, learned routing capturing it no, latency savings yes, and one we did not expect, that hard labels are a bad training signal. The fifth claim came from our own critique: learn what is stable, the fusion weight and one confidence threshold, instead of a per-question choice. That one held: on two of three corpora with our original embedder, and on all three with a stronger one.");
  card(s, 0.5, 1.3, 4.3, 1.35, NAVY, NAVY);
  T(s, "REWARD", { x: 0.7, y: 1.42, w: 3.9, h: 0.2, fontSize: 9, bold: true, color: "A9B0BC" });
  T(s, "r(q, a) = nDCG@10 − λ · latency / 100 ms", { x: 0.7, y: 1.67, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: WHITE });
  T(s, "a ∈ {BM25, dense, hybrid} · state x(q) = question features · one decision per question = contextual bandit",
    { x: 0.7, y: 2.1, w: 3.9, h: 0.5, fontSize: 10, color: "CADCFC" });
  T(s, "Research questions", { x: 0.5, y: 2.85, w: 4.3, h: 0.3, fontSize: 14, bold: true });
  T(s, [{ text: "RQ1 Can a learned router beat the best fixed retriever at lower latency?", options: { bullet: true, breakLine: true } },
    { text: "RQ2 Which agent type works best: reflex, supervised, LLM, bandit, Q-learning?", options: { bullet: true, breakLine: true } },
    { text: "RQ3 Does a policy learned on one corpus transfer to another?", options: { bullet: true } }],
  { x: 0.5, y: 3.2, w: 4.3, h: 1.6, fontSize: 12, paraSpaceAfter: 4 });
  T(s, "Claims, as tested", { x: 5.2, y: 1.3, w: 4.3, h: 0.3, fontSize: 14, bold: true });
  const claims = [["C1 Large headroom: an oracle beats any fixed retriever", "CONFIRMED", GREEN],
    ["C2 A learned router captures a significant part of it", "NOT CONFIRMED", ORANGE],
    ["C3 Routing saves latency at equal quality", "CONFIRMED*", GREEN],
    ["C4 Hard oracle labels are a poor training signal", "FOUND", BLUE],
    ["C5 Learned fusion + cascade beat the best fixed", "CONFIRMED", GREEN]];
  claims.forEach(([c, v, col], i) => {
    const y = 1.68 + i * 0.62;
    card(s, 5.2, y, 4.3, 0.54, WHITE);
    T(s, c, { x: 5.35, y: y + 0.06, w: 2.75, h: 0.44, fontSize: 11, valign: "middle" });
    pill(s, 8.13, y + 0.14, v, col);
  });
  T(s, "* rules on the domain corpus: −6.0 ms per question, 95% CI [−6.9, −5.1]", { x: 5.2, y: 4.82, w: 4.3, h: 0.25, fontSize: 9, color: MUTED });
}

// ===================================================================== 5 literature
{
  const s = content("2 · Comparative literature review", "Others route whether to retrieve; few route between retrievers", "Speaker 2",
    "Most adaptive-RAG work decides whether to retrieve or how many steps to take. Adaptive-RAG trains a small classifier on automatic labels; we reuse exactly that method as our published baseline, with the label 'best retriever'. Mallen et al. use one hand-made feature, entity popularity, much like our rules. Self-RAG puts the decision inside a fine-tuned LLM; our LLM router is the zero-shot version. RouteLLM routes between LLMs with a cost term, the closest in spirit. Our view: almost nobody charges the router for its own decision time, and that changes the ranking of designs.");
  const hdr = ["Work", "What is decided", "Router cost counted?", "Use in our project"].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } }));
  const rows = [
    ["Adaptive-RAG (NAACL 2024)", "how many retrieval steps", "no", "our published baseline"],
    ["Mallen et al. (ACL 2023)", "retrieve or not", "no", "like our reflex rules"],
    ["Self-RAG (ICLR 2024)", "when to retrieve", "no", "≈ our LLM router"],
    ["RouteLLM (2024)", "strong vs weak LLM", "yes ($)", "same trade-off"],
    ["LinUCB (WWW 2010)", "which item to show", "–", "our main online learner"],
    ["This project", "BM25 vs dense vs hybrid", "yes, incl. router time", "–"],
  ].map((r, i) => r.map((t) => ({ text: t, options: i === 5 ? { bold: true, fill: { color: "E6EDF5" } } : {} })));
  s.addTable([hdr, ...rows], { x: 0.5, y: 1.3, w: 9.0, colW: [2.6, 2.4, 1.9, 2.1], fontFace: FONT, fontSize: 13, color: INK,
    border: { type: "solid", pt: 0.5, color: LINE }, fill: { color: WHITE }, rowH: 0.47, valign: "middle", margin: 0.08 });
  T(s, "Gap we fill: almost nobody routes between retrievers or charges the router for its own decision time.",
    { x: 0.5, y: 4.8, w: 9.0, h: 0.3, fontSize: 12, bold: true, color: BLUE });
}

// ===================================================================== 6 system
{
  const s = content("3 · System", "One environment, many agents", "Speaker 2",
    "This is the whole system. A question becomes a 27-number feature vector: surface cues like identifiers, the question word, IDF statistics from the BM25 index, and 8 PCA components of its embedding. A router picks a retriever, we retrieve and the local llama answers from the top passages. The key engineering decision is the oracle table: we run every action on every question once and store quality and timing. Bandits replay that table and see only the reward of the arm they pull, so every agent faces exactly the same environment and every experiment is repeatable in seconds.");
  const steps = [["Question q", "user input"], ["Features x(q)", "27 dims: surface, type, IDF, embedding PCA"], ["Router π(x)", "5 agent types compared"],
    ["Retriever a", "BM25 · dense · hybrid"], ["Answer", "llama3.1 with citations"]];
  steps.forEach(([h, b], i) => {
    const x = 0.5 + i * 1.86;
    card(s, x, 1.35, 1.62, 1.25, i === 2 ? NAVY : WHITE, i === 2 ? NAVY : LINE);
    T(s, h, { x: x + 0.12, y: 1.47, w: 1.4, h: 0.3, fontSize: 13, bold: true, color: i === 2 ? WHITE : INK });
    T(s, b, { x: x + 0.12, y: 1.82, w: 1.4, h: 0.7, fontSize: 10, color: i === 2 ? "CADCFC" : MUTED });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.65, y: 1.85, w: 0.18, h: 0.25, fill: { color: GRAY }, line: { color: GRAY } });
  });
  card(s, 0.5, 2.9, 5.6, 2.05, CARD);
  T(s, "Oracle table: the environment", { x: 0.7, y: 3.02, w: 5.2, h: 0.3, fontSize: 14, bold: true });
  T(s, [{ text: "Every question × every action, run once: nDCG@10, Recall@5, MRR, stage timings, confidence, reformulation results", options: { bullet: true, breakLine: true } },
    { text: "Bandits replay it and see only the reward of the arm they pulled", options: { bullet: true, breakLine: true } },
    { text: "Same environment for every agent → fair, repeatable, seconds per run", options: { bullet: true, breakLine: true } },
    { text: "Also gives the upper bound: the best action per question", options: { bullet: true } }],
  { x: 0.7, y: 3.38, w: 5.25, h: 1.55, fontSize: 11, paraSpaceAfter: 3 });
  card(s, 6.3, 2.9, 3.2, 2.05, WHITE);
  T(s, "Fairness rule", { x: 6.5, y: 3.02, w: 2.9, h: 0.3, fontSize: 14, bold: true, color: ORANGE });
  T(s, "A router pays for its own decision. If it needs the query embedding and then picks BM25, the embedding call is charged. The LLM router pays for its LLM call.",
    { x: 6.5, y: 3.38, w: 2.85, h: 1.5, fontSize: 11 });
}

// ===================================================================== 7 routers
{
  const s = content("3 · Agents", "Every agent type from the course, on the same task", "Speaker 2",
    "We compare agents of every type from the course, in four groups. No learning: the rules, a simple reflex agent with four if-then rules (identifier means BM25, a long how or why question means dense, otherwise hybrid), and the zero-shot LLM, which reads a tool description and answers in JSON. Supervised: the classifier is Adaptive-RAG's method, logistic regression on the best-retriever label; reward regression is our fix after we found the tie problem, it predicts the reward of each action instead. Bandits learn online: epsilon-greedy, linear epsilon-greedy and LinUCB. Look first: these agents see some retrieval before they decide, the BM25-first routers and the Q-learning cascade.");
  const g = [["No learning", "Rules (reflex) · LLM zero-shot", "if-then rules; llama3.1 picks a tool", GRAY],
    ["Supervised, offline", "Classifier · Reward regression", "Adaptive-RAG labels; our fix: predict the reward", BLUE],
    ["Bandits, online", "ε-greedy · linear ε-greedy · LinUCB", "learn from the reward of the arm they pull", ORANGE],
    ["Look first, then decide", "BM25-first · Q-learning cascade", "see BM25's scores or the first results", GREEN]];
  g.forEach(([h, names, b, col], i) => {
    const x = 0.5 + (i % 2) * 4.55, y = 1.3 + Math.floor(i / 2) * 1.85;
    card(s, x, y, 4.4, 1.65, WHITE);
    T(s, h.toUpperCase(), { x: x + 0.2, y: y + 0.15, w: 4.0, h: 0.25, fontSize: 10, bold: true, color: col });
    T(s, names, { x: x + 0.2, y: y + 0.5, w: 4.0, h: 0.5, fontSize: 16, bold: true });
    T(s, b, { x: x + 0.2, y: y + 1.1, w: 4.0, h: 0.4, fontSize: 12, color: MUTED });
  });
}

// ===================================================================== 8 bandits + MDP
{
  const s = content("3 · Algorithms", "LinUCB for one decision, Q-learning for two", "Speaker 2",
    "LinUCB keeps a ridge regression per action. It picks the action with the highest estimate plus a bonus that is large when the current question looks unlike anything seen before, which is optimism under uncertainty. We update the inverse matrix with Sherman-Morrison, so each step is cheap. The extension is a two-step MDP: first try BM25 or dense, look at how confident the result is, the gap between the top two scores, then stop, reformulate with pseudo-relevance feedback, or escalate to hybrid reusing what was already computed. Tabular Q-learning with gamma 1 solves it. This agent sees evidence after retrieval. We also test the simplest form of that idea: run BM25 first, it costs under a millisecond, and decide after reading its scores.");
  card(s, 0.5, 1.3, 4.25, 3.65, WHITE);
  T(s, "LinUCB (Li et al., 2010)", { x: 0.7, y: 1.42, w: 3.9, h: 0.3, fontSize: 14, bold: true });
  T(s, "aₜ = argmaxₐ  θₐᵀx + α·√(xᵀAₐ⁻¹x)", { x: 0.7, y: 1.85, w: 3.9, h: 0.4, fontSize: 15, bold: true, color: BLUE });
  T(s, [{ text: "θₐ = Aₐ⁻¹bₐ: ridge estimate of the reward of action a", options: { bullet: true, breakLine: true } },
    { text: "Bonus is large for unfamiliar questions → explores there", options: { bullet: true, breakLine: true } },
    { text: "Aₐ⁻¹ updated with Sherman–Morrison: O(d²) per step", options: { bullet: true, breakLine: true } },
    { text: "Learns online on the train stream, then frozen and scored on test", options: { bullet: true } }],
  { x: 0.7, y: 2.4, w: 3.9, h: 2.4, fontSize: 11, paraSpaceAfter: 5 });
  T(s, "Extension: 2-step MDP, tabular Q-learning", { x: 5.0, y: 1.3, w: 4.5, h: 0.3, fontSize: 14, bold: true });
  const node = (x, y, w, t, fill, col = WHITE) => {
    card(s, x, y, w, 0.45, fill, fill);
    T(s, t, { x, y, w, h: 0.45, fontSize: 10, bold: true, color: col, align: "center", valign: "middle" });
  };
  node(5.0, 1.75, 1.3, "state s₀: ident, length", NAVY);
  node(6.65, 1.75, 1.35, "BM25 or dense", BLUE);
  node(8.25, 1.75, 1.25, "hybrid → end", GRAY);
  s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.35, y: 1.88, w: 0.25, h: 0.2, fill: { color: GRAY }, line: { color: GRAY } });
  s.addShape(pres.shapes.DOWN_ARROW, { x: 7.2, y: 2.25, w: 0.22, h: 0.3, fill: { color: GRAY }, line: { color: GRAY } });
  node(5.8, 2.6, 3.0, "state s₁: + confidence bin (top-1 margin)", NAVY);
  s.addShape(pres.shapes.DOWN_ARROW, { x: 7.2, y: 3.1, w: 0.22, h: 0.3, fill: { color: GRAY }, line: { color: GRAY } });
  node(5.0, 3.45, 1.4, "stop", WHITE, INK);
  node(6.55, 3.45, 1.4, "reformulate (PRF)", WHITE, INK);
  node(8.1, 3.45, 1.4, "escalate → hybrid", WHITE, INK);
  T(s, "Q(s,a) ← Q(s,a) + α [r + maxₐ′ Q(s′,a′) − Q(s,a)],  γ = 1, α = 0.1, ε = 0.2\nreward only at the end: nDCG@10 − λ · total latency",
    { x: 5.0, y: 4.1, w: 4.5, h: 0.75, fontSize: 10, color: MUTED });
}

// ===================================================================== 9 data
{
  const s = content("4 · Data", "Two public benchmarks and one domain corpus", "Speaker 3",
    "We use SciFact and FiQA from BEIR, which have public relevance labels, and our own domain corpus: 71 pages of the Python standard-library documentation cut into 3,150 passages. Instead of hand-labelling 150 questions as planned, the local LLM wrote 300 questions from a gold passage: half must contain an exact identifier, half must avoid any API names, and questions that break their type are filtered. That is reproducible and twice as large. An automatic LLM check flagged only one question, so we read all 300 ourselves and removed 18: vague ones, ones that say 'this function', and ones whose gold passage is not the obvious answer. 282 remain. On the right: our BM25 matches the published BEIR numbers closely, so the pipeline is correct; our dense model is newer than BEIR's TAS-B and stronger.");
  const hdr = ["Dataset", "Docs", "Train q", "Test q", "Labels"].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } }));
  s.addTable([hdr, ["SciFact (BEIR)", "5,183", "809", "300", "public"], ["FiQA-2018 (BEIR)", "57,638", "1,000*", "648", "public"],
    ["Python docs (ours)", "3,150", "141", "141", "LLM-generated, reviewed"]],
  { x: 0.5, y: 1.3, w: 4.6, colW: [1.35, 0.7, 0.7, 0.6, 1.25], fontFace: FONT, fontSize: 10, color: INK,
    border: { type: "solid", pt: 0.5, color: LINE }, fill: { color: WHITE }, rowH: 0.36, valign: "middle", margin: 0.05 });
  T(s, "* sampled from 5,500", { x: 0.5, y: 2.82, w: 4.6, h: 0.2, fontSize: 8, color: MUTED });
  card(s, 0.5, 3.1, 4.6, 1.85, CARD);
  T(s, "Domain questions", { x: 0.7, y: 3.2, w: 4.2, h: 0.3, fontSize: 13, bold: true });
  T(s, [{ text: "50% must name an exact identifier, e.g. “What does shutil.copytree do when …”", options: { bullet: true, breakLine: true } },
    { text: "50% must avoid API names, e.g. “How can I check if Python was built with threads?”", options: { bullet: true, breakLine: true } },
    { text: "We read all 300 by hand and removed 18 bad ones; 282 remain", options: { bullet: true } }],
  { x: 0.7, y: 3.52, w: 4.25, h: 1.4, fontSize: 10.5, paraSpaceAfter: 3 });
  s.addChart(pres.charts.BAR, [
    { name: "ours", labels: ["SciFact BM25", "SciFact dense", "FiQA BM25", "FiQA dense"], values: [0.684, 0.701, 0.244, 0.375] },
    { name: "BEIR paper (BM25 / TAS-B)", labels: ["SciFact BM25", "SciFact dense", "FiQA BM25", "FiQA dense"], values: [0.665, 0.643, 0.236, 0.300] }],
  { ...chartBase, x: 5.3, y: 1.25, w: 4.2, h: 3.7, barDir: "col", chartColors: [BLUE, GRAY], showLegend: true, legendPos: "b",
    showTitle: true, title: "Sanity check: nDCG@10 vs published", titleFontFace: FONT, titleFontSize: 12, titleColor: INK, valAxisMaxVal: 0.8, valAxisMinVal: 0 });
}

// ===================================================================== 10 protocol
{
  const s = content("4 · Experimental design", "Train on one split, score on another, count every millisecond", "Speaker 3",
    "Learned routers train on the train split and are scored on test only. Primary metric nDCG at 10, plus Recall at 5, MRR, oracle agreement and latency including the router's own cost. We sweep lambda over seven values; tables use 0.05, meaning 100 milliseconds cost 0.05 nDCG. For significance we use a paired bootstrap over questions with 10,000 resamples as the main test, plus Wilcoxon. Bandits are averaged over 10 seeds because their result depends on the seed. And four extra analyses: cross-domain transfer, feature ablation, a breakdown by question type, and learning curves.");
  const stats = [["3", "datasets"], ["7", "λ values swept"], ["10,000", "bootstrap resamples"], ["10", "seeds per bandit"]];
  stats.forEach(([n, l], i) => {
    const x = 0.5 + i * 2.28;
    card(s, x, 1.3, 2.1, 1.15, WHITE);
    T(s, n, { x: x + 0.15, y: 1.38, w: 1.8, h: 0.6, fontSize: 30, bold: true, color: BLUE });
    T(s, l, { x: x + 0.15, y: 1.98, w: 1.8, h: 0.35, fontSize: 11, color: MUTED });
  });
  const cols = [["Metrics", ["nDCG@10 (primary), Recall@5, MRR@10", "Mean and p95 latency incl. routing cost", "Reward at λ = 0.05", "Oracle-action agreement"]],
    ["Statistics", ["Paired bootstrap 95% CI over questions", "Wilcoxon signed-rank test", "Best router vs best fixed, and vs hybrid", "Bandits: mean ± std over 10 seeds"]],
    ["Extra analyses", ["Cross-domain: train on A, test on B", "Feature-group ablation", "Breakdown by question type", "Learning curves (regret)"]]];
  cols.forEach(([h, items], i) => {
    const x = 0.5 + i * 3.05;
    T(s, h, { x, y: 2.7, w: 2.85, h: 0.3, fontSize: 14, bold: true });
    T(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x, y: 3.05, w: 2.85, h: 1.9, fontSize: 11, paraSpaceAfter: 4 });
  });
}

// ===================================================================== 11 headline
{
  const s = content("5 · Results", "Big headroom, little of it captured", "Speaker 4",
    "The headline. Orange is the oracle that knows the best retriever for every question: it is 6 to 12 points of nDCG above the best fixed retriever. That is the prize. Blue is our best router. On SciFact and FiQA it does not beat the best fixed retriever at all. On our Python-docs corpus it closes about 30 percent of the gap, and there the best router is the hand-written rules. So claim one holds, claim two does not.");
  s.addChart(pres.charts.BAR, [
    { name: "best fixed retriever", labels: ["SciFact", "FiQA-2018", "Python docs"], values: [0.738, 0.375, 0.743] },
    { name: "best router", labels: ["SciFact", "FiQA-2018", "Python docs"], values: [0.734, 0.375, 0.778] },
    { name: "oracle (upper bound)", labels: ["SciFact", "FiQA-2018", "Python docs"], values: [0.799, 0.444, 0.863] }],
  { ...chartBase, x: 0.4, y: 1.2, w: 5.9, h: 3.85, barDir: "col", chartColors: [GRAY, BLUE, ORANGE], showLegend: true, legendPos: "b",
    valAxisMaxVal: 1, valAxisMinVal: 0, valAxisTitle: "nDCG@10", showValAxisTitle: true, valAxisTitleFontSize: 10, valAxisTitleColor: MUTED });
  const st = [["+0.06 – 0.12", "nDCG@10 an oracle would gain over the best fixed retriever"], ["0 %", "of that gap closed by any router on SciFact and FiQA"],
    ["≈ 30 %", "closed on Python docs, by hand-written rules"]];
  st.forEach(([n, l], i) => {
    const y = 1.3 + i * 1.25;
    card(s, 6.5, y, 3.0, 1.1, WHITE);
    T(s, n, { x: 6.65, y: y + 0.08, w: 2.75, h: 0.5, fontSize: 24, bold: true, color: i === 0 ? ORANGE : BLUE });
    T(s, l, { x: 6.65, y: y + 0.58, w: 2.75, h: 0.48, fontSize: 10, color: MUTED });
  });
}

// ===================================================================== 12 CI plot
{
  const s = content("5 · Results", "No learned router clearly beats the best fixed retriever", "Speaker 4",
    "Each dot is a router's reward minus always-hybrid's, with a 95 percent bootstrap interval. Blue is ahead of hybrid, grey behind; a filled dot means the interval excludes zero. On SciFact everything is behind hybrid. On FiQA several routers are ahead of hybrid, but dense is the best fixed choice there, and plain epsilon-greedy simply learned 'always dense'. On Python docs rules are +0.038 reward but the interval touches zero. Reward regression's interval just clears zero, but the Wilcoxon test gives p = 0.39 and we compare about ten routers, so we do not call it a win. The latency saving of rules, by contrast, is clearly significant. The LLM router is off the scale at about minus 0.24.");
  s.addImage({ path: FIG("delta_vs_hybrid.png"), x: 0.85, y: 1.17, w: 8.3, h: 3.07 });
  card(s, 0.5, 4.38, 9.0, 0.72, CARD);
  T(s, [{ text: "Reading: ", options: { bold: true } },
    { text: "Python docs: rules +0.038 reward and 6.0 ms faster (only the latency CI excludes 0). Reward regression just clears 0, but Wilcoxon p = 0.39: not a win." }],
  { x: 0.65, y: 4.45, w: 8.7, h: 0.6, fontSize: 11 });
}

// ===================================================================== 13 LLM surprise
{
  const s = content("5 · Results · surprise", "The LLM router loses on cost, not on judgement", "Speaker 4",
    "Our surprise. The LLM router's choices are reasonable: it agrees with the oracle 41 to 61 percent of the time, about as often as the trained models. But one llama call takes 410 to 480 milliseconds, while any retrieval takes 1 to 23. Deciding costs 18 to 36 times more than just running hybrid. On the plot, latency is on a log scale and the LLM sits alone on the right. Lesson: when the actions are cheap, the decision must be cheaper still.");
  s.addImage({ path: FIG("tradeoff_summary.png"), x: 0.5, y: 1.15, w: 9.0, h: 3.06 });
  const st = [["413–477 ms", "LLM router decision time"], ["11–23 ms", "any retrieval action"], ["41–61 %", "oracle agreement: its picks are sensible"]];
  st.forEach(([n, l], i) => {
    const x = 0.5 + i * 2.05;
    card(s, x, 4.3, 1.9, 0.82, i === 0 ? NAVY : WHITE, i === 0 ? NAVY : LINE);
    T(s, n, { x: x + 0.12, y: 4.35, w: 1.7, h: 0.4, fontSize: 17, bold: true, color: i === 0 ? WHITE : BLUE });
    T(s, l, { x: x + 0.12, y: 4.75, w: 1.7, h: 0.33, fontSize: 9, color: i === 0 ? "CADCFC" : MUTED });
  });
  T(s, "Once the router pays for its own call, the attractive design is the worst one at any λ > 0. It also sent 45% of FiQA questions to BM25, where BM25 is weakest.",
    { x: 6.75, y: 4.32, w: 2.75, h: 0.8, fontSize: 10 });
}

// ===================================================================== 14 critique
{
  const s = content("5 · Critique", "Why learning did not help more", "Speaker 5",
    "Our own critique, four reasons. One: ties. On 40 to 58 percent of training questions all three retrievers score exactly the same, either all perfect or all zero. With a latency cost every tie becomes the label BM25, so the Adaptive-RAG-style classifier learns 'almost always BM25' and loses. Predicting the reward instead fixes most of it. Two: even full-information regression, the ceiling for a linear policy on our features, recovers almost none of the oracle gap on BEIR: which retriever wins depends on the documents, not on the question text. We tested the obvious fix, running BM25 first and adding four features about how confident its result list looks; reward changed by at most 0.004. Three: the arms differ by hundredths while a single question swings by 0.4, so with a few hundred examples bandits stay noisy; the seed spread is as large as the gaps. Four: the LLM decision cost we just saw.");
  s.addChart(pres.charts.BAR, [{ name: "questions where all 3 actions tie", labels: ["SciFact", "FiQA", "Python docs"], values: [0.581, 0.395, 0.433] }],
    { ...chartBase, x: 0.4, y: 1.25, w: 3.6, h: 3.8, barDir: "col", chartColors: [ORANGE], showLegend: false, dataLabelFormatCode: "0%",
      valAxisLabelFormatCode: "0%", valAxisMaxVal: 0.8, valAxisMinVal: 0, showTitle: true, title: "Share of train questions that are ties",
      titleFontFace: FONT, titleFontSize: 11, titleColor: INK });
  const pts = [["1 Ties poison hard labels", "Ties become the label “BM25” → classifier says “always BM25”"],
    ["2 The winner is not in the question", "Nor in BM25's scores: BM25-first features change reward by ≤ 0.004"],
    ["3 Bandits need more data", "Seed noise (std up to 0.02) is as large as the gaps between arms"],
    ["4 Decision cost", "One LLM routing call costs 18–36× a whole hybrid retrieval"]];
  pts.forEach(([h, b], i) => {
    const y = 1.25 + i * 0.97;
    card(s, 4.2, y, 5.3, 0.85, WHITE);
    T(s, h, { x: 4.35, y: y + 0.08, w: 5.0, h: 0.3, fontSize: 14, bold: true });
    T(s, b, { x: 4.35, y: y + 0.43, w: 5.0, h: 0.36, fontSize: 12, color: MUTED });
  });
}

// ===================================================================== 15 what worked
{
  const s = content("5 · What worked", "A strong, known signal beats learning: identifiers", "Speaker 5",
    "What did work. On the Python docs, split the test questions by whether they contain an identifier. With an identifier, BM25 is best at 0.874 and dense drops to 0.767. Without one, dense wins, 0.670 against 0.546 for BM25. That is exactly the rule 'identifier means BM25', which is why the reflex agent wins here. Among learned agents, reward regression is the most reliable: it fixes the tie problem of the classifier. And LinUCB trained on FiQA transfers to the Python docs at 0.772, above hybrid, because it learned the same identifier rule.");
  s.addChart(pres.charts.BAR, [
    { name: "BM25", labels: ["with identifier (74 q)", "no identifier (67 q)"], values: [0.874, 0.546] },
    { name: "dense", labels: ["with identifier (74 q)", "no identifier (67 q)"], values: [0.767, 0.670] },
    { name: "hybrid", labels: ["with identifier (74 q)", "no identifier (67 q)"], values: [0.853, 0.621] }],
  { ...chartBase, x: 0.4, y: 1.25, w: 5.2, h: 3.8, barDir: "col", chartColors: [BLUE, ORANGE, GRAY], showLegend: true, legendPos: "b",
    valAxisMaxVal: 1, valAxisMinVal: 0, showTitle: true, title: "Python docs test: nDCG@10 by question type", titleFontFace: FONT, titleFontSize: 11, titleColor: INK });
  const pts = [["Rules", "0.778 nDCG at 5.7 ms vs hybrid 0.743 at 11.6 ms", BLUE], ["Reward regression", "most reliable learned router: fixes the tie problem (+0.04 to +0.09 over the classifier on BEIR)", GREEN],
    ["Transfer", "LinUCB trained on FiQA → Python docs: 0.772, above hybrid", ORANGE]];
  pts.forEach(([h, b, c], i) => {
    const y = 1.3 + i * 1.22;
    card(s, 5.85, y, 3.65, 1.05, WHITE);
    T(s, h, { x: 6.0, y: y + 0.1, w: 3.4, h: 0.3, fontSize: 13, bold: true, color: c });
    T(s, b, { x: 6.0, y: y + 0.45, w: 3.4, h: 0.55, fontSize: 11 });
  });
}

// ===================================================================== 16 better system
{
  const s = content("5 · From critique to a better system", "Learn what is stable, not the per-question choice", "Speaker 5",
    "Our critique said the signal is in the documents, not in the question. So we stopped trying to guess the retriever per question and learned two things that are stable. First, the fusion: RRF only uses ranks; we z-normalise the actual scores of BM25 and dense and mix them with one weight alpha per corpus, chosen on train. Second, a cascade: BM25 costs under a millisecond; if its top document clearly stands out, we stop there, otherwise we embed and fuse. One threshold, chosen on train. Before touching test we checked on train with cross-validation that fancier versions, a per-question alpha or choosing among the lists, add nothing. Then we ran test once. FiQA: plus 0.022 nDCG over the best fixed retriever, the interval excludes zero. Python docs: plus 0.037 over hybrid and 3.4 milliseconds faster. SciFact: the train gain did not carry over, we say so, but the cascade keeps hybrid's quality at 26 percent less latency.");
  s.addChart(pres.charts.BAR, [
    { name: "best fixed retriever", labels: ["SciFact", "FiQA-2018", "Python docs"], values: [0.738, 0.375, 0.743] },
    { name: "our cascade (BM25 → z-fusion)", labels: ["SciFact", "FiQA-2018", "Python docs"], values: [0.736, 0.396, 0.780] }],
  { ...chartBase, x: 0.4, y: 1.2, w: 5.2, h: 3.0, barDir: "col", chartColors: [GRAY, BLUE], showLegend: true, legendPos: "b",
    valAxisMaxVal: 1, valAxisMinVal: 0, showTitle: true, title: "Test nDCG@10 (parameters from train, test run once)",
    titleFontFace: FONT, titleFontSize: 11, titleColor: INK });
  card(s, 0.5, 4.3, 5.0, 0.78, CARD);
  T(s, [{ text: "z-fusion: ", options: { bold: true } }, { text: "α·z(BM25) + (1−α)·z(dense), one α per corpus", options: { breakLine: true } },
    { text: "Cascade: ", options: { bold: true } }, { text: "stop at BM25 if its top-1 stands out (peak > τ), else z-fusion" }],
  { x: 0.65, y: 4.38, w: 4.75, h: 0.65, fontSize: 11 });
  const st = [["+0.022", "FiQA vs best fixed (dense)", "CI [+0.012, +0.032]"], ["+0.037 · −29% ms", "Python docs vs hybrid", "CI [+0.015, +0.061]"],
    ["same · −26% ms", "SciFact vs hybrid", "quality CI includes 0"]];
  st.forEach(([n, l, ci], i) => {
    const y = 1.25 + i * 1.28;
    card(s, 5.85, y, 3.65, 1.13, i < 2 ? NAVY : WHITE, i < 2 ? NAVY : LINE);
    T(s, n, { x: 6.0, y: y + 0.08, w: 3.4, h: 0.48, fontSize: 22, bold: true, color: i < 2 ? WHITE : BLUE });
    T(s, l, { x: 6.0, y: y + 0.57, w: 3.4, h: 0.25, fontSize: 11, color: i < 2 ? "CADCFC" : INK });
    T(s, ci, { x: 6.0, y: y + 0.82, w: 3.4, h: 0.22, fontSize: 9, color: i < 2 ? "A9B0BC" : MUTED });
  });
}

// ===================================================================== 17 cascade curve
{
  const s = content("5 · From critique to a better system", "The cascade is smart, not just cheap", "Speaker 5",
    "A fair question: is the cascade good only because it skips work? We test that. Each blue point is the cascade with its threshold chosen on train for one value of lambda. The grey line stops the same number of questions, but chosen at random. On SciFact and the Python docs the cascade is clearly above random: it stops on the questions where BM25 really is enough. On FiQA BM25 is weak, its confidence carries no signal, and the cascade correctly almost never stops. So this is a learned decision, not luck.");
  s.addImage({ path: FIG("cascade_curve.png"), x: 0.5, y: 1.2, w: 9.0, h: 3.06 });
  card(s, 0.5, 4.38, 9.0, 0.72, CARD);
  T(s, [{ text: "Same share of questions stopped, chosen at random: ", options: { bold: true } },
    { text: "SciFact 0.724 vs cascade 0.736, Python docs 0.767 vs 0.780. On FiQA BM25's confidence has no signal, and the cascade correctly almost never stops." }],
  { x: 0.65, y: 4.45, w: 8.7, h: 0.6, fontSize: 11 });
}

// ===================================================================== 18 deployment modes
{
  const s = content("5 · From critique to a better system", "Two modes: faster than hybrid, or better everywhere", "Speaker 6",
    "Last step. Our latency is mostly the query embedding, and we found that Ollama's HTTP path adds about 10 milliseconds to every call, whatever the model. So we ran the same final system with embedders loaded in-process on the GPU. Fast mode uses granite, a 30-million-parameter model: the same or better quality than the best fixed retriever at 2 to 2.6 times lower latency. Quality mode uses mxbai-large: it beats the best fixed retriever on all three corpora, every interval above zero, at the latency of hybrid. One caveat: the BEIR training sets may be in mxbai's training data, but our own Python corpus is certainly unseen and shows the same gain, plus 0.07. Same protocol as before: parameters from train, test run once.");
  s.addImage({ path: FIG("deploy_pareto.png"), x: 0.75, y: 1.12, w: 8.5, h: 2.98 });
  const st = [["Fast · granite-30m", "2.1–2.6× faster than the best fixed retriever, same or better quality", BLUE],
    ["Quality · mxbai-large", "+0.03 / +0.09 / +0.07 nDCG@10 over the best fixed, every CI > 0, at hybrid's latency", ORANGE]];
  st.forEach(([h, l, c], i) => {
    const x = 0.5 + i * 4.55;
    card(s, x, 4.2, 4.45, 0.9, WHITE);
    T(s, h, { x: x + 0.15, y: 4.27, w: 4.15, h: 0.3, fontSize: 13, bold: true, color: c });
    T(s, l, { x: x + 0.15, y: 4.58, w: 4.15, h: 0.48, fontSize: 11, color: INK });
  });
}

// ===================================================================== 16 reliability
{
  const s = content("6 · Reliability", "NIST AI RMF checklist: where the router fails", "Speaker 6",
    "We used the NIST AI Risk Management Framework, the Measure function, as a checklist. Failure modes: the router loses most on FiQA how-questions and on Python questions without identifiers, where the retrievers disagree most. Domain bias: the classifier's preference for BM25 survives every transfer, 73 to 100 percent BM25, and LinUCB trained on Python docs never picks hybrid on SciFact and loses 0.04 nDCG there. Latency tail: p95 stays under 28 milliseconds for every retrieval router; the tail comes from the embedding call. Faithfulness: judged by llama itself, 90 percent faithful on Python docs, 60 on FiQA, only 25 on SciFact, whose queries are claims rather than questions. Same-family judging is lenient, so treat these as upper bounds.");
  const cards = [["Failure modes", "Largest loss vs oracle: FiQA “how” questions (0.16 nDCG) and Python questions without identifiers (0.16)", "0.16"],
    ["Domain bias", "Classifier keeps picking BM25 on every target (73–100%). LinUCB trained on Python docs never picks hybrid on SciFact (−0.04 nDCG)", "73–100%"],
    ["Latency tail", "p95 ≤ 28 ms for every retrieval router, ≈ 500 ms for the LLM router. The tail is the embedding call", "≤ 28 ms"],
    ["Faithfulness", "LLM judge on 20 answers per set: Python docs 90%, FiQA 60%, SciFact 25% (claims, not questions)", "90 / 60 / 25%"]];
  cards.forEach(([h, b, n], i) => {
    const x = 0.5 + (i % 2) * 4.55, y = 1.25 + Math.floor(i / 2) * 1.85;
    card(s, x, y, 4.4, 1.7, WHITE);
    T(s, h, { x: x + 0.2, y: y + 0.12, w: 2.3, h: 0.3, fontSize: 14, bold: true });
    T(s, n, { x: x + 2.3, y: y + 0.08, w: 1.95, h: 0.4, fontSize: 18, bold: true, color: ORANGE, align: "right" });
    T(s, b, { x: x + 0.2, y: y + 0.55, w: 4.0, h: 1.05, fontSize: 11, color: MUTED });
  });
}

// ===================================================================== 17 demo
{
  const s = content("6 · Live demo", "Run it with any parameters", "Speaker 6",
    "Now the live demo. First the Streamlit app: I type a question, it shows the chosen action, why the router chose it, the latency, the sources and the generated answer, and it can run all three actions side by side. Then the command line, where you can give any parameters: dataset, router, lambda, alpha, epsilon, seed. Please suggest values and we will run them.");
  card(s, 0.5, 1.25, 4.7, 3.75, NAVY, NAVY);
  T(s, "COMMAND LINE", { x: 0.7, y: 1.38, w: 4.0, h: 0.2, fontSize: 9, bold: true, color: "A9B0BC" });
  T(s, [
    { text: "run.bat demo", options: { breakLine: true, color: "F4B183" } },
    { text: "# Streamlit: question → action, reason, sources, answer", options: { breakLine: true, color: "A9B0BC" } },
    { text: " ", options: { breakLine: true } },
    { text: "run.bat run -d fiqa -r linucb --lam 0.1 --alpha 1.0", options: { breakLine: true, color: WHITE } },
    { text: "run.bat run -d pydocs -r q-learning --lam 0.02", options: { breakLine: true, color: WHITE } },
    { text: "run.bat run -d pydocs -r cascade", options: { breakLine: true, color: WHITE } },
    { text: "run.bat deploy --datasets pydocs", options: { breakLine: true, color: WHITE } },
    { text: " ", options: { breakLine: true } },
    { text: "run.bat ask \"How do I make json.dumps", options: { breakLine: true, color: WHITE } },
    { text: "  sort the keys?\" -d pydocs -r cascade --answer", options: { breakLine: true, color: WHITE } },
    { text: " ", options: { breakLine: true } },
    { text: "run.bat test     # 25 unit tests", options: { color: WHITE } }],
  { x: 0.65, y: 1.68, w: 4.45, h: 3.2, fontSize: 10, fontFace: "Consolas" });
  T(s, "What the demo shows", { x: 5.45, y: 1.25, w: 4.3, h: 0.3, fontSize: 14, bold: true });
  T(s, [{ text: "Chosen action and the reason (rule fired, class probabilities, or LinUCB estimates + bonus)", options: { bullet: true, breakLine: true } },
    { text: "Retrieval and embedding latency, live", options: { bullet: true, breakLine: true } },
    { text: "All three actions side by side with nDCG@10 when the question has gold labels", options: { bullet: true, breakLine: true } },
    { text: "Top-5 sources and a cited answer from llama3.1", options: { bullet: true, breakLine: true } },
    { text: "Any router, any λ, α, ε, seed: printed next to the fixed baselines and the oracle", options: { bullet: true } }],
  { x: 5.45, y: 1.62, w: 4.05, h: 3.3, fontSize: 12, paraSpaceAfter: 5 });
}

// ===================================================================== 18 conclusion
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("CONCLUSION", { placeholder: "kicker" });
  s.addText("Routing has a large upside, but the question alone does not reveal it", { placeholder: "title" });
  const items = [["What we learned", ["Per-question routing: big oracle headroom, but the question does not reveal it",
    "Learn what is stable instead: one fusion weight + one BM25 threshold beat the best fixed retriever",
    "Run the embedder in-process: 2–2.6× faster, or a stronger model at hybrid's latency",
    "Charge the router for its own time: the LLM router fails that test"]],
  ["Next steps", ["A cheap reranker: today only bge-reranker-v2-m3 helps, at 100–500 ms",
    "More training questions per domain; contextual Thompson sampling",
    "A second reviewer for domain questions; a judge from a different model family"]]];
  items.forEach(([h, list], i) => {
    const x = 0.6 + i * 4.5;
    T(s, h, { x, y: 2.35, w: 4.2, h: 0.3, fontSize: 14, bold: true, color: i === 0 ? "F4B183" : "CADCFC" });
    T(s, list.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < list.length - 1 } })),
      { x, y: 2.75, w: 4.2, h: 2.4, fontSize: 12, color: WHITE, paraSpaceAfter: 6 });
  });
  s.addNotes("[Speaker 6] To conclude. The upside of per-question routing is real, 6 to 12 points of nDCG, but question features reveal little of it, and no learned router captured a significant part. A one-line reflex rule is the baseline to beat. Hard labels break on ties, so predict rewards. And always charge a router for its own decision time. We also tried letting the agent look at BM25's scores before deciding, and that did not help either. For future work, the router needs a stronger relevance signal, such as a small cross-encoder, and it must pay for it. But learning what is stable, one fusion weight per corpus and one confidence threshold for BM25, gave a system that beats the best fixed retriever on FiQA and on the Python docs, and matches it on SciFact at a quarter less latency. With an in-process embedder we can choose: the same quality at less than half the latency, or better quality than every fixed retriever at the same latency. Thank you; we are happy to take questions, and each topic's owner will answer.");
}

// ===================================================================== 19 questions
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("QUESTIONS", { placeholder: "kicker" });
  s.addText("Thank you. Questions?", { placeholder: "title" });
  T(s, "Code, results and report: GitHub repository (link in the submitted report)", { x: 0.6, y: 4.85, w: 8.8, h: 0.3, fontSize: 10, color: "A9B0BC" });
  s.addNotes("[All] Questions. The owner of each topic answers; keep answers to two or three sentences and offer to show the code.");
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
