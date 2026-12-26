// Upload a recording, follow the job, then draw one row per speaker.

const MAX_SECONDS = 180;
const MAX_BYTES = 100 * 1024 * 1024;
const COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];

const $ = (id) => document.getElementById(id);
const board = $("board"), player = $("player"), playhead = $("playhead");

let duration = MAX_SECONDS;     // seconds shown on the timeline
let segments = [];
let stopAt = null;              // where a clicked segment ends
let audioUrl = null;

const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const exact = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function make(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// ---- What the page shows ----

function show(state, notice = "") {
  board.dataset.state = state;                    // empty, working or done
  $("choose").hidden = state !== "empty";
  $("working").hidden = state !== "working";
  $("after").hidden = playhead.hidden = state !== "done";
  $("notice").hidden = !notice;
  $("notice").textContent = notice;
  if (state !== "done") {
    $("lanes").replaceChildren();
    $("summary").textContent = "";
    drawRuler(MAX_SECONDS);
  }
}

function showProgress(stage, share, detail = "") {
  $("stage").textContent = stage;
  $("bar").value = share;
  $("detail").textContent = detail;
}

function drawRuler(seconds) {
  duration = seconds;
  const step = [1, 2, 5, 10, 15, 30].find((s) => seconds / s <= 8) ?? 30;
  const ticks = [];
  for (let t = 0; t < seconds - step * 0.6; t += step) {
    const tick = make("span", { className: ticks.length % 2 ? "tick minor" : "tick", textContent: clock(t) });
    tick.style.left = `${(100 * t) / seconds}%`;
    ticks.push(tick);
  }
  const end = make("span", { className: "tick", textContent: clock(seconds) });
  end.style.left = "100%";
  $("ruler").replaceChildren(...ticks, end);
}

function drawResult(result) {
  segments = result.segments;
  show("done");
  drawRuler(result.duration);

  const speakers = [...new Set(segments.map((s) => s.speaker))];
  $("summary").textContent = speakers.length ? plural(speakers.length, "speaker") : "";
  if (!speakers.length) $("lanes").append(make("p", { className: "lead", textContent: "No speech was found in this recording." }));

  speakers.forEach((speaker, i) => {
    const mine = segments.filter((s) => s.speaker === speaker);
    const talking = mine.reduce((sum, s) => sum + s.end - s.start, 0);
    const track = make("div", { className: "track" });
    const lane = make("div", { className: "row lane" },
      make("div", {}, make("b", { textContent: speaker }), make("small", { textContent: `${clock(Math.round(talking))} talking` })), track);
    lane.style.setProperty("--colour", COLOURS[i] ?? "#7b8a94");
    for (const s of mine) {
      s.button = make("button", { type: "button", className: "segment", onclick: () => playSegment(s) });
      s.button.setAttribute("aria-label", `Play ${speaker}, ${exact(s.start)} to ${exact(s.end)}`);
      s.button.title = `${speaker}, ${exact(s.start)} to ${exact(s.end)}`;
      s.button.style.left = `${(100 * s.start) / duration}%`;
      s.button.style.width = `${(100 * (s.end - s.start)) / duration}%`;
      track.append(s.button);
    }
    $("lanes").append(lane);
  });

  $("count").textContent = plural(segments.length, "segment");
  $("list").replaceChildren(...segments.map((s) => {
    const swatch = make("span", { className: "swatch" });
    swatch.style.setProperty("--colour", COLOURS[speakers.indexOf(s.speaker)] ?? "#7b8a94");
    return make("tr", {}, make("td", {}, swatch, s.speaker),
      ...[exact(s.start), exact(s.end), `${(s.end - s.start).toFixed(1)} s`].map((t) => make("td", { textContent: t })));
  }));
  $("playnote").textContent = segments.length ? "Click a coloured segment to hear it." : "";
  movePlayhead();
}

// ---- Talking to the API ----

async function ask(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The service cannot be reached. Check that it is still running, then try again.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `The service answered with an error (${response.status}).`);
  return body;
}

async function process(file) {
  player.pause();
  if (file.size > MAX_BYTES) return show("empty", "The file is larger than 100 MB. Choose a smaller one.");
  show("working");
  showProgress("Uploading", 0, file.name);
  try {
    const form = new FormData();
    form.append("file", file, file.name);
    const { job_id } = await ask("/diarize", { method: "POST", body: form });
    let job, misses = 0;
    do {
      await wait(500);
      try {
        job = await ask(`/diarize/${job_id}`);
        misses = 0;
      } catch (problem) {
        if (++misses === 5) throw problem;        // one lost request should not lose the result
        continue;
      }
      showProgress(job.message, job.progress, `${Math.round(job.progress * 100)}% of ${file.name}`);
    } while (!job || job.status === "queued" || job.status === "processing");
    if (job.status === "failed") throw new Error(job.message);

    URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(file);         // plays from the browser; the service keeps nothing
    player.src = audioUrl;
    drawResult(job);
  } catch (problem) {
    show("empty", problem.message);
  }
}

// ---- Playing ----

function playSegment(segment) {
  player.currentTime = segment.start;
  stopAt = segment.end;
  player.play().catch(() => {});
}

function movePlayhead() {
  if (stopAt !== null && player.currentTime >= stopAt) {
    player.pause();
    stopAt = null;
  }
  const track = $("ruler"), now = player.currentTime;
  playhead.style.left = `${track.offsetLeft + (track.offsetWidth * Math.min(now, duration)) / duration}px`;
  for (const s of segments) s.button?.classList.toggle("playing", !player.paused && now >= s.start && now < s.end);
  if (!player.paused) requestAnimationFrame(movePlayhead);
}

player.addEventListener("play", movePlayhead);
player.addEventListener("pause", movePlayhead);
player.addEventListener("seeked", movePlayhead);
player.addEventListener("error", () => {
  if (player.src) $("playnote").textContent = "This browser cannot play this file type, but the timeline is correct. A WAV or MP3 copy will play.";
});
window.addEventListener("resize", movePlayhead);
$("ruler").addEventListener("click", (event) => {
  if (board.dataset.state !== "done") return;
  const box = $("ruler").getBoundingClientRect();
  stopAt = null;
  player.currentTime = ((event.clientX - box.left) / box.width) * duration;
});

// ---- Choosing a recording ----

$("pick").onclick = $("again").onclick = () => $("file").click();
$("file").onchange = (event) => {
  const [file] = event.target.files;
  event.target.value = "";                        // so the same file can be chosen twice
  if (file) process(file);
};
$("sample").onclick = async () => {
  const response = await fetch("/samples/meeting.wav").catch(() => null);
  if (!response?.ok) return show("empty", "The sample recording could not be loaded.");
  process(new File([await response.blob()], "meeting.wav", { type: "audio/wav" }));
};
for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (event) => {
    event.preventDefault();
    board.classList.toggle("over", type === "dragover" && board.dataset.state !== "working");
    const file = type === "drop" && event.dataTransfer.files[0];
    if (file && board.dataset.state !== "working") process(file);
  });
}

show("empty");
