/* ==========================================================================
   Visage — dashboard logic
   No build step: plain fetch() against the Flask API, polled on an
   interval while the camera is running.
   ========================================================================== */

(function () {
  "use strict";

  const EXPRESSIONS = JSON.parse(document.getElementById("expression-config").textContent);
  const EXPRESSION_COLORS = JSON.parse(document.getElementById("expression-colors").textContent);
  const EXPRESSION_KEYS = Object.keys(EXPRESSIONS);

  const POLL_INTERVAL_MS = 700;

  const els = {
    themeToggle: document.getElementById("themeToggle"),
    alertBanner: document.getElementById("alertBanner"),
    viewfinder: document.getElementById("viewfinder"),
    scanLine: document.getElementById("scanLine"),
    videoFeed: document.getElementById("videoFeed"),
    statusPill: document.getElementById("statusPill"),
    statusPillText: document.getElementById("statusPillText"),
    startBtn: document.getElementById("startBtn"),
    stopBtn: document.getElementById("stopBtn"),
    resetBtn: document.getElementById("resetBtn"),
    metricFaces: document.getElementById("metricFaces"),
    metricFingers: document.getElementById("metricFingers"),
    metricReadings: document.getElementById("metricReadings"),
    metricTop: document.getElementById("metricTop"),
    metricDuration: document.getElementById("metricDuration"),
    metricSessionState: document.getElementById("metricSessionState"),
    handsContainer: document.getElementById("handsContainer"),
    handStatus: document.getElementById("handStatus"),
    handFeatureTag: document.getElementById("handFeatureTag"),
    facesContainer: document.getElementById("facesContainer"),
    historyLog: document.getElementById("historyLog"),
    chartCanvas: document.getElementById("emotionChart"),
  };

  let pollTimer = null;
  let chart = null;
  let isRunning = false;
  let sessionStartedAt = null;
  let durationTimer = null;
  let handTrackingAvailable = document.getElementById("handsPanel").dataset.available === "true";
  const handTrackingInstalled = document.getElementById("handsPanel").dataset.installed === "true";

  // ------------------------------------------------------------- theme --
  els.themeToggle.addEventListener("click", function () {
    const html = document.documentElement;
    const next = html.getAttribute("data-bs-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-bs-theme", next);
    localStorage.setItem("visage-theme", next);
    if (chart) {
      chart.options.plugins.legend.labels.color = getComputedColor("--text");
      chart.update();
    }
  });

  function getComputedColor(varName) {
    return getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  }

  // ------------------------------------------------------------- alerts --
  function showAlert(message) {
    els.alertBanner.textContent = message;
    els.alertBanner.classList.remove("d-none");
  }
  function clearAlert() {
    els.alertBanner.classList.add("d-none");
    els.alertBanner.textContent = "";
  }

  // -------------------------------------------------------- status pill --
  function setStatusPill(state, label) {
    els.statusPill.className = "status-pill " + state;
    els.statusPillText.textContent = label;
  }

  // ------------------------------------------------------------- chart --
  function initChart() {
    chart = new Chart(els.chartCanvas.getContext("2d"), {
      type: "doughnut",
      data: {
        labels: EXPRESSION_KEYS.map((k) => EXPRESSIONS[k].label),
        datasets: [{
          data: EXPRESSION_KEYS.map(() => 0),
          backgroundColor: EXPRESSION_KEYS.map((k) => EXPRESSION_COLORS[k]),
          borderWidth: 0,
        }],
      },
      options: {
        responsive: true,
        cutout: "62%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: getComputedColor("--text"), boxWidth: 10, padding: 12, font: { size: 11 } },
          },
          tooltip: { enabled: true },
        },
      },
    });
  }

  function updateChart(counts) {
    chart.data.datasets[0].data = EXPRESSION_KEYS.map((k) => counts[k] || 0);
    chart.update();
  }

  function updateMetrics(faces, counts, hands) {
    const total = Object.values(counts || {}).reduce((sum, count) => sum + (Number(count) || 0), 0);
    const top = Object.entries(counts || {}).sort((a, b) => b[1] - a[1])[0];
    const fingers = (hands || []).reduce((sum, hand) => sum + (Number(hand.finger_count) || 0), 0);
    els.metricFaces.textContent = String((faces || []).length);
    els.metricFingers.textContent = String(fingers);
    els.metricReadings.textContent = total.toLocaleString();
    els.metricTop.textContent = top && top[1] > 0 && EXPRESSIONS[top[0]]
      ? EXPRESSIONS[top[0]].label
      : "—";
  }

  function renderHands(hands, running, trackingError) {
    els.handsContainer.replaceChildren();
    if (!handTrackingInstalled) {
      els.handStatus.textContent = "Install MediaPipe to enable hand tracking.";
      return;
    }
    if (!running) {
      els.handStatus.textContent = "Camera is off. Start the camera to count fingers.";
      return;
    }
    if (!handTrackingAvailable) {
      els.handStatus.textContent = trackingError || "Hand model is loading.";
      return;
    }
    if (!hands || hands.length === 0) {
      els.handStatus.textContent = "No hands detected. Hold one or both hands in view.";
      return;
    }

    els.handStatus.textContent = hands.length + (hands.length === 1 ? " hand detected" : " hands detected");
    hands.forEach(function (hand, index) {
      const count = Math.max(0, Math.min(5, Number(hand.finger_count) || 0));
      const card = document.createElement("div");
      card.className = "hand-card";
      const label = document.createElement("span");
      label.className = "hand-card-label";
      label.textContent = hand.label || "Hand " + (index + 1);
      const value = document.createElement("span");
      value.className = "hand-count";
      value.append(document.createTextNode(String(count) + " "));
      const unit = document.createElement("small");
      unit.textContent = count === 1 ? "finger" : "fingers";
      value.append(unit);
      const track = document.createElement("span");
      track.className = "hand-count-track";
      track.setAttribute("aria-label", count + " of 5 fingers extended");
      const fill = document.createElement("span");
      fill.className = "hand-count-fill";
      fill.style.width = (count * 20) + "%";
      track.append(fill);
      card.append(label, value, track);
      els.handsContainer.append(card);
    });
  }

  function updateDuration() {
    if (!sessionStartedAt) return;
    const seconds = Math.floor((Date.now() - sessionStartedAt) / 1000);
    const minutes = Math.floor(seconds / 60);
    els.metricDuration.textContent = String(Math.floor(minutes / 60)).padStart(2, "0") + ":" +
      String(minutes % 60).padStart(2, "0") + ":" + String(seconds % 60).padStart(2, "0");
  }

  // --------------------------------------------------------- face cards --
  function renderFaces(faces) {
    if (!faces || faces.length === 0) {
      els.facesContainer.innerHTML = isRunning
        ? '<p class="empty-state">Step into frame to begin reading.</p>'
        : '<p class="empty-state">Camera is off.</p>';
      return;
    }

    els.facesContainer.innerHTML = faces.map(function (face) {
      return (
        '<div class="face-card" style="--card-color:' + face.color + '">' +
          '<div class="face-card-top">' +
            '<span class="face-card-id">FACE ' + face.id + "</span>" +
          "</div>" +
          '<div class="face-card-reading">' +
            '<span class="face-card-emoji">' + face.emoji + "</span>" +
            '<span class="face-card-label">' + face.label + "</span>" +
            '<span class="face-card-confidence">' + face.confidence.toFixed(0) + "%</span>" +
          "</div>" +
          '<div class="confidence-track"><div class="confidence-fill" style="width:' + face.confidence + '%"></div></div>' +
          '<p class="face-card-message">' + face.message + "</p>" +
        "</div>"
      );
    }).join("");
  }

  // ------------------------------------------------------------ history --
  function renderHistory(history) {
    if (!history || history.length === 0) {
      els.historyLog.innerHTML = '<p class="empty-state">No activity yet.</p>';
      return;
    }
    els.historyLog.innerHTML = history.map(function (entry) {
      return (
        '<div class="history-row">' +
          '<span class="history-time">' + entry.timestamp + "</span>" +
          '<span class="history-emoji">' + entry.emoji + "</span>" +
          '<span class="history-label">' + entry.label + '<span class="history-face"> · Face ' + entry.id + "</span></span>" +
          '<span class="history-confidence">' + entry.confidence.toFixed(0) + "%</span>" +
        "</div>"
      );
    }).join("");
  }

  // -------------------------------------------------------------- camera --
  function setControlsRunning(running, starting) {
    els.startBtn.disabled = running || starting;
    els.stopBtn.disabled = !running;
    els.startBtn.textContent = starting ? "" : undefined; // placeholder, real text set below
  }

  async function startCamera() {
    clearAlert();
    els.startBtn.disabled = true;
    els.startBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><polygon points="6,4 20,12 6,20"/></svg> Starting\u2026';
    setStatusPill("starting", "Starting");

    try {
      const res = await fetch("/api/start", { method: "POST" });
      const data = await res.json();
      if (!data.ok) {
        throw new Error(data.error || "Could not start the camera.");
      }
      isRunning = true;
      sessionStartedAt = Date.now();
      els.metricDuration.textContent = "00:00:00";
      els.metricSessionState.textContent = "Session in progress";
      clearInterval(durationTimer);
      durationTimer = setInterval(updateDuration, 1000);
      els.videoFeed.src = "/video_feed?t=" + Date.now();
      els.stopBtn.disabled = false;
      startPolling();
    } catch (err) {
      showAlert(err.message || "Could not start the camera.");
      setStatusPill("off", "Off");
      els.startBtn.disabled = false;
      resetStartButtonLabel();
    }
  }

  async function stopCamera() {
    els.stopBtn.disabled = true;
    try {
      await fetch("/api/stop", { method: "POST" });
    } catch (err) {
      // Even if the request fails we still tear down the client-side view.
    }
    isRunning = false;
    clearInterval(durationTimer);
    durationTimer = null;
    els.metricSessionState.textContent = "Session ended";
    stopPolling();
    els.videoFeed.classList.remove("live");
    els.videoFeed.removeAttribute("src");
    setStatusPill("off", "Off");
    els.startBtn.disabled = false;
    resetStartButtonLabel();
    renderFaces([]);
    renderHands([], false);
    els.metricFaces.textContent = "0";
    els.metricFingers.textContent = "0";
  }

  async function resetStats() {
    try {
      await fetch("/api/reset", { method: "POST" });
    } catch (err) {
      showAlert("Could not reach the server to reset.");
      return;
    }
    if (chart) updateChart({});
    renderHistory([]);
    updateMetrics([], {}, []);
  }

  function resetStartButtonLabel() {
    els.startBtn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><polygon points="6,4 20,12 6,20"/></svg> Start camera';
  }

  els.videoFeed.addEventListener("load", function () {
    if (!isRunning) return;
    els.videoFeed.classList.add("live");
    setStatusPill("live", "Live");
    els.scanLine.classList.remove("sweep");
    void els.scanLine.offsetWidth; // restart the CSS animation
    els.scanLine.classList.add("sweep");
  });

  els.videoFeed.addEventListener("error", function () {
    if (!isRunning) return;
    els.videoFeed.classList.remove("live");
    setStatusPill("starting", "Reconnecting");
    setTimeout(function () {
      if (isRunning) els.videoFeed.src = "/video_feed?t=" + Date.now();
    }, 1200);
  });

  // ------------------------------------------------------------- polling --
  function startPolling() {
    stopPolling();
    pollOnce();
    pollTimer = setInterval(pollOnce, POLL_INTERVAL_MS);
  }
  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function pollOnce() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (!data.running) {
        return;
      }
      renderFaces(data.faces);
      updateChart(data.emotion_counts);
      renderHistory(data.history);
      updateMetrics(data.faces, data.emotion_counts, data.hands);
      handTrackingAvailable = Boolean(data.hand_tracking_available);
      els.handFeatureTag.textContent = handTrackingAvailable
        ? "ACTIVE"
        : (handTrackingInstalled ? (data.hand_tracking_error ? "UNAVAILABLE" : "LOADING") : "SETUP NEEDED");
      renderHands(data.hands, true, data.hand_tracking_error);
      if (data.error) {
        showAlert(data.error);
      } else {
        clearAlert();
      }
    } catch (err) {
      // A single missed poll isn't worth alarming the user about; the next
      // interval tick will try again.
    }
  }

  // --------------------------------------------------------------- init --
  els.startBtn.addEventListener("click", startCamera);
  els.stopBtn.addEventListener("click", stopCamera);
  els.resetBtn.addEventListener("click", resetStats);

  initChart();
  renderFaces([]);
})();
