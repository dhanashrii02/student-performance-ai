(() => {
  "use strict";

  const PRESETS = {
    achiever: {
      student_name: "Ishita Kulkarni",
      attendance_rate: 96,
      study_hours_per_week: 22,
      previous_score: 90,
      assignment_completion: 97,
      lms_engagement_score: 93,
      sleep_hours: 7.6,
      class_participation: 9,
      stress_level: 3,
      extracurricular_hours: 6,
      learning_mode: "Consistent Daily",
      study_environment: "Quiet Dedicated",
      tutoring_support: "1-on-1 Mentor",
    },
    balanced: {
      student_name: "Aarav Sharma",
      attendance_rate: 88,
      study_hours_per_week: 15,
      previous_score: 76,
      assignment_completion: 85,
      lms_engagement_score: 78,
      sleep_hours: 7.4,
      class_participation: 7,
      stress_level: 4,
      extracurricular_hours: 5,
      learning_mode: "Consistent Daily",
      study_environment: "Quiet Dedicated",
      tutoring_support: "Peer Group",
    },
    crammer: {
      student_name: "Kabir Mehta",
      attendance_rate: 73,
      study_hours_per_week: 9,
      previous_score: 65,
      assignment_completion: 71,
      lms_engagement_score: 60,
      sleep_hours: 5.8,
      class_participation: 5,
      stress_level: 7,
      extracurricular_hours: 11,
      learning_mode: "Last-Minute Cramming",
      study_environment: "Moderate / Shared",
      tutoring_support: "None",
    },
    at_risk: {
      student_name: "Rohan Patel",
      attendance_rate: 58,
      study_hours_per_week: 4.5,
      previous_score: 48,
      assignment_completion: 52,
      lms_engagement_score: 41,
      sleep_hours: 4.9,
      class_participation: 3,
      stress_level: 9,
      extracurricular_hours: 16,
      learning_mode: "Last-Minute Cramming",
      study_environment: "Noisy / Distracted",
      tutoring_support: "None",
    },
  };

  const SLIDER_UNITS = {
    attendance_rate: "%",
    previous_score: "%",
    assignment_completion: "%",
    lms_engagement_score: "%",
    study_hours_per_week: " hrs",
    sleep_hours: " hrs",
    class_participation: " / 10",
    stress_level: " / 10",
    extracurricular_hours: " hrs/wk",
  };

  const NUMERIC_KEYS = Object.keys(SLIDER_UNITS);
  const CATEGORICAL_KEYS = ["learning_mode", "study_environment", "tutoring_support"];

  let simBaseline = null;
  let simTimer = null;
  let lastBatchStudents = [];

  // Helpers
  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const toast = $("toast");
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => toast.classList.remove("show"), 2600);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function riskColor(key) {
    if (key === "thriving") return "var(--emerald)";
    if (key === "on_track") return "var(--sky)";
    if (key === "needs_attention") return "var(--amber)";
    return "var(--rose)";
  }

  // Theme Toggle
  function initTheme() {
    const saved = localStorage.getItem("edupulse_theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    document.querySelectorAll(".theme-toggle-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const curr = document.documentElement.getAttribute("data-theme");
        const next = curr === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        localStorage.setItem("edupulse_theme", next);
      });
    });
  }

  // Navigation & Mobile Drawer
  function switchTab(tabName) {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    $("sidebar").classList.remove("open");
    $("sidebarBackdrop").classList.remove("open");
  }

  function initNavigation() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $("mobileMenuBtn").addEventListener("click", () => {
      $("sidebar").classList.add("open");
      $("sidebarBackdrop").classList.add("open");
    });
    $("sidebarBackdrop").addEventListener("click", () => {
      $("sidebar").classList.remove("open");
      $("sidebarBackdrop").classList.remove("open");
    });
  }

  // Form Data Extraction & Slider Sync
  function syncSliderBadges() {
    NUMERIC_KEYS.forEach((key) => {
      const input = $(key);
      const pill = $(`val-${key}`);
      if (input && pill) {
        pill.textContent = `${input.value}${SLIDER_UNITS[key]}`;
      }
    });
  }

  function getPredictorPayload() {
    const payload = {
      student_name: $("student_name").value.trim() || "Unnamed Student",
    };
    NUMERIC_KEYS.forEach((key) => {
      payload[key] = parseFloat($(key).value);
    });
    CATEGORICAL_KEYS.forEach((key) => {
      payload[key] = $(key).value;
    });
    return payload;
  }

  function applyProfileToForm(profile) {
    if (profile.student_name) {
      $("student_name").value = profile.student_name;
    }
    NUMERIC_KEYS.forEach((key) => {
      if (profile[key] !== undefined && $(key)) {
        $(key).value = profile[key];
      }
    });
    CATEGORICAL_KEYS.forEach((key) => {
      if (profile[key] !== undefined && $(key)) {
        $(key).value = profile[key];
      }
    });
    syncSliderBadges();
  }

  // Render Predictor Output
  function renderPrediction(data) {
    const score = Number(data.predicted_score);
    const risk = data.risk_tier;

    $("resultStudentTitle").textContent = data.student_name || "Student Forecast";
    $("resultSummary").textContent = risk.summary;

    const riskPill = $("riskPill");
    riskPill.textContent = risk.label;
    riskPill.className = `risk-pill risk-${risk.key}`;

    // Gauge Animation (circumference = 2 * pi * 66 = 414.69)
    const circumference = 414.69;
    const offset = circumference - (Math.max(0, Math.min(100, score)) / 100) * circumference;
    const gaugeCircle = $("gaugeCircle");
    gaugeCircle.style.strokeDashoffset = offset.toFixed(2);
    gaugeCircle.style.stroke = riskColor(risk.key);

    $("predictedScore").textContent = score.toFixed(1);
    $("letterGrade").textContent = data.letter_grade;
    $("gradeDesc").textContent = data.grade_label;
    $("confidenceBand").textContent = `${data.confidence_low}–${data.confidence_high}`;
    $("passProbability").textContent = `${data.pass_probability}%`;

    const delta = Number(data.delta_vs_cohort);
    const deltaEl = $("cohortDelta");
    deltaEl.textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts`;
    deltaEl.className = `kpi-value mono ${delta >= 0 ? "text-emerald" : "text-rose"}`;
    $("cohortMeanSub").textContent = `Cohort avg ${data.cohort_mean}`;

    // Local XAI Attributions
    const attrList = $("attributionList");
    const attrs = (data.attributions || []).slice(0, 8);
    if (!attrs.length) {
      attrList.innerHTML = `<div class="placeholder-box">No attribution data available.</div>`;
    } else {
      const maxAbs = Math.max(2.5, ...attrs.map((a) => Math.abs(a.impact)));
      attrList.innerHTML = attrs
        .map((item) => {
          const pct = Math.min(50, (Math.abs(item.impact) / maxAbs) * 50);
          const pos = item.impact >= 0;
          const sign = pos ? "+" : "";
          return `
            <div class="attr-row">
              <div class="attr-name">
                <strong>${escapeHtml(item.label)}</strong>
                <span>Value: ${escapeHtml(item.value)} (avg ${escapeHtml(item.baseline)})</span>
              </div>
              <div class="attr-bar-track">
                <div class="attr-center-line"></div>
                <div class="attr-bar-fill ${pos ? "attr-pos" : "attr-neg"}" style="width: ${pct.toFixed(1)}%"></div>
              </div>
              <div class="attr-impact ${pos ? "text-emerald" : "text-rose"}">
                ${sign}${item.impact.toFixed(1)}
              </div>
            </div>
          `;
        })
        .join("");
    }

    // Recommendations
    const recList = $("recommendationsList");
    const recs = data.recommendations || [];
    recList.innerHTML = recs
      .map(
        (rec) => `
          <div class="rec-card">
            <div>
              <div class="rec-priority">${escapeHtml(rec.priority)}</div>
              <div class="rec-title">${escapeHtml(rec.action)}</div>
              <div class="rec-detail">${escapeHtml(rec.detail)}</div>
            </div>
            ${
              rec.estimated_gain > 0
                ? `<span class="rec-gain">+${Number(rec.estimated_gain).toFixed(1)} pts</span>`
                : `<span class="badge-soft">Optimal</span>`
            }
          </div>
        `
      )
      .join("");
  }

  async function runPrediction(saveHistory = true) {
    const btn = $("predictBtn");
    btn.disabled = true;
    try {
      const payload = getPredictorPayload();
      payload.save_history = saveHistory;
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      renderPrediction(data);
      if (saveHistory) {
        await loadHistory();
        showToast(`Saved forecast for ${data.student_name}: ${data.predicted_score}/100`);
      }
      if (!simBaseline) {
        syncSimulatorFromPredictor(data);
      }
    } catch (err) {
      showToast(err.message);
    } finally {
      btn.disabled = false;
    }
  }

  // What-If Simulator
  function syncSimBadges() {
    document.querySelectorAll("[data-sim]").forEach((el) => {
      const key = el.dataset.sim;
      const pill = $(`sim-val-${key}`);
      if (pill) {
        pill.textContent = `${el.value}${SLIDER_UNITS[key] || ""}`;
      }
    });
  }

  function syncSimulatorFromPredictor(baselineResult = null) {
    const current = getPredictorPayload();
    document.querySelectorAll("[data-sim]").forEach((el) => {
      const key = el.dataset.sim;
      if (current[key] !== undefined) el.value = current[key];
    });
    syncSimBadges();

    if (baselineResult) {
      simBaseline = {
        ...current,
        predicted_score: baselineResult.predicted_score,
        letter_grade: baselineResult.letter_grade,
        pass_probability: baselineResult.pass_probability,
        risk_tier: baselineResult.risk_tier,
      };
      updateSimulatorUI(baselineResult);
    } else {
      runSimulation(true);
    }
  }

  function updateSimulatorUI(simResult) {
    if (!simBaseline) return;
    const baseScore = Number(simBaseline.predicted_score);
    const newScore = Number(simResult.predicted_score);
    const delta = newScore - baseScore;

    $("simBaselineScore").textContent = baseScore.toFixed(1);
    $("simBaselineGrade").textContent = `Grade ${simBaseline.letter_grade}`;
    $("simNewScore").textContent = newScore.toFixed(1);
    $("simNewGrade").textContent = `Grade ${simResult.letter_grade}`;

    const deltaPill = $("simDeltaPill");
    deltaPill.textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts`;
    deltaPill.className = `sim-delta-pill ${delta > 0.05 ? "text-emerald" : delta < -0.05 ? "text-rose" : ""}`;

    const riskPill = $("simRiskPill");
    riskPill.textContent = simResult.risk_tier.label;
    riskPill.className = `risk-pill risk-${simResult.risk_tier.key}`;
    $("simPassProb").textContent = `Pass Prob: ${simResult.pass_probability}%`;
  }

  async function runSimulation(setAsBaseline = false) {
    const payload = { ...(simBaseline || getPredictorPayload()) };
    document.querySelectorAll("[data-sim]").forEach((el) => {
      const key = el.dataset.sim;
      payload[key] = el.tagName === "SELECT" ? el.value : parseFloat(el.value);
    });

    try {
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) return;
      if (setAsBaseline) {
        simBaseline = {
          ...payload,
          predicted_score: data.predicted_score,
          letter_grade: data.letter_grade,
          pass_probability: data.pass_probability,
          risk_tier: data.risk_tier,
        };
      }
      updateSimulatorUI(data);
    } catch (_) {
      // Ignore transient network errors during rapid slider drags
    }
  }

  // History
  async function loadHistory() {
    try {
      const res = await fetch("/api/history");
      const data = await res.json();
      const list = $("historyList");
      const items = data.items || [];
      if (!items.length) {
        list.innerHTML = `<div class="history-empty">No saved predictions yet.</div>`;
        return;
      }
      list.innerHTML = items
        .map(
          (item) => `
            <div class="history-item" data-id="${item.id}" title="Click to reload into predictor">
              <div class="history-meta">
                <div class="history-name">${escapeHtml(item.student_name)}</div>
                <div class="history-sub">${escapeHtml(item.risk_label)} · ${escapeHtml(item.letter_grade)}</div>
              </div>
              <span class="history-score risk-${escapeHtml(item.risk_key)}">${Number(item.predicted_score).toFixed(1)}</span>
            </div>
          `
        )
        .join("");

      list.querySelectorAll(".history-item").forEach((el) => {
        el.addEventListener("click", () => {
          const found = items.find((i) => String(i.id) === el.dataset.id);
          if (found) {
            applyProfileToForm({ student_name: found.student_name, ...found.inputs });
            switchTab("predictor");
            runPrediction(false);
            showToast(`Loaded ${found.student_name}`);
          }
        });
      });
    } catch (_) {}
  }

  // Batch Cohort CSV
  function renderBatchResults(data) {
    $("batchResultsContainer").classList.remove("hidden");
    $("batchTotal").textContent = data.summary.total_students;
    $("batchAvg").textContent = data.summary.average_score.toFixed(1);
    $("batchPassRate").textContent = `${data.summary.pass_rate}%`;
    $("batchAtRisk").textContent = data.summary.at_risk_count;

    const sorted = [...data.students].sort((a, b) => a.predicted_score - b.predicted_score);
    lastBatchStudents = sorted;

    $("batchTableBody").innerHTML = sorted
      .map(
        (s) => `
          <tr>
            <td><strong>${escapeHtml(s.student_name)}</strong></td>
            <td class="mono">${s.attendance_rate}%</td>
            <td class="mono">${s.study_hours_per_week}h</td>
            <td class="mono">${s.previous_score}%</td>
            <td class="mono">${s.sleep_hours}h</td>
            <td class="mono"><strong>${s.predicted_score.toFixed(1)}</strong></td>
            <td class="mono">${escapeHtml(s.letter_grade)}</td>
            <td><span class="risk-pill risk-${escapeHtml(s.risk_key)}">${escapeHtml(s.risk_label)}</span></td>
          </tr>
        `
      )
      .join("");
  }

  async function uploadBatchFile(file) {
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch("/api/batch-predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Batch prediction failed");
      renderBatchResults(data);
      showToast(`Analyzed ${data.summary.total_students} students`);
    } catch (err) {
      showToast(err.message);
    }
  }

  function exportBatchCsv() {
    if (!lastBatchStudents.length) return;
    const headers = [
      "student_name",
      "attendance_rate",
      "study_hours_per_week",
      "previous_score",
      "sleep_hours",
      "predicted_score",
      "letter_grade",
      "risk_label",
    ];
    const lines = [
      headers.join(","),
      ...lastBatchStudents.map((row) =>
        headers.map((h) => `"${String(row[h]).replace(/"/g, '""')}"`).join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "edupulse_cohort_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  // Model Insights
  async function loadModelInsights() {
    try {
      const res = await fetch("/api/model-info");
      const meta = await res.json();

      $("sidebarModelName").textContent = meta.best_model;
      $("sidebarModelR2").textContent = `R² ${meta.metrics.r2} · MAE ${meta.metrics.mae}`;

      $("insightBestModel").textContent = meta.best_model;
      $("insightR2").textContent = meta.metrics.r2;
      $("insightMae").textContent = `±${meta.metrics.mae} pts`;
      $("insightRows").textContent = meta.dataset_rows.toLocaleString();

      $("leaderboardBody").innerHTML = meta.leaderboard
        .map(
          (m, idx) => `
            <tr>
              <td>
                <strong>${escapeHtml(m.name)}</strong>
                ${idx === 0 ? `<span class="badge-soft badge-emerald" style="margin-left:6px;">Active</span>` : ""}
              </td>
              <td class="mono">${m.r2.toFixed(4)}</td>
              <td class="mono">${m.cv_r2.toFixed(4)}</td>
              <td class="mono">${m.mae.toFixed(2)}</td>
              <td class="mono">${m.rmse.toFixed(2)}</td>
            </tr>
          `
        )
        .join("");

      const maxImp = Math.max(1, ...meta.feature_importances.map((f) => f.importance));
      $("globalImportanceList").innerHTML = meta.feature_importances
        .slice(0, 8)
        .map(
          (f) => `
            <div class="imp-row">
              <div class="imp-top">
                <span>${escapeHtml(f.label)}</span>
                <strong class="mono">${f.importance.toFixed(1)}%</strong>
              </div>
              <div class="imp-track">
                <div class="imp-fill" style="width: ${((f.importance / maxImp) * 100).toFixed(1)}%"></div>
              </div>
            </div>
          `
        )
        .join("");
    } catch (_) {}
  }

  // Initialization
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initNavigation();
    syncSliderBadges();

    // Slider input listeners
    NUMERIC_KEYS.forEach((key) => {
      $(key).addEventListener("input", syncSliderBadges);
    });

    // Presets
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = PRESETS[btn.dataset.preset];
        if (preset) {
          applyProfileToForm(preset);
          runPrediction(false);
          showToast(`Loaded "${btn.textContent}" preset`);
        }
      });
    });

    // Predictor Submit
    $("predictForm").addEventListener("submit", (e) => {
      e.preventDefault();
      runPrediction(true);
    });

    // Send to Simulator
    $("sendToSimBtn").addEventListener("click", () => {
      syncSimulatorFromPredictor(null);
      switchTab("simulator");
    });

    // Print Report
    $("printReportBtn").addEventListener("click", () => window.print());

    // Simulator listeners
    document.querySelectorAll("[data-sim]").forEach((el) => {
      const eventName = el.tagName === "SELECT" ? "change" : "input";
      el.addEventListener(eventName, () => {
        syncSimBadges();
        clearTimeout(simTimer);
        simTimer = setTimeout(() => runSimulation(false), 90);
      });
    });

    $("resetSimBtn").addEventListener("click", () => {
      syncSimulatorFromPredictor(null);
      showToast("Simulator reset to Predictor baseline");
    });

    // History clear
    $("clearHistoryBtn").addEventListener("click", async () => {
      await fetch("/api/history/clear", { method: "POST" });
      await loadHistory();
      showToast("Prediction history cleared");
    });

    // Batch CSV handlers
    const uploadZone = $("uploadZone");
    const fileInput = $("csvFileInput");
    $("browseCsvBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    uploadZone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      if (fileInput.files[0]) uploadBatchFile(fileInput.files[0]);
    });
    uploadZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      uploadZone.classList.add("drag-over");
    });
    uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
    uploadZone.addEventListener("drop", (e) => {
      e.preventDefault();
      uploadZone.classList.remove("drag-over");
      if (e.dataTransfer.files[0]) uploadBatchFile(e.dataTransfer.files[0]);
    });

    $("runSampleCohortBtn").addEventListener("click", async () => {
      const res = await fetch("/api/sample-csv");
      const csvText = await res.text();
      const file = new File([csvText], "sample_student_cohort.csv", { type: "text/csv" });
      uploadBatchFile(file);
    });

    $("exportBatchCsvBtn").addEventListener("click", exportBatchCsv);

    // Boot data
    loadModelInsights();
    loadHistory();
    runPrediction(false);
  });
})();
