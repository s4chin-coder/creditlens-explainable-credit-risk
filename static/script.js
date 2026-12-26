(() => {
  // ---------- DOM refs ----------
  const form = document.getElementById("riskForm");
  const formResetBtn = document.getElementById("formResetBtn");
  const submitBtn = document.getElementById("submitBtn");
  const errorNote = document.getElementById("errorNote");

  const ageInput = document.getElementById("person_age");
  const incomeInput = document.getElementById("person_income");
  const empInput = document.getElementById("person_emp_length");
  const empMissingCheck = document.getElementById("person_emp_missing");
  const homeSelect = document.getElementById("person_home_ownership");
  const amountInput = document.getElementById("loan_amnt");
  const intentSelect = document.getElementById("loan_intent");
  const defaultHidden = document.getElementById("cb_person_default_on_file");
  const credHistInput = document.getElementById("cb_person_cred_hist_length");
  const strategyHidden = document.getElementById("threshold_strategy");

  const defToggleN = document.getElementById("defToggleN");
  const defToggleY = document.getElementById("defToggleY");
  const polCost = document.getElementById("polCost");
  const polF1 = document.getElementById("polF1");
  const polRef = document.getElementById("polRef");

  const ratioPreview = document.getElementById("loan_to_income_preview");
  const ltiBarFill = document.getElementById("ltiBarFill");
  const ratioHint = document.getElementById("ratioHint");

  const apiStatus = document.getElementById("apiStatus");
  const apiDot = document.getElementById("apiDot");
  const apiStatusText = document.getElementById("apiStatusText");

  // Context Bar
  const ovRoc = document.getElementById("ovRoc");
  const ovPr = document.getElementById("ovPr");
  const ovRows = document.getElementById("ovRows");
  const ovModel = document.getElementById("ovModel");
  const footModelMeta = document.getElementById("footModelMeta");

  // Modals & Lists
  const demoModal = document.getElementById("demoModal");
  const closeDemosBtn = document.getElementById("closeDemosBtn");
  const switchScenariosBtn = document.getElementById("switchScenariosBtn");
  const emptyScenarioList = document.getElementById("emptyScenarioList");
  const modalScenarioList = document.getElementById("modalScenarioList");

  const lightboxModal = document.getElementById("lightboxModal");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxCap = document.getElementById("lightboxCap");
  const lightboxImg = document.getElementById("lightboxImg");
  const closeLightboxBtn = document.getElementById("closeLightboxBtn");
  const toastContainer = document.getElementById("toastContainer");

  // Tabs
  const tabDecision = document.getElementById("tabDecision");
  const tabWhatIf = document.getElementById("tabWhatIf");
  const tabFairness = document.getElementById("tabFairness");
  const tabInsights = document.getElementById("tabInsights");
  const paneDecision = document.getElementById("paneDecision");
  const paneWhatIf = document.getElementById("paneWhatIf");
  const paneFairness = document.getElementById("paneFairness");
  const paneInsights = document.getElementById("paneInsights");
  const wiDirtyDot = document.getElementById("wiDirtyDot");
  const wiGoDecisionBtn = document.getElementById("wiGoDecisionBtn");

  // Assessment & SHAP
  const decisionEmpty = document.getElementById("decisionEmpty");
  const predictSkeleton = document.getElementById("predictSkeleton");
  const verdict = document.getElementById("verdict");
  const demoBanner = document.getElementById("demoBanner");
  const demoBannerTitle = document.getElementById("demoBannerTitle");
  const demoSaveBtn = document.getElementById("demoSaveBtn");

  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeThreshold = document.getElementById("gaugeThreshold");
  const probNumber = document.getElementById("probNumber");
  const stampBadge = document.getElementById("stampBadge");
  const tierPill = document.getElementById("tierPill");
  const factThreshold = document.getElementById("factThreshold");
  const factPolicy = document.getElementById("factPolicy");
  const factLti = document.getElementById("factLti");
  const factSaved = document.getElementById("factSaved");

  const copyJsonBtn = document.getElementById("copyJsonBtn");
  const printMemoBtn = document.getElementById("printMemoBtn");
  const openWhatIfBtn = document.getElementById("openWhatIfBtn");

  const shapBase = document.getElementById("shapBase");
  const shapOutput = document.getElementById("shapOutput");
  const shapCalProb = document.getElementById("shapCalProb");
  const shapChart = document.getElementById("shapChart");
  const shapSummary = document.getElementById("shapSummary");
  const shapNote = document.getElementById("shapNote");

  // What-If
  const whatIfEmpty = document.getElementById("whatIfEmpty");
  const whatIfPanel = document.getElementById("whatIfPanel");
  const wiPolicyLabel = document.getElementById("wiPolicyLabel");
  const wiUpdating = document.getElementById("wiUpdating");
  const wiSaveStatus = document.getElementById("wiSaveStatus");
  const wiSaveBtn = document.getElementById("wiSaveBtn");
  const wiResetBtn = document.getElementById("wiResetBtn");
  const wiError = document.getElementById("wiError");

  const wiBaseProb = document.getElementById("wiBaseProb");
  const wiBaseDecision = document.getElementById("wiBaseDecision");
  const wiCurrProb = document.getElementById("wiCurrProb");
  const wiCurrDecision = document.getElementById("wiCurrDecision");
  const wiDelta = document.getElementById("wiDelta");
  const wiFlip = document.getElementById("wiFlip");
  const wiThrNote = document.getElementById("wiThrNote");
  const wiRatio = document.getElementById("wiRatio");
  const wiEmpStatus = document.getElementById("wiEmpStatus");

  const wiLoanNum = document.getElementById("wi_loan_amnt");
  const wiLoanRange = document.getElementById("wi_loan_amnt_range");
  const wiIncomeNum = document.getElementById("wi_person_income");
  const wiIncomeRange = document.getElementById("wi_person_income_range");
  const wiEmpNum = document.getElementById("wi_person_emp_length");
  const wiEmpMissing = document.getElementById("wi_emp_missing");
  const wiCredNum = document.getElementById("wi_cb_person_cred_hist_length");
  const wiCredRange = document.getElementById("wi_cb_person_cred_hist_length_range");
  const wiIntent = document.getElementById("wi_loan_intent");
  const wiHome = document.getElementById("wi_person_home_ownership");
  const wiDefault = document.getElementById("wi_cb_person_default_on_file");

  const wiShapBase = document.getElementById("wiShapBase");
  const wiShapOutput = document.getElementById("wiShapOutput");
  const wiShapChart = document.getElementById("wiShapChart");
  const wiShapSummary = document.getElementById("wiShapSummary");
  const wiShapCaption = document.getElementById("wiShapCaption");

  // Fairness
  const fairMeta = document.getElementById("fairnessMeta");
  const fairError = document.getElementById("fairError");
  const fairKpis = document.getElementById("fairKpis");
  const fairScopeNote = document.getElementById("fairScopeNote");
  const fairTableBody = document.getElementById("fairTableBody");
  const fairRegNote = document.getElementById("fairRegNote");
  const fairCaveats = document.getElementById("fairCaveats");
  const fairAttrAge = document.getElementById("fairAttrAge");
  const fairAttrIncome = document.getElementById("fairAttrIncome");
  const fairStratCost = document.getElementById("fairStratCost");
  const fairStratF1 = document.getElementById("fairStratF1");

  // Insights
  const insightsError = document.getElementById("insightsError");
  const leakCompare = document.getElementById("leakCompare");
  const leakDeltaNote = document.getElementById("leakDeltaNote");
  const thrCostNote = document.getElementById("thrCostNote");
  const thrCompareBody = document.getElementById("thrCompareBody");
  const championRationale = document.getElementById("championRationale");
  const modelCompareBody = document.getElementById("modelCompareBody");
  const plotsGrid = document.getElementById("plotsGrid");

  const SEMI_ARC_LENGTH = 270.18; // PI * 86
  const DEBOUNCE_MS = 300;
  const MIN_WORK_AGE = 14;

  const STRATEGY_LABELS = {
    cost_based: "Cost 5:1",
    f1: "F1 Optimal",
    default_05: "0.50 Ref",
  };

  // Human-readable benchmark scenarios (all verified live against deployed model)
  const DEMO_CASES = [
    {
      id: "prime",
      tag: "Prime",
      tagClass: "badge--emerald",
      title: "Prime Low-Risk",
      incomeText: "$60,000",
      loanText: "$10,000",
      ltiText: "16.7%",
      traitText: "5 yrs tenure",
      tip: "Strong income and modest borrowing ratio produce a confident approval.",
      payload: {
        person_age: 30,
        person_income: 60000,
        person_home_ownership: "RENT",
        person_emp_length: 5,
        loan_intent: "PERSONAL",
        loan_amnt: 10000,
        cb_person_default_on_file: "N",
        cb_person_cred_hist_length: 6,
        threshold_strategy: "cost_based",
      },
    },
    {
      id: "borderline",
      tag: "Policy Flip",
      tagClass: "badge--amber",
      title: "Borderline Policy Flip",
      incomeText: "$40,000",
      loanText: "$10,000",
      ltiText: "25.0%",
      traitText: "Prior default",
      tip: "Sits near 16.6%: rejected under Cost 5:1 — toggle F1 Optimal to flip live.",
      payload: {
        person_age: 25,
        person_income: 40000,
        person_home_ownership: "RENT",
        person_emp_length: 1,
        loan_intent: "DEBTCONSOLIDATION",
        loan_amnt: 10000,
        cb_person_default_on_file: "Y",
        cb_person_cred_hist_length: 3,
        threshold_strategy: "cost_based",
      },
    },
    {
      id: "missing_emp",
      tag: "Missing Data",
      tagClass: "badge--blue",
      title: "Missing Employment Length",
      incomeText: "$60,000",
      loanText: "$10,000",
      ltiText: "16.7%",
      traitText: "Tenure missing",
      tip: "Same profile as Prime except unreported tenure — watch the risk indicator lift.",
      payload: {
        person_age: 30,
        person_income: 60000,
        person_home_ownership: "RENT",
        person_emp_length: null,
        loan_intent: "PERSONAL",
        loan_amnt: 10000,
        cb_person_default_on_file: "N",
        cb_person_cred_hist_length: 6,
        threshold_strategy: "cost_based",
      },
    },
    {
      id: "high_lti",
      tag: "High LTI",
      tagClass: "badge--rose",
      title: "High LTI Cliff",
      incomeText: "$60,000",
      loanText: "$25,000",
      ltiText: "41.7%",
      traitText: "5 yrs tenure",
      tip: "Same borrower requesting $25,000 instead of $10,000 triggers a steep risk jump.",
      payload: {
        person_age: 30,
        person_income: 60000,
        person_home_ownership: "RENT",
        person_emp_length: 5,
        loan_intent: "PERSONAL",
        loan_amnt: 25000,
        cb_person_default_on_file: "N",
        cb_person_cred_hist_length: 6,
        threshold_strategy: "cost_based",
      },
    },
    {
      id: "high_risk",
      tag: "High Risk",
      tagClass: "badge--rose",
      title: "High-Risk Prior Default",
      incomeText: "$28,000",
      loanText: "$15,000",
      ltiText: "53.6%",
      traitText: "Prior default",
      tip: "Low income, high borrowing ratio, consolidation purpose, and prior default.",
      payload: {
        person_age: 24,
        person_income: 28000,
        person_home_ownership: "RENT",
        person_emp_length: 1,
        loan_intent: "DEBTCONSOLIDATION",
        loan_amnt: 15000,
        cb_person_default_on_file: "Y",
        cb_person_cred_hist_length: 3,
        threshold_strategy: "cost_based",
      },
    },
  ];

  let baselinePayload = null;
  let baselineResponse = null;
  let activeDemoId = null;
  let activeDemoTitle = null;
  let mainAbortController = null;
  let wiDebounceTimer = null;
  let wiAbortController = null;
  let fairnessData = null;
  let fairAttr = "age";
  let fairStrat = "cost_based";

  // ---------- Toasts ----------
  function showToast(message, tone = "info") {
    const toast = document.createElement("div");
    toast.className = `toast toast--${tone}`;
    const span = document.createElement("span");
    span.textContent = message;
    const close = document.createElement("button");
    close.type = "button";
    close.className = "toast__close";
    close.setAttribute("aria-label", "Dismiss notification");
    close.textContent = "×";
    close.addEventListener("click", () => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    });
    toast.appendChild(span);
    toast.appendChild(close);
    toastContainer.appendChild(toast);
    setTimeout(() => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 3400);
  }

  // ---------- Modals ----------
  function openModal(el) { el.hidden = false; }
  function closeModal(el) { el.hidden = true; }

  switchScenariosBtn.addEventListener("click", () => openModal(demoModal));
  closeDemosBtn.addEventListener("click", () => closeModal(demoModal));
  demoModal.addEventListener("click", (e) => { if (e.target === demoModal) closeModal(demoModal); });

  closeLightboxBtn.addEventListener("click", () => closeModal(lightboxModal));
  lightboxModal.addEventListener("click", (e) => { if (e.target === lightboxModal) closeModal(lightboxModal); });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!lightboxModal.hidden) closeModal(lightboxModal);
      else if (!demoModal.hidden) closeModal(demoModal);
    }
  });

  // ---------- Tabs ----------
  function activateTab(tabKey) {
    const map = [
      ["decision", tabDecision, paneDecision],
      ["whatif", tabWhatIf, paneWhatIf],
      ["fairness", tabFairness, paneFairness],
      ["insights", tabInsights, paneInsights],
    ];
    map.forEach(([key, btn, pane]) => {
      const isOn = key === tabKey;
      btn.classList.toggle("active", isOn);
      btn.setAttribute("aria-selected", String(isOn));
      pane.hidden = !isOn;
    });
  }
  tabDecision.addEventListener("click", () => activateTab("decision"));
  tabWhatIf.addEventListener("click", () => activateTab("whatif"));
  tabFairness.addEventListener("click", () => activateTab("fairness"));
  tabInsights.addEventListener("click", () => activateTab("insights"));
  wiGoDecisionBtn.addEventListener("click", () => activateTab("decision"));
  openWhatIfBtn.addEventListener("click", () => activateTab("whatif"));

  if (window.location.hash === "#insights") activateTab("insights");

  // ---------- Segmented controls ----------
  function setDefaultToggle(val) {
    defaultHidden.value = val;
    defToggleN.classList.toggle("active", val === "N");
    defToggleY.classList.toggle("active", val === "Y");
  }
  defToggleN.addEventListener("click", () => setDefaultToggle("N"));
  defToggleY.addEventListener("click", () => setDefaultToggle("Y"));

  function setPolicyToggle(val, reEval = false) {
    strategyHidden.value = val;
    polCost.classList.toggle("active", val === "cost_based");
    polF1.classList.toggle("active", val === "f1");
    polRef.classList.toggle("active", val === "default_05");
    if (reEval && baselinePayload) {
      const nextPayload = {
        ...baselinePayload,
        threshold_strategy: val,
        is_what_if: true,
        save_scenario: false,
      };
      executePredict(nextPayload, activeDemoTitle || "Policy preview");
    }
  }
  polCost.addEventListener("click", () => setPolicyToggle("cost_based", true));
  polF1.addEventListener("click", () => setPolicyToggle("f1", true));
  polRef.addEventListener("click", () => setPolicyToggle("default_05", true));

  // ---------- Employment length toggle ----------
  empMissingCheck.addEventListener("change", () => {
    if (empMissingCheck.checked) {
      empInput.disabled = true;
      empInput.value = "";
    } else {
      empInput.disabled = false;
      if (empInput.value === "") empInput.value = "5";
    }
  });

  // ---------- Apply form values safely (handles null & 0) ----------
  function applyFormValues(p) {
    ageInput.value = String(p.person_age);
    incomeInput.value = String(p.person_income);
    if (p.person_emp_length === null || p.person_emp_length === undefined) {
      empMissingCheck.checked = true;
      empInput.disabled = true;
      empInput.value = "";
    } else {
      empMissingCheck.checked = false;
      empInput.disabled = false;
      empInput.value = String(p.person_emp_length);
    }
    homeSelect.value = p.person_home_ownership;
    amountInput.value = String(p.loan_amnt);
    intentSelect.value = p.loan_intent;
    setDefaultToggle(p.cb_person_default_on_file);
    credHistInput.value = String(p.cb_person_cred_hist_length);
    if (p.threshold_strategy) setPolicyToggle(p.threshold_strategy, false);
    updateRatioPreview();
    clearError(errorNote);
  }

  // Quiet Reset link in left form header
  formResetBtn.addEventListener("click", () => {
    applyFormValues(DEMO_CASES[0].payload);
    activeDemoId = null;
    activeDemoTitle = null;
    highlightActiveScenario();
    showToast("Form reset to defaults", "info");
  });

  // ---------- Build crisp 5-row horizontal Scenario List ----------
  function highlightActiveScenario() {
    document.querySelectorAll(".scenario-row").forEach((el) => {
      el.classList.toggle("is-active", el.getAttribute("data-scenario-id") === activeDemoId);
    });
  }

  function renderScenarioRows(container) {
    while (container.firstChild) container.removeChild(container.firstChild);
    DEMO_CASES.forEach((dc) => {
      const row = document.createElement("div");
      row.className = "scenario-row";
      row.setAttribute("data-scenario-id", dc.id);
      row.setAttribute("role", "button");
      row.setAttribute("tabindex", "0");

      const main = document.createElement("div");
      main.className = "scenario-row__main";
      const top = document.createElement("div");
      top.className = "scenario-row__top";
      const name = document.createElement("span");
      name.className = "scenario-row__name";
      name.textContent = dc.title;
      const badge = document.createElement("span");
      badge.className = `badge ${dc.tagClass}`;
      badge.textContent = dc.tag;
      top.appendChild(name);
      top.appendChild(badge);

      const tip = document.createElement("p");
      tip.className = "scenario-row__tip";
      tip.textContent = dc.tip;
      main.appendChild(top);
      main.appendChild(tip);

      const facts = document.createElement("div");
      facts.className = "scenario-row__facts";
      [dc.incomeText, dc.loanText, dc.ltiText].forEach((txt, idx) => {
        if (idx > 0) {
          const sep = document.createElement("span");
          sep.className = "scenario-sep";
          sep.textContent = "·";
          facts.appendChild(sep);
        }
        const sp = document.createElement("span");
        sp.textContent = txt;
        facts.appendChild(sp);
      });
      const sepLast = document.createElement("span");
      sepLast.className = "scenario-sep";
      sepLast.textContent = "·";
      facts.appendChild(sepLast);
      const trait = document.createElement("span");
      trait.className = "scenario-trait";
      trait.textContent = dc.traitText;
      facts.appendChild(trait);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "scenario-row__run";
      btn.textContent = "Run →";
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        runDemoCase(dc);
      });

      row.addEventListener("click", () => runDemoCase(dc));
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          runDemoCase(dc);
        }
      });

      row.appendChild(main);
      row.appendChild(facts);
      row.appendChild(btn);
      container.appendChild(row);
    });
  }
  renderScenarioRows(emptyScenarioList);
  renderScenarioRows(modalScenarioList);

  // ---------- Derived Loan-to-Income preview bar ----------
  function updateRatioPreview() {
    const income = parseFloat(incomeInput.value);
    const amount = parseFloat(amountInput.value);
    if (income > 0 && amount > 0) {
      const ratio = amount / income;
      ratioPreview.textContent = `${(ratio * 100).toFixed(1)}%`;
      ltiBarFill.style.width = `${Math.min(100, ratio * 100).toFixed(1)}%`;
      ltiBarFill.classList.remove("mid", "high");
      if (ratio >= 0.35) ltiBarFill.classList.add("high");
      else if (ratio >= 0.2) ltiBarFill.classList.add("mid");

      if (ratio > 1) {
        ratioHint.textContent = "Loan exceeds annual income (>100%); training max was 83%.";
        ratioHint.classList.add("warn");
      } else {
        ratioHint.textContent = "Loan ÷ annual income · recalculated server-side";
        ratioHint.classList.remove("warn");
      }
    } else {
      ratioPreview.textContent = "—";
      ltiBarFill.style.width = "0%";
      ratioHint.classList.remove("warn");
    }
  }
  incomeInput.addEventListener("input", updateRatioPreview);
  amountInput.addEventListener("input", updateRatioPreview);
  updateRatioPreview();

  // ---------- Minimal live health indicator ----------
  fetch("/health", { method: "GET" })
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
    .then((data) => {
      if (data && data.model_loaded === true) {
        apiDot.classList.remove("down");
        apiDot.classList.add("ok");
        apiStatusText.textContent = "Ready";
        const dbLabel = data.db_ready ? "DB connected" : "DB pending";
        apiStatus.setAttribute("title", `Model: ${data.model_version} · ${dbLabel}`);
      } else {
        apiDot.classList.remove("ok");
        apiDot.classList.add("down");
        apiStatusText.textContent = "Offline";
        apiStatus.setAttribute("title", "Model not loaded");
      }
    })
    .catch(() => {
      apiDot.classList.remove("ok");
      apiDot.classList.add("down");
      apiStatusText.textContent = "Offline";
      apiStatus.setAttribute("title", "Service unreachable");
    });

  // ---------- Helpers ----------
  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.classList.toggle("loading", isLoading);
    submitBtn.querySelector(".btn-label").textContent = isLoading
      ? "Scoring Application…"
      : "Assess Credit Risk";
    predictSkeleton.hidden = !isLoading;
    if (isLoading) {
      decisionEmpty.hidden = true;
      verdict.hidden = true;
    }
  }

  function showError(el, message) {
    el.textContent = message;
    el.hidden = false;
  }

  function clearError(el) {
    el.hidden = true;
    el.textContent = "";
  }

  function formatApiError(body, status) {
    if (!body || !body.detail) return `Request failed (HTTP ${status}).`;
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => {
          const loc = Array.isArray(item.loc)
            ? item.loc.filter((part) => part !== "body").join(".")
            : "";
          const msg = (item.msg || "Invalid value").replace(/^Value error,\s*/i, "");
          return loc ? `${loc}: ${msg}` : msg;
        })
        .join(" · ");
    }
    return `Request failed (HTTP ${status}).`;
  }

  function formatDisplayValue(rawFeature, value) {
    if (value === null || value === undefined || value === "Missing") return "Not provided";
    if (rawFeature === "person_income" || rawFeature === "loan_amnt") {
      return `$${Number(value).toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
    }
    if (rawFeature === "loan_to_income") return Number(value).toFixed(3);
    if (
      rawFeature === "person_age" ||
      rawFeature === "cb_person_cred_hist_length" ||
      rawFeature === "person_emp_length"
    ) {
      return `${value} yrs`;
    }
    if (rawFeature === "cb_person_default_on_file") {
      return String(value).replace(" (N)", "").replace(" (Y)", "");
    }
    return String(value);
  }

  function animatePct(el, toPct, duration) {
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = `${(toPct * eased).toFixed(1)}%`;
      if (t < 1) requestAnimationFrame(tick);
      else el.textContent = `${toPct.toFixed(1)}%`;
    }
    requestAnimationFrame(tick);
  }

  function updateRangeFill(rangeEl) {
    const min = Number(rangeEl.min);
    const max = Number(rangeEl.max);
    const val = Number(rangeEl.value);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    rangeEl.style.setProperty("--fill", `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`);
  }

  function getFeatureShapMap(explanation) {
    if (!explanation) return {};
    if (explanation.feature_shap_map && typeof explanation.feature_shap_map === "object") {
      return explanation.feature_shap_map;
    }
    const map = {};
    (explanation.top_reasons || []).forEach((r) => {
      map[r.raw_feature] = Number(r.shap_value) || 0;
    });
    return map;
  }

  // ---------- Safe DOM diverging SHAP bar chart (zero innerHTML) ----------
  function renderShapChart(targets, explanation, riskLevel, baselineShapMap = null) {
    const reasons = Array.isArray(explanation.top_reasons) ? explanation.top_reasons : [];
    const maxAbs = Math.max(0.01, ...reasons.map((r) => Math.abs(Number(r.shap_value) || 0)));

    targets.base.textContent = Number(explanation.base_value).toFixed(3);
    targets.output.textContent = Number(explanation.explained_output).toFixed(3);
    if (targets.note) targets.note.textContent = explanation.calibration_note || "";

    const topUp = reasons.find((r) => r.shap_value > 0);
    const topDown = reasons.find((r) => r.shap_value < 0);
    const parts = [];
    if (topUp) {
      parts.push(
        `Top risk driver: ${topUp.feature} (${formatDisplayValue(topUp.raw_feature, topUp.value)}, +${topUp.shap_value.toFixed(2)})`
      );
    }
    if (topDown) {
      parts.push(
        `Strongest offset: ${topDown.feature} (${formatDisplayValue(topDown.raw_feature, topDown.value)}, ${topDown.shap_value.toFixed(2)})`
      );
    }
    targets.summary.textContent = parts.length
      ? `${riskLevel} — ${parts.join(". ")}.`
      : `${riskLevel} — feature impacts are near neutral.`;

    const container = targets.chart;
    while (container.firstChild) container.removeChild(container.firstChild);

    reasons.forEach((reason) => {
      const val = Number(reason.shap_value) || 0;
      const pctWidth = Math.min(100, (Math.abs(val) / maxAbs) * 100);
      const isRiskUp = val >= 0;

      const row = document.createElement("div");
      row.className = baselineShapMap ? "shap-row shap-row--delta" : "shap-row";

      const meta = document.createElement("div");
      meta.className = "shap-meta";
      const nameEl = document.createElement("span");
      nameEl.className = "shap-name";
      nameEl.textContent = reason.feature;
      nameEl.title = reason.feature;
      const valEl = document.createElement("span");
      valEl.className = "shap-val-pill";
      valEl.textContent = formatDisplayValue(reason.raw_feature, reason.value);
      meta.appendChild(nameEl);
      meta.appendChild(valEl);

      const track = document.createElement("div");
      track.className = "shap-track";
      const leftHalf = document.createElement("div");
      leftHalf.className = "shap-half shap-half--left";
      const rightHalf = document.createElement("div");
      rightHalf.className = "shap-half shap-half--right";

      const bar = document.createElement("div");
      bar.className = isRiskUp ? "shap-bar shap-bar--up" : "shap-bar shap-bar--down";
      bar.style.width = `${pctWidth.toFixed(2)}%`;

      if (isRiskUp) rightHalf.appendChild(bar);
      else leftHalf.appendChild(bar);
      track.appendChild(leftHalf);
      track.appendChild(rightHalf);

      const scoreEl = document.createElement("div");
      scoreEl.className = isRiskUp ? "shap-score up" : "shap-score down";
      scoreEl.textContent = `${val >= 0 ? "+" : ""}${val.toFixed(3)}`;

      row.appendChild(meta);
      row.appendChild(track);
      row.appendChild(scoreEl);

      if (baselineShapMap) {
        const deltaEl = document.createElement("div");
        const hasBase = Object.prototype.hasOwnProperty.call(baselineShapMap, reason.raw_feature);
        if (hasBase) {
          const diff = val - Number(baselineShapMap[reason.raw_feature]);
          if (Math.abs(diff) < 0.0005) {
            deltaEl.className = "shap-delta flat";
            deltaEl.textContent = "Δ 0.00";
          } else if (diff > 0) {
            deltaEl.className = "shap-delta up";
            deltaEl.textContent = `Δ +${diff.toFixed(2)}`;
          } else {
            deltaEl.className = "shap-delta down";
            deltaEl.textContent = `Δ ${diff.toFixed(2)}`;
          }
        } else {
          deltaEl.className = "shap-delta flat";
          deltaEl.textContent = "Δ n/a";
        }
        row.appendChild(deltaEl);
      }

      container.appendChild(row);
    });
  }

  function positionThresholdTick(thresholdFrac) {
    const angle = Math.PI * (1 - Math.max(0, Math.min(1, thresholdFrac)));
    const cx = 110;
    const cy = 110;
    gaugeThreshold.setAttribute("x1", (cx + 73 * Math.cos(angle)).toFixed(1));
    gaugeThreshold.setAttribute("y1", (cy - 73 * Math.sin(angle)).toFixed(1));
    gaugeThreshold.setAttribute("x2", (cx + 99 * Math.cos(angle)).toFixed(1));
    gaugeThreshold.setAttribute("y2", (cy - 99 * Math.sin(angle)).toFixed(1));
  }

  function renderVerdict(data, demoTitle = null) {
    const probPct = data.probability * 100;
    const thrPct = data.threshold_used * 100;
    const isReject = data.default_prediction === 1;

    decisionEmpty.hidden = true;
    predictSkeleton.hidden = true;
    verdict.hidden = false;

    if (demoTitle) {
      demoBanner.hidden = false;
      demoBannerTitle.textContent = demoTitle;
      demoSaveBtn.disabled = Boolean(data.saved);
      demoSaveBtn.textContent = data.saved ? `Saved (#${data.prediction_id})` : "Save to History";
    } else {
      demoBanner.hidden = true;
    }

    const offset = SEMI_ARC_LENGTH * (1 - Math.max(0, Math.min(1, data.probability)));
    gaugeFill.style.stroke = isReject ? "var(--rose-bar)" : "var(--teal-bar)";
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = offset.toFixed(2);
    });
    positionThresholdTick(data.threshold_used);
    animatePct(probNumber, probPct, 540);

    stampBadge.textContent = isReject ? "REJECTED" : "APPROVED";
    stampBadge.classList.toggle("reject", isReject);

    tierPill.textContent = data.risk_level;
    tierPill.classList.toggle("high", isReject);

    factThreshold.textContent = `${thrPct.toFixed(1)}%`;
    factPolicy.textContent = STRATEGY_LABELS[data.threshold_strategy] || data.threshold_strategy;
    factLti.textContent = `${(data.derived_features.loan_to_income * 100).toFixed(1)}%`;
    factSaved.textContent = data.saved ? `Saved #${data.prediction_id}` : "Preview only";
    factSaved.classList.toggle("saved", Boolean(data.saved));
    shapCalProb.textContent = `${probPct.toFixed(2)}%`;

    if (data.explanation) {
      renderShapChart(
        { summary: shapSummary, base: shapBase, output: shapOutput, chart: shapChart, note: shapNote },
        data.explanation,
        data.risk_level,
        null
      );
    }
  }

  // ---------- Unified predict caller ----------
  async function executePredict(payload, demoTitle = null) {
    if (mainAbortController) mainAbortController.abort();
    mainAbortController = new AbortController();

    clearError(errorNote);
    setLoading(true);
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: mainAbortController.signal,
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(body, res.status));

      activeDemoTitle = demoTitle;
      renderVerdict(body, demoTitle);
      initWhatIf(payload, body);
      activateTab("decision");
      highlightActiveScenario();

      if (demoTitle) {
        showToast(`${demoTitle} scored (preview mode)`, "info");
      } else if (body.saved) {
        showToast(`Saved to History (#${body.prediction_id})`, "ok");
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      decisionEmpty.hidden = baselineResponse !== null;
      verdict.hidden = baselineResponse === null;
      showError(errorNote, err.message || "Could not reach the service.");
      showToast(err.message || "Assessment failed", "err");
    } finally {
      if (!mainAbortController || !mainAbortController.signal.aborted) {
        setLoading(false);
      }
    }
  }

  function runDemoCase(dc) {
    closeModal(demoModal);
    activeDemoId = dc.id;
    applyFormValues(dc.payload);
    const payload = { ...dc.payload, is_what_if: true, save_scenario: false };
    executePredict(payload, dc.title);
  }

  demoSaveBtn.addEventListener("click", async () => {
    if (!baselinePayload || !activeDemoTitle) return;
    demoSaveBtn.disabled = true;
    try {
      const payload = { ...baselinePayload, is_what_if: true, save_scenario: true };
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(body, res.status));
      baselineResponse = body;
      renderVerdict(body, activeDemoTitle);
      showToast(`Saved to History (#${body.prediction_id})`, "ok");
    } catch (err) {
      demoSaveBtn.disabled = false;
      showToast(err.message || "Could not save scenario", "err");
    }
  });

  copyJsonBtn.addEventListener("click", async () => {
    if (!baselineResponse) return;
    const summary = {
      model_version: baselineResponse.model_version,
      probability: baselineResponse.probability,
      decision: baselineResponse.decision,
      risk_level: baselineResponse.risk_level,
      threshold_used: baselineResponse.threshold_used,
      threshold_strategy: baselineResponse.threshold_strategy,
      derived_features: baselineResponse.derived_features,
      top_reasons: baselineResponse.explanation ? baselineResponse.explanation.top_reasons : [],
    };
    try {
      await navigator.clipboard.writeText(JSON.stringify(summary, null, 2));
      showToast("JSON summary copied", "ok");
    } catch {
      showToast("Clipboard blocked by browser", "err");
    }
  });

  printMemoBtn.addEventListener("click", () => window.print());

  // ---------- What-If Simulator ----------
  function clampSlider(rangeEl, value) {
    const min = Number(rangeEl.min);
    const max = Number(rangeEl.max);
    const n = Number(value);
    if (!Number.isFinite(n)) return min;
    return Math.max(min, Math.min(max, n));
  }

  function setWiSavePill(text, isSaved = false) {
    wiSaveStatus.textContent = text;
    wiSaveStatus.classList.toggle("saved", isSaved);
  }

  function isScenarioDirty(payload) {
    if (!baselinePayload || !payload) return false;
    const keys = [
      "person_income", "person_home_ownership", "person_emp_length",
      "loan_intent", "loan_amnt", "cb_person_default_on_file",
      "cb_person_cred_hist_length",
    ];
    return keys.some((k) => payload[k] !== baselinePayload[k]);
  }

  function renderWhatIfComparison(currData, isDirty = false) {
    if (!baselineResponse || !currData) return;

    const basePct = baselineResponse.probability * 100;
    const currPct = currData.probability * 100;
    const diffPp = currPct - basePct;
    const thrPct = baselineResponse.threshold_used * 100;

    wiBaseProb.textContent = `${basePct.toFixed(1)}%`;
    wiBaseDecision.textContent = `${baselineResponse.decision.toUpperCase()} · ${thrPct.toFixed(1)}% cutoff`;
    wiCurrProb.textContent = `${currPct.toFixed(1)}%`;
    wiCurrDecision.textContent = `${currData.decision.toUpperCase()} · ${thrPct.toFixed(1)}% cutoff`;

    wiDelta.classList.remove("up", "down");
    if (Math.abs(diffPp) < 0.05) wiDelta.textContent = "0.0 pp";
    else if (diffPp > 0) {
      wiDelta.classList.add("up");
      wiDelta.textContent = `+${diffPp.toFixed(1)} pp`;
    } else {
      wiDelta.classList.add("down");
      wiDelta.textContent = `${diffPp.toFixed(1)} pp`;
    }

    const baseDec = baselineResponse.decision.toUpperCase();
    const currDec = currData.decision.toUpperCase();
    wiFlip.classList.remove("to-reject", "to-approve");
    if (baseDec !== currDec) {
      wiFlip.textContent = `${baseDec} → ${currDec}`;
      wiFlip.classList.add(currDec === "REJECT" ? "to-reject" : "to-approve");
    } else {
      wiFlip.textContent = "No change";
    }
    wiThrNote.textContent = `same ${thrPct.toFixed(1)}% cutoff`;

    const baseLti = (baselineResponse.derived_features.loan_to_income * 100).toFixed(1);
    const currLti = (currData.derived_features.loan_to_income * 100).toFixed(1);
    wiRatio.textContent = `${baseLti}% → ${currLti}%`;
    wiEmpStatus.textContent = currData.derived_features.emp_length_missing
      ? "Employment tenure: not provided"
      : "Employment tenure: provided";

    wiDirtyDot.hidden = !isDirty;

    if (currData.explanation) {
      const baseMap = getFeatureShapMap(baselineResponse.explanation);
      renderShapChart(
        { summary: wiShapSummary, base: wiShapBase, output: wiShapOutput, chart: wiShapChart, note: null },
        currData.explanation,
        currData.risk_level,
        baseMap
      );
      const total = currData.explanation.total_features || (currData.explanation.top_reasons || []).length;
      const shown = (currData.explanation.top_reasons || []).length;
      wiShapCaption.textContent =
        `Showing top ${shown} of ${total} applicant features. Δ badges reflect exact change vs baseline.`;
    }
  }

  function populateWhatIfControls(payload) {
    const maxTenure = Math.min(60, payload.person_age - MIN_WORK_AGE);

    wiLoanNum.value = String(payload.loan_amnt);
    wiLoanRange.value = String(clampSlider(wiLoanRange, payload.loan_amnt));
    updateRangeFill(wiLoanRange);

    wiIncomeNum.value = String(payload.person_income);
    wiIncomeRange.value = String(clampSlider(wiIncomeRange, payload.person_income));
    updateRangeFill(wiIncomeRange);

    wiEmpNum.max = String(maxTenure);
    if (payload.person_emp_length === null || payload.person_emp_length === undefined) {
      wiEmpMissing.checked = true;
      wiEmpNum.value = "";
      wiEmpNum.disabled = true;
    } else {
      wiEmpMissing.checked = false;
      wiEmpNum.disabled = false;
      wiEmpNum.value = String(payload.person_emp_length);
    }

    wiCredNum.max = String(maxTenure);
    wiCredRange.max = String(Math.min(30, maxTenure));
    wiCredNum.value = String(payload.cb_person_cred_hist_length);
    wiCredRange.value = String(clampSlider(wiCredRange, payload.cb_person_cred_hist_length));
    updateRangeFill(wiCredRange);

    wiIntent.value = payload.loan_intent;
    wiHome.value = payload.person_home_ownership;
    wiDefault.value = payload.cb_person_default_on_file;
  }

  function initWhatIf(payload, response) {
    baselinePayload = { ...payload };
    baselineResponse = response;

    if (wiDebounceTimer) clearTimeout(wiDebounceTimer);
    if (wiAbortController) wiAbortController.abort();
    wiUpdating.hidden = true;
    clearError(wiError);

    const stratLabel = STRATEGY_LABELS[response.threshold_strategy] || response.threshold_strategy;
    wiPolicyLabel.textContent = `${stratLabel} (${(response.threshold_used * 100).toFixed(1)}%)`;

    whatIfEmpty.hidden = true;
    whatIfPanel.hidden = false;
    populateWhatIfControls(baselinePayload);
    renderWhatIfComparison(baselineResponse, false);
    setWiSavePill("Matches baseline", false);
    wiSaveBtn.disabled = true;
  }

  function buildWhatIfPayload() {
    if (!baselinePayload) return null;
    const isEmpMissing = wiEmpMissing.checked || wiEmpNum.value.trim() === "";
    return {
      person_age: baselinePayload.person_age,
      person_income: parseFloat(wiIncomeNum.value),
      person_home_ownership: wiHome.value,
      person_emp_length: isEmpMissing ? null : parseFloat(wiEmpNum.value),
      loan_intent: wiIntent.value,
      loan_amnt: parseFloat(wiLoanNum.value),
      cb_person_default_on_file: wiDefault.value,
      cb_person_cred_hist_length: parseInt(wiCredNum.value, 10),
      threshold_strategy: baselinePayload.threshold_strategy,
      is_what_if: true,
    };
  }

  function scheduleWhatIfRequest() {
    if (!baselinePayload) return;
    if (wiDebounceTimer) clearTimeout(wiDebounceTimer);
    wiDebounceTimer = setTimeout(runWhatIfRequest, DEBOUNCE_MS);
  }

  async function runWhatIfRequest() {
    const payload = buildWhatIfPayload();
    if (!payload) return;

    if (wiAbortController) wiAbortController.abort();
    wiAbortController = new AbortController();
    clearError(wiError);
    wiUpdating.hidden = false;

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: wiAbortController.signal,
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(body, res.status));
      const dirty = isScenarioDirty(payload);
      renderWhatIfComparison(body, dirty);
      wiSaveBtn.disabled = !dirty;
      setWiSavePill(dirty ? "Preview mode · Not saved" : "Matches baseline", false);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      showError(wiError, err.message || "Could not evaluate scenario.");
    } finally {
      if (!wiAbortController || !wiAbortController.signal.aborted) {
        wiUpdating.hidden = true;
      }
    }
  }

  wiLoanRange.addEventListener("input", () => {
    wiLoanNum.value = wiLoanRange.value;
    updateRangeFill(wiLoanRange);
    scheduleWhatIfRequest();
  });
  wiLoanNum.addEventListener("input", () => {
    wiLoanRange.value = String(clampSlider(wiLoanRange, wiLoanNum.value));
    updateRangeFill(wiLoanRange);
    scheduleWhatIfRequest();
  });
  wiIncomeRange.addEventListener("input", () => {
    wiIncomeNum.value = wiIncomeRange.value;
    updateRangeFill(wiIncomeRange);
    scheduleWhatIfRequest();
  });
  wiIncomeNum.addEventListener("input", () => {
    wiIncomeRange.value = String(clampSlider(wiIncomeRange, wiIncomeNum.value));
    updateRangeFill(wiIncomeRange);
    scheduleWhatIfRequest();
  });
  wiCredRange.addEventListener("input", () => {
    wiCredNum.value = wiCredRange.value;
    updateRangeFill(wiCredRange);
    scheduleWhatIfRequest();
  });
  wiCredNum.addEventListener("input", () => {
    wiCredRange.value = String(clampSlider(wiCredRange, wiCredNum.value));
    updateRangeFill(wiCredRange);
    scheduleWhatIfRequest();
  });
  wiEmpMissing.addEventListener("change", () => {
    if (wiEmpMissing.checked) {
      wiEmpNum.disabled = true;
      wiEmpNum.value = "";
    } else {
      wiEmpNum.disabled = false;
      const fallback =
        baselinePayload && baselinePayload.person_emp_length !== null
          ? baselinePayload.person_emp_length
          : 0;
      wiEmpNum.value = String(fallback);
    }
    scheduleWhatIfRequest();
  });
  wiEmpNum.addEventListener("input", scheduleWhatIfRequest);
  wiIntent.addEventListener("change", scheduleWhatIfRequest);
  wiHome.addEventListener("change", scheduleWhatIfRequest);
  wiDefault.addEventListener("change", scheduleWhatIfRequest);

  wiSaveBtn.addEventListener("click", async () => {
    const base = buildWhatIfPayload();
    if (!base || !isScenarioDirty(base)) return;
    const savePayload = { ...base, is_what_if: true, save_scenario: true };
    wiSaveBtn.disabled = true;
    clearError(wiError);
    wiUpdating.hidden = false;
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(savePayload),
      });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(body, res.status));
      renderWhatIfComparison(body, true);
      setWiSavePill(body.saved ? `Saved (#${body.prediction_id})` : "Not saved", Boolean(body.saved));
      if (body.saved) showToast(`Scenario saved (#${body.prediction_id})`, "ok");
    } catch (err) {
      wiSaveBtn.disabled = false;
      showError(wiError, err.message || "Could not save scenario.");
    } finally {
      wiUpdating.hidden = true;
    }
  });

  wiResetBtn.addEventListener("click", () => {
    if (!baselinePayload || !baselineResponse) return;
    if (wiDebounceTimer) clearTimeout(wiDebounceTimer);
    if (wiAbortController) wiAbortController.abort();
    wiUpdating.hidden = true;
    clearError(wiError);
    populateWhatIfControls(baselinePayload);
    renderWhatIfComparison(baselineResponse, false);
    wiSaveBtn.disabled = true;
    setWiSavePill("Matches baseline", false);
    showToast("Scenario reset to baseline", "info");
  });

  // ---------- Main form submit (live saved assessment) ----------
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }
    activeDemoId = null;
    const empRaw = empInput.value.trim();
    const isMissing = empMissingCheck.checked || empRaw === "";
    const payload = {
      person_age: parseInt(ageInput.value, 10),
      person_income: parseFloat(incomeInput.value),
      person_home_ownership: homeSelect.value,
      person_emp_length: isMissing ? null : parseFloat(empRaw),
      loan_intent: intentSelect.value,
      loan_amnt: parseFloat(amountInput.value),
      cb_person_default_on_file: defaultHidden.value,
      cb_person_cred_hist_length: parseInt(credHistInput.value, 10),
      threshold_strategy: strategyHidden.value,
      is_what_if: false,
    };
    executePredict(payload, null);
  });

  // ---------- Fairness Audit ----------
  function fmtPct(v) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "N/A";
    return `${(Number(v) * 100).toFixed(1)}%`;
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "N/A";
    return Number(v).toFixed(digits);
  }

  function setPairActive(activeBtn, otherBtn) {
    activeBtn.classList.add("active");
    otherBtn.classList.remove("active");
  }

  function addFairKpi(label, value, sub, tone = "") {
    const card = document.createElement("div");
    card.className = "fair-kpi";
    const lbl = document.createElement("span");
    lbl.className = "fair-kpi__label";
    lbl.textContent = label;
    const val = document.createElement("span");
    val.className = tone ? `fair-kpi__val ${tone}` : "fair-kpi__val";
    val.textContent = value;
    const note = document.createElement("span");
    note.className = "fair-kpi__sub";
    note.textContent = sub;
    card.appendChild(lbl);
    card.appendChild(val);
    card.appendChild(note);
    fairKpis.appendChild(card);
  }

  function createMeterCell(value, barClass) {
    const td = document.createElement("td");
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      td.textContent = "N/A";
      return td;
    }
    const pct = Math.max(0, Math.min(100, Number(value) * 100));
    const wrap = document.createElement("span");
    wrap.className = "micro-meter";
    const track = document.createElement("span");
    track.className = "micro-meter__track";
    const fill = document.createElement("span");
    fill.className = barClass ? `micro-meter__fill ${barClass}` : "micro-meter__fill";
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);
    const txt = document.createElement("span");
    txt.className = "mono-sm";
    txt.textContent = `${pct.toFixed(1)}%`;
    wrap.appendChild(track);
    wrap.appendChild(txt);
    td.appendChild(wrap);
    return td;
  }

  function renderFairness() {
    if (!fairnessData || !fairnessData.strategies) return;
    const stratObj = fairnessData.strategies[fairStrat];
    if (!stratObj || !stratObj[fairAttr]) return;
    const attrObj = stratObj[fairAttr];
    const dAll = attrObj.disparity_all_groups;
    const dNs = attrObj.disparity_non_sparse;
    const diRef = fairnessData.di_reference_rule || 0.8;

    fairMeta.textContent =
      `Held-out test set · ${fairnessData.test_rows.toLocaleString("en-US")} loans (${fairnessData.test_positives.toLocaleString("en-US")} defaults) · threshold ${(stratObj.threshold_used * 100).toFixed(2)}%`;

    while (fairKpis.firstChild) fairKpis.removeChild(fairKpis.firstChild);
    const diTone = dNs.approval_di_below_0_80 === true ? "warn" : "ok";
    addFairKpi("DP Diff", fmtNum(dNs.demographic_parity_diff), `All groups: ${fmtNum(dAll.demographic_parity_diff)}`);
    addFairKpi(
      `Approval DI (≥${diRef.toFixed(2)})`,
      fmtNum(dNs.disparate_impact_approval_ratio),
      `All groups: ${fmtNum(dAll.disparate_impact_approval_ratio)}`,
      diTone
    );
    addFairKpi("Flagged DI", fmtNum(dNs.disparate_impact_flagged_ratio), `All groups: ${fmtNum(dAll.disparate_impact_flagged_ratio)}`);
    addFairKpi("TPR Gap", fmtNum(dNs.equal_opportunity_tpr_gap), `All groups: ${fmtNum(dAll.equal_opportunity_tpr_gap)}`);
    addFairKpi("FPR Gap", fmtNum(dNs.equalized_odds_fpr_gap), `All groups: ${fmtNum(dAll.equalized_odds_fpr_gap)}`);
    addFairKpi("Max |Cal. Gap|", fmtNum(dNs.max_abs_calibration_gap), `All groups: ${fmtNum(dAll.max_abs_calibration_gap)}`);

    if (attrObj.sparse_groups && attrObj.sparse_groups.length > 0) {
      fairScopeNote.textContent =
        `Headline KPIs exclude sparse groups (${attrObj.sparse_groups.join(", ")}; ${attrObj.low_sample_rule}). Full-bin values appear below each KPI.`;
    } else {
      fairScopeNote.textContent =
        `All ${dAll.n_groups} groups meet the minimum sample threshold (${attrObj.low_sample_rule}).`;
    }

    while (fairTableBody.firstChild) fairTableBody.removeChild(fairTableBody.firstChild);
    (attrObj.groups || []).forEach((g) => {
      const tr = document.createElement("tr");
      if (g.low_sample) tr.className = "row-sparse";

      const grpTd = document.createElement("td");
      grpTd.className = "left";
      const grpWrap = document.createElement("span");
      grpWrap.className = "group-cell";
      const grpLabel = document.createElement("span");
      grpLabel.textContent = g.group;
      grpWrap.appendChild(grpLabel);
      if (g.low_sample) {
        const b = document.createElement("span");
        b.className = "badge badge--amber";
        b.textContent = "LOW n (<50)";
        grpWrap.appendChild(b);
      }
      grpTd.appendChild(grpWrap);
      tr.appendChild(grpTd);

      const nTd = document.createElement("td");
      nTd.className = "mono-sm";
      nTd.textContent = String(g.n);
      tr.appendChild(nTd);

      const baseTd = document.createElement("td");
      baseTd.className = "mono-sm";
      baseTd.textContent = fmtPct(g.base_default_rate);
      tr.appendChild(baseTd);

      tr.appendChild(createMeterCell(g.flagged_rate, "rose"));
      tr.appendChild(createMeterCell(g.approval_rate, ""));

      [g.recall_tpr, g.fpr, g.precision].forEach((val) => {
        const td = document.createElement("td");
        td.className = "mono-sm";
        td.textContent = fmtPct(val);
        tr.appendChild(td);
      });

      const calTd = document.createElement("td");
      calTd.className = "mono-sm";
      const predSpan = document.createElement("span");
      predSpan.textContent = `${fmtPct(g.mean_pred_prob)} (`;
      const gapSpan = document.createElement("span");
      if (g.calibration_gap === null || g.calibration_gap === undefined) {
        gapSpan.textContent = "N/A";
      } else {
        gapSpan.className = Math.abs(g.calibration_gap) >= 0.04 ? "cal-gap-warn" : "cal-gap-ok";
        gapSpan.textContent = `${g.calibration_gap >= 0 ? "+" : ""}${(g.calibration_gap * 100).toFixed(1)} pp`;
      }
      const closeSpan = document.createElement("span");
      closeSpan.textContent = ")";
      calTd.appendChild(predSpan);
      calTd.appendChild(gapSpan);
      calTd.appendChild(closeSpan);
      tr.appendChild(calTd);

      fairTableBody.appendChild(tr);
    });

    fairRegNote.textContent = attrObj.regulatory_note || "";
    while (fairCaveats.firstChild) fairCaveats.removeChild(fairCaveats.firstChild);
    (fairnessData.caveats || []).forEach((line) => {
      const p = document.createElement("p");
      p.textContent = `• ${line}`;
      fairCaveats.appendChild(p);
    });
  }

  fairAttrAge.addEventListener("click", () => {
    fairAttr = "age";
    setPairActive(fairAttrAge, fairAttrIncome);
    renderFairness();
  });
  fairAttrIncome.addEventListener("click", () => {
    fairAttr = "income";
    setPairActive(fairAttrIncome, fairAttrAge);
    renderFairness();
  });
  fairStratCost.addEventListener("click", () => {
    fairStrat = "cost_based";
    setPairActive(fairStratCost, fairStratF1);
    renderFairness();
  });
  fairStratF1.addEventListener("click", () => {
    fairStrat = "f1";
    setPairActive(fairStratF1, fairStratCost);
    renderFairness();
  });

  fetch("/api/fairness", { method: "GET" })
    .then(async (res) => {
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(body, res.status));
      return body;
    })
    .then((data) => {
      fairnessData = data;
      renderFairness();
    })
    .catch((err) => {
      fairMeta.textContent = "Fairness audit unavailable.";
      showError(fairError, err.message || "Could not load /api/fairness.");
    });

  // ---------- Context Bar & Model Insights (dynamic GET /api/overview) ----------
  function addLeakRow(box, label, val) {
    const r = document.createElement("div");
    r.className = "leak-row";
    const s = document.createElement("span");
    s.textContent = label;
    const b = document.createElement("strong");
    b.textContent = val;
    r.appendChild(s);
    r.appendChild(b);
    box.appendChild(r);
  }

  function renderOverview(data) {
    ovRoc.textContent = Number(data.deployed.roc_auc).toFixed(4);
    ovPr.textContent = Number(data.deployed.pr_auc).toFixed(4);
    ovRows.textContent = `${Number(data.dataset.cleaned_rows).toLocaleString("en-US")}`;
    ovModel.textContent = data.model_version;
    footModelMeta.textContent = `${data.model_version} · ${data.feature_set}`;

    while (leakCompare.firstChild) leakCompare.removeChild(leakCompare.firstChild);
    const lb = data.leakage_benchmark;
    const fullBox = document.createElement("div");
    fullBox.className = "leak-box";
    const fTitle = document.createElement("div");
    fTitle.className = "leak-box__title";
    fTitle.textContent = "With Leaked Features";
    fullBox.appendChild(fTitle);
    addLeakRow(fullBox, "ROC-AUC", fmtNum(lb.full_xgb.roc_auc, 4));
    addLeakRow(fullBox, "PR-AUC", fmtNum(lb.full_xgb.pr_auc, 4));
    addLeakRow(fullBox, "F1 (OOF thr)", fmtNum(lb.full_xgb.f1, 4));
    addLeakRow(fullBox, "Brier", fmtNum(lb.full_xgb.brier, 4));

    const cleanBox = document.createElement("div");
    cleanBox.className = "leak-box leak-box--clean";
    const cTitle = document.createElement("div");
    cTitle.className = "leak-box__title";
    cTitle.textContent = "Leak-Free (Deployed)";
    cleanBox.appendChild(cTitle);
    addLeakRow(cleanBox, "ROC-AUC", fmtNum(lb.leak_free_xgb.roc_auc, 4));
    addLeakRow(cleanBox, "PR-AUC", fmtNum(lb.leak_free_xgb.pr_auc, 4));
    addLeakRow(cleanBox, "F1 (OOF thr)", fmtNum(lb.leak_free_xgb.f1, 4));
    addLeakRow(cleanBox, "Brier", fmtNum(lb.leak_free_xgb.brier, 4));

    leakCompare.appendChild(fullBox);
    leakCompare.appendChild(cleanBox);

    leakDeltaNote.textContent =
      `Leakage inflation removed (Full − Leak-Free): ROC-AUC ${lb.delta.roc_auc >= 0 ? "+" : ""}${lb.delta.roc_auc.toFixed(4)}, PR-AUC ${lb.delta.pr_auc >= 0 ? "+" : ""}${lb.delta.pr_auc.toFixed(4)}, F1 ${lb.delta.f1 >= 0 ? "+" : ""}${lb.delta.f1.toFixed(4)}.`;

    thrCostNote.textContent =
      `Illustrative FN=${data.cost_assumption.cost_fn} : FP=${data.cost_assumption.cost_fp} (Bayes cutoff ${(data.cost_assumption.bayes_threshold * 100).toFixed(2)}%).`;
    while (thrCompareBody.firstChild) thrCompareBody.removeChild(thrCompareBody.firstChild);
    const thrRows = [
      ["Default 0.50", data.thresholds_on_test.default_0_50],
      ["F1 Optimal (OOF)", data.thresholds_on_test.f1_optimal_oof],
      ["Cost 5:1 (Deployed)", data.thresholds_on_test.cost_optimal_5_to_1_oof],
    ];
    thrRows.forEach(([label, obj]) => {
      const tr = document.createElement("tr");
      const nameTd = document.createElement("td");
      nameTd.className = "left";
      nameTd.textContent = label;
      tr.appendChild(nameTd);
      [
        `${(obj.threshold * 100).toFixed(1)}%`,
        fmtPct(obj.precision),
        fmtPct(obj.recall),
        fmtNum(obj.cost_per_applicant, 4),
      ].forEach((txt) => {
        const td = document.createElement("td");
        td.className = "mono-sm";
        td.textContent = txt;
        tr.appendChild(td);
      });
      thrCompareBody.appendChild(tr);
    });

    championRationale.textContent = data.model_comparison.rationale;
    while (modelCompareBody.firstChild) modelCompareBody.removeChild(modelCompareBody.firstChild);
    data.model_comparison.models.forEach((m) => {
      const tr = document.createElement("tr");
      const isChamp = m.key === data.model_comparison.champion_key;

      const nameTd = document.createElement("td");
      nameTd.className = "left";
      const grp = document.createElement("span");
      grp.className = "group-cell";
      const lbl = document.createElement("span");
      lbl.textContent = m.display_name;
      grp.appendChild(lbl);
      if (isChamp) {
        const b = document.createElement("span");
        b.className = "badge badge--emerald";
        b.textContent = "Champion";
        grp.appendChild(b);
      }
      nameTd.appendChild(grp);
      tr.appendChild(nameTd);

      const vals = [
        m.selected_calibrator,
        fmtNum(m.oof_pr_auc, 4),
        fmtNum(m.oof_brier, 4),
        fmtNum(m.oof_ece, 4),
        fmtNum(m.test_pr_auc, 4),
        fmtNum(m.test_roc_auc, 4),
        `${Number(m.artifact_size_mb).toFixed(2)} MB`,
        `${Number(m.latency_ms).toFixed(1)} ms`,
      ];
      vals.forEach((txt) => {
        const td = document.createElement("td");
        td.className = "mono-sm";
        td.textContent = txt;
        tr.appendChild(td);
      });
      modelCompareBody.appendChild(tr);
    });

    while (plotsGrid.firstChild) plotsGrid.removeChild(plotsGrid.firstChild);
    const plotDefs = [
      {
        url: data.plots.calibration_curve,
        title: "Reliability Diagram",
        cap: "Calibration curves on held-out test set vs uncalibrated XGBoost.",
      },
      {
        url: data.plots.roc_pr_curve,
        title: "ROC & Precision-Recall",
        cap: "Side-by-side ranking curves across all 5 candidate models.",
      },
      {
        url: data.plots.shap_summary,
        title: "Global SHAP Summary",
        cap: "Mean 5-fold raw log-odds impact across 1,000 test applicants.",
      },
    ];
    plotDefs.forEach((pd) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "plot-card";
      const img = document.createElement("img");
      img.src = pd.url;
      img.alt = pd.title;
      img.loading = "lazy";
      const t = document.createElement("div");
      t.className = "plot-card__title";
      t.textContent = pd.title;
      const c = document.createElement("p");
      c.className = "plot-card__cap";
      c.textContent = pd.cap;
      btn.appendChild(img);
      btn.appendChild(t);
      btn.appendChild(c);
      btn.addEventListener("click", () => {
        lightboxTitle.textContent = pd.title;
        lightboxCap.textContent = pd.cap;
        lightboxImg.src = pd.url;
        lightboxImg.alt = pd.title;
        openModal(lightboxModal);
      });
      plotsGrid.appendChild(btn);
    });
  }

  fetch("/api/overview", { method: "GET" })
    .then(async (res) => {
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error(formatApiError(body, res.status));
      return body;
    })
    .then(renderOverview)
    .catch((err) => {
      showError(insightsError, err.message || "Could not load model overview.");
    });
})();
