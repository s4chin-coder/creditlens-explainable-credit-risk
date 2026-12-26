(() => {
  const PAGE_SIZE = 15;

  const histDot = document.getElementById("histDot");
  const histStatusText = document.getElementById("histStatusText");

  const kpiTotal = document.getElementById("kpiTotal");
  const kpiFlagged = document.getElementById("kpiFlagged");
  const kpiApproved = document.getElementById("kpiApproved");
  const kpiAvgProb = document.getElementById("kpiAvgProb");

  const filterDecision = document.getElementById("filterDecision");
  const filterStrategy = document.getElementById("filterStrategy");
  const filterSource = document.getElementById("filterSource");
  const resetFiltersBtn = document.getElementById("resetFiltersBtn");
  const refreshBtn = document.getElementById("refreshBtn");
  const histCount = document.getElementById("histCount");
  const histError = document.getElementById("histError");
  const histTableBody = document.getElementById("histTableBody");
  const histEmpty = document.getElementById("histEmpty");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");
  const pageInfo = document.getElementById("pageInfo");

  let currentOffset = 0;
  let lastTotal = 0;
  let openRowId = null;
  let openDetailTr = null;
  let openToggleBtn = null;
  const detailCache = new Map();

  const STRATEGY_LABELS = {
    cost_based: "Cost 5:1",
    f1: "F1 Optimal",
    default_05: "0.50 Ref",
  };

  function showError(msg) {
    histError.textContent = msg;
    histError.hidden = false;
  }

  function clearError() {
    histError.textContent = "";
    histError.hidden = true;
  }

  function fmtUsd(val) {
    return `$${Number(val).toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
  }

  function fmtTimestamp(iso) {
    if (!iso) return "—";
    return String(iso).replace("T", " ").slice(0, 19);
  }

  function fmtDriverValue(rawFeature, value) {
    if (value === null || value === undefined || value === "Missing") return "Missing";
    if (rawFeature === "person_income" || rawFeature === "loan_amnt") return fmtUsd(value);
    if (rawFeature === "loan_to_income") return Number(value).toFixed(3);
    if (
      rawFeature === "person_age" ||
      rawFeature === "cb_person_cred_hist_length" ||
      rawFeature === "person_emp_length"
    ) {
      return `${value} yrs`;
    }
    return String(value);
  }

  function addKvRow(dl, label, value) {
    const wrap = document.createElement("div");
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    wrap.appendChild(dt);
    wrap.appendChild(dd);
    dl.appendChild(wrap);
  }

  function buildDrawerElement(item) {
    const drawer = document.createElement("div");
    drawer.className = "hist-drawer";

    // Column 1: Applicant Inputs
    const col1 = document.createElement("div");
    col1.className = "drawer-col";
    const h1 = document.createElement("h3");
    h1.textContent = "Applicant Inputs";
    const dl1 = document.createElement("dl");
    dl1.className = "kv-list";
    const inp = item.inputs || {};
    const der = item.derived_features || {};
    addKvRow(dl1, "Age", `${inp.person_age} yrs`);
    addKvRow(dl1, "Income", fmtUsd(inp.person_income));
    addKvRow(dl1, "Housing", String(inp.person_home_ownership));
      const val = Number(inp.person_emp_length);
      addKvRow(
        dl1,
        "Employment",
        inp.person_emp_length === null || inp.person_emp_length === undefined
          ? "Not provided"
          : `${val} yrs`
      );
    addKvRow(dl1, "Purpose", String(inp.loan_intent));
    addKvRow(dl1, "Loan Amt", fmtUsd(inp.loan_amnt));
    addKvRow(dl1, "Prior Default", String(inp.cb_person_default_on_file));
    addKvRow(dl1, "Credit Hist", `${inp.cb_person_cred_hist_length} yrs`);
    col1.appendChild(h1);
    col1.appendChild(dl1);

    // Column 2: Model & Threshold Metadata
    const col2 = document.createElement("div");
    col2.className = "drawer-col";
    const h2 = document.createElement("h3");
    h2.textContent = "Model & Policy Metadata";
    const dl2 = document.createElement("dl");
    dl2.className = "kv-list";
    addKvRow(dl2, "Probability", `${(item.probability * 100).toFixed(2)}%`);
    addKvRow(dl2, "Decision", item.decision.toUpperCase());
    addKvRow(dl2, "Risk Tier", String(item.risk_level));
    addKvRow(dl2, "Threshold", `${(item.threshold_used * 100).toFixed(2)}%`);
    addKvRow(
      dl2,
      "Policy",
      STRATEGY_LABELS[item.threshold_strategy] || item.threshold_strategy
    );
    addKvRow(dl2, "Cost (FN:FP)", `${item.cost_fn}:${item.cost_fp}`);
    addKvRow(dl2, "Server LTI", Number(der.loan_to_income).toFixed(4));
    addKvRow(dl2, "Model", String(item.model_version));
    col2.appendChild(h2);
    col2.appendChild(dl2);

    // Column 3: Saved SHAP Snapshot Bars
    const col3 = document.createElement("div");
    col3.className = "drawer-col drawer-col--shap";
    const h3 = document.createElement("h3");
    h3.textContent = "Saved SHAP Snapshot (mean 5-fold raw log-odds)";
    const chart = document.createElement("div");
    chart.className = "shap-chart";

    const reasons = Array.isArray(item.top_reasons) ? item.top_reasons : [];
    const maxAbs = Math.max(0.01, ...reasons.map((r) => Math.abs(Number(r.shap_value) || 0)));

    reasons.forEach((reason) => {
      const val = Number(reason.shap_value) || 0;
      const pctWidth = Math.min(100, (Math.abs(val) / maxAbs) * 100);
      const isRiskUp = val >= 0;

      const row = document.createElement("div");
      row.className = "shap-row";

      const meta = document.createElement("div");
      meta.className = "shap-meta";
      const nameEl = document.createElement("span");
      nameEl.className = "shap-name";
      nameEl.textContent = reason.feature;
      const valEl = document.createElement("span");
      valEl.className = "shap-val-pill";
      valEl.textContent = fmtDriverValue(reason.raw_feature, reason.value);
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
      chart.appendChild(row);
    });

    col3.appendChild(h3);
    col3.appendChild(chart);

    drawer.appendChild(col1);
    drawer.appendChild(col2);
    drawer.appendChild(col3);
    return drawer;
  }

  function closeOpenDrawer() {
    if (openDetailTr && openDetailTr.parentNode) {
      openDetailTr.parentNode.removeChild(openDetailTr);
    }
    if (openToggleBtn) {
      openToggleBtn.classList.remove("open");
      openToggleBtn.textContent = "Details";
      openToggleBtn.setAttribute("aria-expanded", "false");
    }
    openDetailTr = null;
    openToggleBtn = null;
    openRowId = null;
  }

  async function toggleRowDrawer(id, anchorTr, toggleBtn) {
    if (openRowId === id) {
      closeOpenDrawer();
      return;
    }
    closeOpenDrawer();
    clearError();

    toggleBtn.textContent = "Loading…";
    try {
      let item = detailCache.get(id);
      if (!item) {
        const res = await fetch(`/api/history/${id}`, { method: "GET" });
        const body = await res.json().catch(() => null);
        if (!res.ok) throw new Error((body && body.detail) || `HTTP ${res.status}`);
        item = body;
        detailCache.set(id, item);
      }

      const detailTr = document.createElement("tr");
      detailTr.className = "hist-detail-row";
      const td = document.createElement("td");
      td.colSpan = 10;
      td.appendChild(buildDrawerElement(item));
      detailTr.appendChild(td);

      if (anchorTr.nextSibling) {
        anchorTr.parentNode.insertBefore(detailTr, anchorTr.nextSibling);
      } else {
        anchorTr.parentNode.appendChild(detailTr);
      }

      toggleBtn.classList.add("open");
      toggleBtn.textContent = "Hide";
      toggleBtn.setAttribute("aria-expanded", "true");
      openRowId = id;
      openDetailTr = detailTr;
      openToggleBtn = toggleBtn;
    } catch (err) {
      toggleBtn.textContent = "Details";
      showError(err.message || "Could not load prediction details.");
    }
  }

  async function loadHistory() {
    clearError();
    closeOpenDrawer();

    const params = new URLSearchParams();
    params.set("limit", String(PAGE_SIZE));
    params.set("offset", String(currentOffset));
    if (filterDecision.value) params.set("decision", filterDecision.value);
    if (filterStrategy.value) params.set("strategy", filterStrategy.value);
    if (filterSource.value) params.set("source", filterSource.value);

    try {
      const res = await fetch(`/api/history?${params.toString()}`, { method: "GET" });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error((body && body.detail) || `HTTP ${res.status}`);

      histDot.classList.remove("down");
      histDot.classList.add("ok");
      histStatusText.textContent = "Ready";

      const sum = body.summary || {};
      kpiTotal.textContent = String(sum.total_predictions ?? 0);
      kpiFlagged.textContent = String(sum.flagged_count ?? 0);
      kpiApproved.textContent = String(sum.approved_count ?? 0);
      kpiAvgProb.textContent =
        sum.avg_probability === null || sum.avg_probability === undefined
          ? "—"
          : `${(sum.avg_probability * 100).toFixed(1)}%`;

      lastTotal = Number(body.total) || 0;
      // Clamp offset if filtered/updated total fell below the current page.
      if (lastTotal > 0 && currentOffset >= lastTotal) {
        currentOffset = Math.max(0, Math.floor((lastTotal - 1) / PAGE_SIZE) * PAGE_SIZE);
        return loadHistory();
      }
      histCount.textContent = `${lastTotal} matching record${lastTotal === 1 ? "" : "s"}`;

      const items = Array.isArray(body.items) ? body.items : [];
      while (histTableBody.firstChild) histTableBody.removeChild(histTableBody.firstChild);
      histEmpty.hidden = items.length > 0;

      items.forEach((item) => {
        const tr = document.createElement("tr");
        const inp = item.inputs || {};
        const der = item.derived_features || {};

        // ID
        const tdId = document.createElement("td");
        tdId.className = "left mono-sm";
        tdId.textContent = `#${item.id}`;
        tr.appendChild(tdId);

        // Timestamp
        const tdTs = document.createElement("td");
        tdTs.className = "left mono-sm";
        tdTs.textContent = fmtTimestamp(item.created_at);
        tr.appendChild(tdTs);

        // Source pill
        const tdSrc = document.createElement("td");
        tdSrc.className = "left";
        const srcBadge = document.createElement("span");
        const isScenario = item.source === "what_if_scenario";
        srcBadge.className = isScenario ? "badge badge--slate" : "badge badge--blue";
        srcBadge.textContent = isScenario ? "Scenario" : "Live";
        tdSrc.appendChild(srcBadge);
        tr.appendChild(tdSrc);

        // Loan Amount
        const tdLoan = document.createElement("td");
        tdLoan.className = "mono-sm";
        tdLoan.textContent = fmtUsd(inp.loan_amnt);
        tr.appendChild(tdLoan);

        // Income
        const tdInc = document.createElement("td");
        tdInc.className = "mono-sm";
        tdInc.textContent = fmtUsd(inp.person_income);
        tr.appendChild(tdInc);

        // LTI
        const tdLti = document.createElement("td");
        tdLti.className = "mono-sm";
        tdLti.textContent = Number(der.loan_to_income).toFixed(3);
        tr.appendChild(tdLti);

        // Default Risk mini meter + %
        const tdProb = document.createElement("td");
        const meter = document.createElement("span");
        meter.className = "micro-meter";
        const mTrack = document.createElement("span");
        mTrack.className = "micro-meter__track";
        const mFill = document.createElement("span");
        const pct = Math.max(0, Math.min(100, item.probability * 100));
        mFill.className =
          item.decision === "reject"
            ? "micro-meter__fill rose"
            : pct >= 12
              ? "micro-meter__fill amber"
              : "micro-meter__fill";
        mFill.style.width = `${pct.toFixed(1)}%`;
        mTrack.appendChild(mFill);
        const mTxt = document.createElement("span");
        mTxt.className = "mono-sm";
        mTxt.textContent = `${pct.toFixed(1)}%`;
        meter.appendChild(mTrack);
        meter.appendChild(mTxt);
        tdProb.appendChild(meter);
        tr.appendChild(tdProb);

        // Decision pill
        const tdDec = document.createElement("td");
        const decBadge = document.createElement("span");
        decBadge.className =
          item.decision === "reject" ? "badge badge--rose" : "badge badge--emerald";
        decBadge.textContent = item.decision === "reject" ? "REJECT" : "APPROVE";
        tdDec.appendChild(decBadge);
        tr.appendChild(tdDec);

        // Policy
        const tdPol = document.createElement("td");
        tdPol.className = "mono-sm";
        tdPol.textContent = STRATEGY_LABELS[item.threshold_strategy] || item.threshold_strategy;
        tr.appendChild(tdPol);

        // Expand action
        const tdAct = document.createElement("td");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-row-action";
        btn.textContent = "Details";
        btn.setAttribute("aria-expanded", "false");
        btn.addEventListener("click", () => toggleRowDrawer(item.id, tr, btn));
        tdAct.appendChild(btn);
        tr.appendChild(tdAct);

        histTableBody.appendChild(tr);
      });

      const start = lastTotal === 0 ? 0 : currentOffset + 1;
      const end = Math.min(lastTotal, currentOffset + items.length);
      pageInfo.textContent = `Showing ${start}–${end} of ${lastTotal}`;
      prevBtn.disabled = currentOffset <= 0;
      nextBtn.disabled = currentOffset + PAGE_SIZE >= lastTotal;
    } catch (err) {
      histDot.classList.remove("ok");
      histDot.classList.add("down");
      histStatusText.textContent = "DB error";
      showError(err.message || "Could not load prediction history.");
    }
  }

  function resetAndLoad() {
    currentOffset = 0;
    loadHistory();
  }

  filterDecision.addEventListener("change", resetAndLoad);
  filterStrategy.addEventListener("change", resetAndLoad);
  filterSource.addEventListener("change", resetAndLoad);
  resetFiltersBtn.addEventListener("click", () => {
    filterDecision.value = "";
    filterStrategy.value = "";
    filterSource.value = "";
    resetAndLoad();
  });
  refreshBtn.addEventListener("click", () => {
    detailCache.clear();
    loadHistory();
  });

  prevBtn.addEventListener("click", () => {
    currentOffset = Math.max(0, currentOffset - PAGE_SIZE);
    loadHistory();
  });
  nextBtn.addEventListener("click", () => {
    if (currentOffset + PAGE_SIZE < lastTotal) {
      currentOffset += PAGE_SIZE;
      loadHistory();
    }
  });

  loadHistory();
})();
