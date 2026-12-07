/**
 * PRECISION OBSERVABILITY CONSOLE - CLIENT LOGIC
 * High-craft telemetry client for LangGraph state machine tracking & document indexing.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Elements
  const statTotalDocs = document.getElementById("statTotalDocs");
  const statTotalVectors = document.getElementById("statTotalVectors");
  const statEmbedModel = document.getElementById("statEmbedModel");
  const statRerankerModel = document.getElementById("statRerankerModel");
  const statLlmModel = document.getElementById("statLlmModel");
  const statThreshold = document.getElementById("statThreshold");

  const refreshDocsBtn = document.getElementById("refreshDocsBtn");
  const documentTableBody = document.getElementById("documentTableBody");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const uploadStatusBar = document.getElementById("uploadStatusBar");

  const queryForm = document.getElementById("queryForm");
  const queryInput = document.getElementById("queryInput");
  const submitQueryBtn = document.getElementById("submitQueryBtn");
  const executionTimer = document.getElementById("executionTimer");
  const clockStatus = document.getElementById("clockStatus");
  const clockTtft = document.getElementById("clockTtft");
  const clockTotal = document.getElementById("clockTotal");

  // Circuit Nodes
  const nodeTriage = document.getElementById("nodeTriage");
  const metricTriage = document.getElementById("metricTriage");
  const nodeRetrieve = document.getElementById("nodeRetrieve");
  const metricRetrieve = document.getElementById("metricRetrieve");
  const nodeRerank = document.getElementById("nodeRerank");
  const metricRerank = document.getElementById("metricRerank");
  const nodeGrade = document.getElementById("nodeGrade");
  const metricGrade = document.getElementById("metricGrade");
  const nodeGenerate = document.getElementById("nodeGenerate");
  const metricGenerate = document.getElementById("metricGenerate");
  const nodeRewrite = document.getElementById("nodeRewrite");
  const metricRewrite = document.getElementById("metricRewrite");

  // Gauge & Output
  const gaugeFill = document.getElementById("gaugeFill");
  const confidenceReadout = document.getElementById("confidenceReadout");
  const outputBody = document.getElementById("outputBody");
  const outputLatency = document.getElementById("outputLatency");
  const chunkBadge = document.getElementById("chunkBadge");
  const chunksList = document.getElementById("chunksList");

  let systemThreshold = 0.70;
  let pollTimer = null;
  let isPollingJobs = false;
  let cachedDocuments = [];
  const activeJobIds = new Set();

  function setUploadStatus(message, tone = "info") {
    if (!uploadStatusBar) return;
    if (!message) {
      uploadStatusBar.hidden = true;
      uploadStatusBar.textContent = "";
      uploadStatusBar.className = "upload-status-bar mono";
      return;
    }
    uploadStatusBar.hidden = false;
    uploadStatusBar.className = `upload-status-bar mono${tone ? ` is-${tone}` : ""}`;
    uploadStatusBar.textContent = message;
  }

  function formatStageLabel(job) {
    if (!job) return "INDEXING";
    if (job.status === "queued") return "QUEUED";
    if (job.status === "error") return "FAILED";
    if (job.stage && job.stage !== "queued" && job.stage !== "completed") {
      return String(job.stage).toUpperCase();
    }
    return "INDEXING";
  }

  function renderDocumentRows(docs) {
    if (!docs || docs.length === 0) {
      documentTableBody.innerHTML = `<tr><td colspan="4" class="table-empty mono">No documents found in data/. Drop files above to index.</td></tr>`;
      return;
    }

    documentTableBody.innerHTML = "";
    docs.forEach(doc => {
      const tr = document.createElement("tr");
      const job = doc.ingest_job || null;
      const ingestStatus = doc.ingest_status || (doc.is_indexed ? "indexed" : "unindexed");
      const isQueued = ingestStatus === "queued";
      const isRunning = ingestStatus === "running";
      const isActive = isQueued || isRunning;

      let statusBadge;
      if (isQueued) {
        statusBadge = `<span class="badge-status badge-queued" title="${escapeHtml(job?.message || "Queued for background ingestion")}">QUEUED</span>`;
      } else if (isRunning) {
        const stageText = formatStageLabel(job);
        statusBadge = `<span class="badge-status badge-running" title="${escapeHtml(job?.message || "Indexing in progress")}">${escapeHtml(stageText)}</span>`;
      } else if (ingestStatus === "error") {
        const errTitle = job?.error || doc.error || job?.message || "Ingestion failed";
        statusBadge = `<span class="badge-status badge-error" title="${escapeHtml(errTitle)}">FAILED</span>`;
      } else if (doc.is_indexed) {
        statusBadge = `<span class="badge-status badge-indexed">INDEXED</span>`;
      } else {
        statusBadge = `<span class="badge-status badge-unindexed">UNINDEXED</span>`;
      }

      const safeFilename = escapeHtml(doc.filename);
      const safeHash = escapeHtml(doc.doc_hash);
      const safeHashShort = escapeHtml(doc.doc_hash_short);
      const reindexAttr = doc.is_indexed ? "true" : "false";

      let actionBtn;
      if (isActive) {
        const label = isQueued ? "QUEUED" : "INDEXING...";
        actionBtn = `<button class="btn-action" data-file="${safeFilename}" data-reindex="${reindexAttr}" disabled>${label}</button>`;
      } else if (doc.is_indexed) {
        actionBtn = `<button class="btn-action" data-file="${safeFilename}" data-reindex="true">RE-INDEX</button>`;
      } else if (ingestStatus === "error") {
        actionBtn = `<button class="btn-action" data-file="${safeFilename}" data-reindex="false">RETRY</button>`;
      } else {
        actionBtn = `<button class="btn-action" data-file="${safeFilename}" data-reindex="false">INGEST</button>`;
      }

      tr.innerHTML = `
        <td>
          <span class="doc-name">${safeFilename}</span>
          <span class="doc-hash mono" title="${safeHash}">SHA: ${safeHashShort}</span>
        </td>
        <td class="mono">${escapeHtml(String(doc.size_kb))} KB</td>
        <td>${statusBadge}</td>
        <td>${actionBtn}</td>
      `;

      documentTableBody.appendChild(tr);
    });

    documentTableBody.querySelectorAll(".btn-action").forEach(btn => {
      btn.addEventListener("click", () => {
        const filename = btn.getAttribute("data-file");
        const force = btn.getAttribute("data-reindex") === "true";
        ingestDocument(filename, force, btn);
      });
    });
  }

  function ensureJobPolling() {
    if (pollTimer !== null) return;
    pollTimer = setInterval(() => {
      pollIngestionJobs();
    }, 2000);
  }

  function stopJobPolling() {
    if (pollTimer !== null) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function pollIngestionJobs() {
    if (isPollingJobs) return;
    isPollingJobs = true;
    try {
      const res = await fetch("/api/ingest/jobs");
      if (!res.ok) return;
      const payload = await res.json();
      const jobs = payload.jobs || [];

      const activeJobs = jobs.filter(j => j.status === "queued" || j.status === "running");
      const jobsById = new Map(jobs.map(j => [j.job_id, j]));
      const latestByDoc = new Map();
      for (const job of jobs) {
        if (job.doc_hash && !latestByDoc.has(job.doc_hash)) {
          latestByDoc.set(job.doc_hash, job);
        }
        if (job.filename && !latestByDoc.has(`name:${job.filename}`)) {
          latestByDoc.set(`name:${job.filename}`, job);
        }
      }

      let finishedJob = null;
      for (const trackedId of Array.from(activeJobIds)) {
        const tracked = jobsById.get(trackedId);
        if (tracked && tracked.status !== "queued" && tracked.status !== "running") {
          activeJobIds.delete(trackedId);
          finishedJob = tracked;
        }
      }

      activeJobs.forEach(j => activeJobIds.add(j.job_id));

      if (cachedDocuments.length > 0) {
        cachedDocuments = cachedDocuments.map(doc => {
          const byHash = latestByDoc.get(doc.doc_hash);
          const byName = latestByDoc.get(`name:${doc.filename}`);
          const match = byHash || (byName && (byName.status === "queued" || byName.status === "running") ? byName : null);
          if (!match) return doc;
          const nextStatus = (match.status === "queued" || match.status === "running" || match.status === "error")
            ? match.status
            : "indexed";
          return {
            ...doc,
            is_indexed: match.status === "indexed" || match.status === "skipped_duplicate" ? true : doc.is_indexed,
            ingest_status: nextStatus,
            ingest_job: match,
          };
        });
        renderDocumentRows(cachedDocuments);
      }

      if (finishedJob) {
        if (finishedJob.status === "error") {
          setUploadStatus(`${finishedJob.filename}: ${finishedJob.error || finishedJob.message}`, "error");
        } else {
          setUploadStatus(`${finishedJob.filename}: ${finishedJob.message}`, "success");
        }
        await fetchStats();
        await fetchDocuments();
      }

      if (activeJobs.length === 0 && activeJobIds.size === 0) {
        stopJobPolling();
      }
    } catch (err) {
      console.warn("[Telemetry] Failed to poll ingestion jobs:", err);
    } finally {
      isPollingJobs = false;
    }
  }

  // =========================================================================
  // Telemetry & Stats Fetching
  // =========================================================================
  async function fetchStats() {
    try {
      const res = await fetch("/api/stats");
      if (!res.ok) return;
      const data = await res.json();

      statTotalDocs.textContent = data.total_documents || 0;
      statTotalVectors.textContent = (data.total_vectors || 0).toLocaleString();
      const embDevice = (data.embedding_device || "api").toUpperCase();
      statEmbedModel.textContent = `${data.embedding_model || "jina-embeddings-v5-text-small"} [${embDevice}]`;
      if (statRerankerModel) {
        const rrDevice = (data.reranker_device || "api").toUpperCase();
        statRerankerModel.textContent = `${data.reranker_model || "jina-reranker-v3.5"} [${rrDevice}]`;
      }
      statLlmModel.textContent = `${data.llm_provider.toUpperCase()} (${data.llm_model})`;

      systemThreshold = data.confidence_threshold || 0.70;
      statThreshold.textContent = systemThreshold.toFixed(2);
    } catch (err) {
      console.warn("[Telemetry] Failed to load stats:", err);
    }
  }

  // =========================================================================
  // Document Ledger
  // =========================================================================
  async function fetchDocuments() {
    try {
      if (cachedDocuments.length === 0) {
        documentTableBody.innerHTML = `<tr><td colspan="4" class="table-empty mono">Scanning storage repository...</td></tr>`;
      }
      const res = await fetch("/api/documents");
      if (!res.ok) return;
      const docs = await res.json();
      cachedDocuments = docs || [];

      cachedDocuments.forEach(doc => {
        if (doc.ingest_job && (doc.ingest_job.status === "queued" || doc.ingest_job.status === "running")) {
          activeJobIds.add(doc.ingest_job.job_id);
        }
      });

      renderDocumentRows(cachedDocuments);

      if (activeJobIds.size > 0) {
        ensureJobPolling();
      }
    } catch (err) {
      documentTableBody.innerHTML = `<tr><td colspan="4" class="table-empty mono text-red">Error loading ledger: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  async function ingestDocument(filename, forceReindex, buttonElem) {
    const originalText = buttonElem.textContent;
    buttonElem.textContent = "QUEUEING...";
    buttonElem.disabled = true;

    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename, force_reindex: forceReindex })
      });
      let data;
      try {
        data = await res.json();
      } catch (parseErr) {
        data = { message: `HTTP ${res.status}: ${res.statusText}` };
      }

      if (res.ok) {
        if (data.job_id) {
          activeJobIds.add(data.job_id);
          setUploadStatus(data.message || `Queued '${filename}' for background ingestion.`, "active");
          ensureJobPolling();
        }
        await fetchStats();
        await fetchDocuments();
      } else {
        const msg = data.detail || data.message || "Unknown error";
        setUploadStatus(`Ingestion failed for ${filename}: ${msg}`, "error");
        buttonElem.textContent = originalText;
        buttonElem.disabled = false;
      }
    } catch (err) {
      setUploadStatus(`Network error queueing ${filename}: ${err.message}`, "error");
      buttonElem.textContent = originalText;
      buttonElem.disabled = false;
    }
  }

  // =========================================================================
  // Drag and Drop File Upload
  // =========================================================================
  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

  dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      await handleUploadFiles(e.dataTransfer.files);
    }
  });

  fileInput.addEventListener("change", async () => {
    if (fileInput.files.length > 0) {
      await handleUploadFiles(fileInput.files);
      fileInput.value = "";
    }
  });

  async function handleUploadFiles(files) {
    setUploadStatus(`Uploading ${files.length} file(s)...`, "active");
    const errors = [];
    let lastQueuedMsg = "";

    for (const file of files) {
      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch("/api/upload?auto_ingest=true", {
          method: "POST",
          body: formData
        });
        let data = {};
        try {
          data = await res.json();
        } catch (parseErr) {
          data = { detail: `HTTP ${res.status}: ${res.statusText}` };
        }

        if (!res.ok) {
          const errMsg = `${file.name}: ${data.detail || data.message || `HTTP ${res.status}`}`;
          errors.push(errMsg);
          console.error("Upload error:", errMsg);
        } else if (data.job_id) {
          activeJobIds.add(data.job_id);
          lastQueuedMsg = data.message || `Uploaded '${file.name}' and queued for background ingestion.`;
        }
      } catch (err) {
        const errMsg = `${file.name}: ${err.message}`;
        errors.push(errMsg);
        console.error("Upload network error:", err);
      }
    }

    if (errors.length > 0) {
      setUploadStatus(errors.join(" | "), "error");
    } else if (lastQueuedMsg) {
      setUploadStatus(lastQueuedMsg, "active");
    } else {
      setUploadStatus("");
    }

    await fetchStats();
    await fetchDocuments();
    if (activeJobIds.size > 0) {
      ensureJobPolling();
    }
  }

  // =========================================================================
  // Query Console & State Machine Execution
  // =========================================================================
  function formatClockSeconds(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "--";
    return `${(Math.max(0, ms) / 1000).toFixed(2)}s`;
  }

  function setExecutionClock(mode, statusLabel, ttftMs, totalMs) {
    if (!executionTimer) return;
    executionTimer.className = `execution-clock mono is-${mode}`;

    const ttftText = formatClockSeconds(ttftMs);
    const totalText = formatClockSeconds(totalMs);

    if (clockStatus && clockTtft && clockTotal) {
      clockStatus.textContent = statusLabel;
      clockTtft.textContent = ttftText;
      const hasTtft = typeof ttftMs === "number" && Number.isFinite(ttftMs);
      clockTtft.classList.toggle("is-stopped", hasTtft);
      clockTtft.classList.toggle("is-empty", !hasTtft);
      clockTotal.textContent = totalText;
    } else {
      executionTimer.textContent = `${statusLabel} (${ttftText} / ${totalText})`;
    }
  }

  queryForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = queryInput.value.trim();
    if (!question) return;

    submitQueryBtn.disabled = true;
    resetCircuitState();

    // Start stopwatch (first streamed word counter stops on first token; total runs until completion)
    const startTime = performance.now();
    let firstTokenTimeMs = null;
    setExecutionClock("inflight", "IN-FLIGHT", 0, 0);
    const timerInterval = setInterval(() => {
      const elapsedMs = performance.now() - startTime;
      if (firstTokenTimeMs === null) {
        setExecutionClock("inflight", "IN-FLIGHT", elapsedMs, elapsedMs);
      } else {
        setExecutionClock("streaming", "STREAMING", firstTokenTimeMs, elapsedMs);
      }
    }, 50);

    // Set initial triage node active
    if (nodeTriage) {
      nodeTriage.className = "circuit-node active";
      metricTriage.textContent = "CLASSIFYING...";
    }
    nodeRetrieve.className = "circuit-node";
    metricRetrieve.textContent = "STANDBY";
    if (nodeRerank) {
      nodeRerank.className = "circuit-node";
      metricRerank.textContent = "STANDBY";
    }

    let streamedAnswer = "";

    try {
      const res = await fetch("/api/query/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question })
      });

      if (!res.ok) {
        const rawErrText = await res.text();
        let detail = `Query execution failed (HTTP ${res.status}).`;
        if (rawErrText) {
          try {
            const errData = JSON.parse(rawErrText);
            if (errData && errData.detail) {
              detail = typeof errData.detail === "string" ? errData.detail : JSON.stringify(errData.detail);
            }
          } catch {
            detail = rawErrText.trim().slice(0, 300) || detail;
          }
        }
        throw new Error(detail);
      }

      if (!res.body) {
        throw new Error("Streaming response body is unavailable.");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let completed = false;

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });

        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const block = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          const dataLine = block.split("\n").find(line => line.startsWith("data:"));
          if (dataLine) {
            const event = JSON.parse(dataLine.slice(5).trim());
            if (event.event === "token") {
              if (event.token) {
                streamedAnswer += event.token;
                if (firstTokenTimeMs === null && streamedAnswer.trim().length > 0) {
                  firstTokenTimeMs = Math.max(0, performance.now() - startTime);
                  setExecutionClock("streaming", "STREAMING", firstTokenTimeMs, firstTokenTimeMs);
                }
                renderStreamingAnswer(streamedAnswer);
                await new Promise(resolve => requestAnimationFrame(resolve));
              }
            } else if (event.event === "complete") {
              clearInterval(timerInterval);
              renderExecutionTrace(event.trace, firstTokenTimeMs);
              completed = true;
            } else if (event.event === "error") {
              throw new Error(event.detail || "Query execution failed.");
            }
          }
          boundary = buffer.indexOf("\n\n");
        }

        if (done) break;
      }

      clearInterval(timerInterval);
      if (!completed) throw new Error("Query stream ended before completion.");

    } catch (err) {
      clearInterval(timerInterval);
      const errorElapsedMs = Math.max(0, performance.now() - startTime);
      setExecutionClock("error", "EXECUTION ERROR", firstTokenTimeMs, errorElapsedMs);
      const hasPartial = streamedAnswer.trim().length > 0;
      markCircuitError(hasPartial);

      if (hasPartial) {
        renderAnswerText(streamedAnswer);
        const errNotice = document.createElement("p");
        errNotice.className = "mono text-red";
        errNotice.textContent = `ERROR: ${err.message}`;
        outputBody.appendChild(errNotice);
      } else {
        outputBody.classList.remove("is-streaming");
        outputBody.innerHTML = `<p class="mono text-red">ERROR: ${escapeHtml(err.message)}</p>`;
      }
    } finally {
      clearInterval(timerInterval);
      submitQueryBtn.disabled = false;
    }
  });

  function markCircuitError(isPartial) {
    [nodeTriage, nodeRetrieve, nodeRerank, nodeGrade, nodeGenerate, nodeRewrite].forEach(node => {
      if (!node) return;
      if (node.classList.contains("active")) {
        node.classList.remove("active");
        node.classList.add("warn");
      }
      const metric = node.querySelector(".node-metric");
      if (metric && (metric.textContent === "CLASSIFYING..." || metric.textContent === "IN-FLIGHT")) {
        metric.textContent = isPartial ? "INTERRUPTED" : "ERROR";
      }
    });

    if (isPartial && nodeGenerate) {
      nodeGenerate.classList.remove("active");
      nodeGenerate.classList.add("warn");
      if (metricGenerate) {
        metricGenerate.textContent = "STREAM ERROR";
      }
    }

    confidenceReadout.textContent = `0.00 / ${systemThreshold.toFixed(2)} [ERROR]`;
    if (chunksList && chunksList.textContent.trim() === "Fetching chunks...") {
      chunksList.innerHTML = `<div class="chunk-empty mono">Execution interrupted before trace completion.</div>`;
    }
  }

  function resetCircuitState() {
    [nodeTriage, nodeRetrieve, nodeRerank, nodeGrade, nodeGenerate, nodeRewrite].forEach(n => {
      if (n) n.className = "circuit-node";
    });
    if (metricTriage) metricTriage.textContent = "IDLE";
    metricRetrieve.textContent = "IDLE";
    if (metricRerank) metricRerank.textContent = "IDLE";
    metricGrade.textContent = "SCORE: --";
    metricGenerate.textContent = "IDLE";
    metricRewrite.textContent = "RETRY: 0/2";

    setExecutionClock("ready", "READY", null, null);
    gaugeFill.style.width = "0%";
    confidenceReadout.textContent = `0.00 / ${systemThreshold.toFixed(2)} [IN-FLIGHT]`;
    outputBody.classList.remove("is-streaming");
    outputBody.innerHTML = `<p class="mono text-muted">Executing LangGraph reasoning loops...</p>`;
    outputLatency.textContent = "-- ms";
    chunksList.innerHTML = `<div class="chunk-empty mono">Fetching chunks...</div>`;
    chunkBadge.textContent = "0 CHUNKS";
  }

  function renderExecutionTrace(trace, clientFirstTokenMs = null) {
    const totalMs = Number(trace.total_latency_ms ?? 0);
    const hasServerTtft = trace.first_token_latency_ms !== null && trace.first_token_latency_ms !== undefined;
    const ttftMs = hasServerTtft
      ? Number(trace.first_token_latency_ms)
      : (clientFirstTokenMs !== null && clientFirstTokenMs !== undefined
          ? Math.min(Number(clientFirstTokenMs), totalMs)
          : null);
    setExecutionClock("completed", "COMPLETED", ttftMs, totalMs);
    outputLatency.textContent = `${trace.total_latency_ms} ms`;

    // 1. Update Circuit Blocks
    const triageStep = trace.steps_trace ? trace.steps_trace.find(s => s.node === "triage") : null;
    if (nodeTriage) {
      nodeTriage.className = "circuit-node pass";
      metricTriage.textContent = triageStep && triageStep.intent ? triageStep.intent.toUpperCase() : "RESOLVED";
    }

    const scoreVal = trace.confidence_score;
    const isPass = scoreVal >= trace.threshold;

    const isDirect = triageStep && triageStep.intent === "direct";
    if (isDirect) {
      nodeRetrieve.className = "circuit-node";
      metricRetrieve.textContent = "BYPASSED";
      if (nodeRerank) {
        nodeRerank.className = "circuit-node";
        metricRerank.textContent = "BYPASSED";
      }
      nodeGrade.className = "circuit-node pass";
      metricGrade.textContent = "BYPASS (1.00)";
      nodeRewrite.className = "circuit-node branch-node";
      metricRewrite.textContent = "BYPASSED";
      nodeGenerate.className = "circuit-node pass";
      metricGenerate.textContent = "DIRECT ANSWER";
    } else {
      const retStep = trace.steps_trace ? trace.steps_trace.find(s => s.node === "retrieve") : null;
      const rerankStep = trace.steps_trace ? trace.steps_trace.find(s => s.node === "rerank") : null;

      nodeRetrieve.className = "circuit-node pass";
      if (retStep && retStep.details) {
        const match = retStep.details.match(/\d+/);
        metricRetrieve.textContent = match ? `FOUND ${match[0]} CANDIDATES` : `FOUND ${(trace.retrieved_chunks || []).length} CHUNKS`;
      } else {
        metricRetrieve.textContent = `FOUND ${(trace.retrieved_chunks || []).length} CHUNKS`;
      }

      if (nodeRerank) {
        nodeRerank.className = "circuit-node pass";
        if (rerankStep) {
          metricRerank.textContent = `TOP ${(trace.retrieved_chunks || []).length} RESCORED`;
        } else {
          metricRerank.textContent = `TOP ${(trace.retrieved_chunks || []).length} PRUNED`;
        }
      }

      nodeGrade.className = `circuit-node ${isPass ? "pass" : "warn"}`;
      metricGrade.textContent = `SCORE: ${scoreVal.toFixed(2)}`;

      if (trace.retries_count > 0) {
        nodeRewrite.className = "circuit-node branch-node warn";
        metricRewrite.textContent = `RETRY: ${trace.retries_count}/2`;
      } else {
        nodeRewrite.className = "circuit-node branch-node";
        metricRewrite.textContent = "RETRY: 0/2 (NONE)";
      }

      nodeGenerate.className = `circuit-node ${isPass ? "pass" : "warn"}`;
      metricGenerate.textContent = isPass ? "GROUNDED ANSWER" : "REFUSAL TRIGGERED";
    }

    // 2. Animate Confidence Gauge

    const percent = Math.min(100, Math.max(0, scoreVal * 100));
    gaugeFill.style.width = `${percent}%`;
    const statusText = isPass ? "[PASS]" : "[BELOW GATE]";
    confidenceReadout.textContent = `${scoreVal.toFixed(2)} / ${trace.threshold.toFixed(2)} ${statusText}`;

    // 3. Render Grounded Answer with Formatted Citations
    renderAnswerText(trace.final_answer);

    // 4. Render Raw Chunk Inspector
    renderChunks(trace.retrieved_chunks);
  }

  function renderStreamingAnswer(answer) {
    outputBody.classList.add("is-streaming");
    outputBody.textContent = answer;
  }

  function renderAnswerText(answer) {
    outputBody.classList.remove("is-streaming");
    if (!answer) {
      outputBody.innerHTML = `<p class="mono text-muted">No response generated.</p>`;
      return;
    }

    // Render page-based or section-based citations without inventing a default page.
    const citationRegex = /\[Source:\s*([^,\]]+)(?:,\s*(Page|Section)\s*:?\s*([^\]]+))?\]/gi;
    let formatted = escapeHtml(answer).replace(citationRegex, (match, src, kind, value) => {
      const detail = kind && value
        ? ` [${kind.toLowerCase() === "page" ? "p. " : "section: "}${value.trim()}]`
        : "";
      return `<span class="citation-pill mono" title="${match}">⚲ ${src.trim()}${detail}</span>`;
    });

    // Convert newlines to paragraphs
    const paragraphs = formatted.split("\n\n").map(p => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
    outputBody.innerHTML = paragraphs;
  }

  function renderChunks(chunks) {
    const list = chunks || [];
    chunkBadge.textContent = `${list.length} CHUNKS`;

    if (list.length === 0) {
      chunksList.innerHTML = `<div class="chunk-empty mono">No chunks retrieved for this query.</div>`;
      return;
    }


    chunksList.innerHTML = "";
    chunks.forEach((c, idx) => {
      const cosineStr = c.score !== null && c.score !== undefined ? `Cosine: ${c.score.toFixed(4)}` : "Cosine: N/A";
      const rerankStr = c.rerank_score !== null && c.rerank_score !== undefined ? ` | Rerank: ${c.rerank_score.toFixed(4)}` : "";
      const pageStr = (c.page_numbers && c.page_numbers.length) ? ` (Pages: [${c.page_numbers.join(", ")}])` : "";

      const card = document.createElement("div");
      card.className = "chunk-card";
      card.innerHTML = `
        <div class="chunk-meta-bar">
          <span>#${idx + 1} | ${escapeHtml(c.source_file)}${pageStr}</span>
          <div>
            <span class="text-ice">${cosineStr}</span>
            <span class="text-emerald mono font-bold">${rerankStr}</span>
          </div>
        </div>
        <div class="chunk-text mono">${escapeHtml(c.text)}</div>
      `;
      chunksList.appendChild(card);
    });
  }

  function escapeHtml(str) {
    if (!str) return "";
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Bind refresh
  refreshDocsBtn.addEventListener("click", () => {
    fetchStats();
    fetchDocuments();
  });

  // Initial Load
  fetchStats();
  fetchDocuments();
});
