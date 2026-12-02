(function () {
  const DATA_URL = "../data/problems.json";

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMath(el) {
    if (typeof window.renderMathInElement === "function" && el) {
      window.renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
          { left: "\\[", right: "\\]", display: true }
        ],
        throwOnError: false
      });
    }
  }

  function statusBadge(p) {
    if (p.status === "solved") {
      return '<span class="badge badge-solved">✓ SOLVED · Lean 4 Verified</span>';
    }
    if (p.leanStatus === "formalized") {
      return '<span class="badge badge-formalized">OPEN · Lean 4 Ready</span>';
    }
    return '<span class="badge badge-drafting">OPEN · Drafting Lean 4</span>';
  }

  function trackBadge(p) {
    const label = p.track === "Safety" ? "Safety & Interp" : `${p.track} Theory`;
    return `<span class="badge badge-${escapeHtml(p.track)}">${escapeHtml(label)}</span>`;
  }

  async function initIndex(problems) {
    const listEl = document.getElementById("problem-list");
    if (!listEl) return;

    const total = problems.length;
    const solved = problems.filter((p) => p.status === "solved").length;
    const formal = problems.filter((p) => p.statementPath).length;
    document.getElementById("stat-total").textContent = total;
    document.getElementById("stat-solved").textContent = solved;
    document.getElementById("stat-formal").textContent = `${formal} / ${total}`;

    let currentTrack = "ALL";
    let currentStatus = "ALL";
    let query = "";

    function matches(p) {
      if (currentTrack !== "ALL" && p.track !== currentTrack) return false;
      if (currentStatus === "solved" && p.status !== "solved") return false;
      if (currentStatus === "formalized" && !(p.status === "open" && p.leanStatus === "formalized")) return false;
      if (currentStatus === "drafting" && p.leanStatus !== "drafting") return false;
      if (query) {
        const hay = `${p.code} ${p.title} ${p.shortTitle} ${p.subtrack} ${p.source} ${p.summary}`.toLowerCase();
        if (!hay.includes(query)) return false;
      }
      return true;
    }

    function draw() {
      const filtered = problems.filter(matches);
      if (!filtered.length) {
        listEl.innerHTML = '<div class="empty-state">No problems match the current filter.</div>';
        return;
      }
      listEl.innerHTML = filtered
        .map((p) => {
          const solvedCls = p.status === "solved" ? " is-solved" : "";
          return `
            <a class="problem-card${solvedCls}" href="problem.html?id=${encodeURIComponent(p.id)}">
              <div class="card-meta">
                <span class="code-id">${escapeHtml(p.code)}</span>
                ${trackBadge(p)}
                ${statusBadge(p)}
                <span class="subtrack">${escapeHtml(p.subtrack)}</span>
              </div>
              <h2 class="card-title">${escapeHtml(p.title)}</h2>
              <p class="card-summary">${escapeHtml(p.summary)}</p>
              <div class="card-footer">
                <span>Source: ${escapeHtml(p.source)}</span>
                <span class="card-arrow">Inspect Statement &amp; Lean 4 →</span>
              </div>
            </a>
          `;
        })
        .join("");
      renderMath(listEl);
    }

    document.querySelectorAll("#track-filters .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#track-filters .filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentTrack = btn.dataset.track;
        draw();
      });
    });

    document.querySelectorAll("#status-filters .filter-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#status-filters .filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentStatus = btn.dataset.status;
        draw();
      });
    });

    const searchInput = document.getElementById("search-input");
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        query = e.target.value.trim().toLowerCase();
        draw();
      });
    }

    draw();
  }

  async function initDetail(problems) {
    const root = document.getElementById("problem-detail");
    if (!root) return;

    const params = new URLSearchParams(window.location.search);
    const id = params.get("id");
    const p = problems.find((item) => item.id === id) || problems[0];

    if (!p) {
      root.innerHTML = '<div class="empty-state">Problem not found.</div>';
      return;
    }

    document.title = `${p.code}: ${p.shortTitle} — Yiyuan's ML Open Problems`;

    let leanCode = null;
    if (p.statementPath) {
      try {
        const res = await fetch(`../${p.statementPath}`);
        if (res.ok) leanCode = await res.text();
      } catch (_) {
        leanCode = null;
      }
    }

    const statementParagraphs = (p.statementTex || "")
      .split("\n")
      .map((line) => `<p style="margin: 0 0 10px;">${escapeHtml(line)}</p>`)
      .join("");

    const solLinks = [];
    if (p.solution) {
      if (p.solution.doiUrl) {
        solLinks.push(`<a class="btn-outline" href="${escapeHtml(p.solution.doiUrl)}" target="_blank">Zenodo Preprint DOI: ${escapeHtml(p.solution.doi)}</a>`);
      }
      if (p.solution.repoUrl) {
        solLinks.push(`<a class="btn-outline" href="${escapeHtml(p.solution.repoUrl)}" target="_blank">Companion GitHub Repo</a>`);
      }
      if (p.solution.prUrl) {
        solLinks.push(`<a class="btn-outline" href="${escapeHtml(p.solution.prUrl)}" target="_blank">Verified Proof PR</a>`);
      }
      if (p.proofPath) {
        solLinks.push(`<a class="btn-outline" href="../${escapeHtml(p.proofPath)}" target="_blank">View Lean 4 Proof File</a>`);
      }
    }

    const solutionHtml = p.solution
      ? `
        <section class="solution-banner">
          <h2>✓ Machine-Verified Solution (Lean ${escapeHtml(p.solution.leanVersion)}) · Submissions Locked</h2>
          <div class="solution-meta">
            <div><strong>Solver:</strong> ${escapeHtml(p.solution.solver)}</div>
            <div><strong>Verified:</strong> ${escapeHtml(p.solution.date)}</div>
            <div><strong>Axioms:</strong> <code>[${escapeHtml(p.solution.axioms.join(", "))}]</code></div>
          </div>
          <p style="margin: 10px 0 0; font-size: 13.5px; color: var(--solved-fg);">
            This problem has been merged and kernel-verified on <code>main</code>. New or duplicate proof PRs for this problem are permanently closed and automatically rejected by CI.
          </p>
          ${solLinks.length ? `<div class="solution-links">${solLinks.join("")}</div>` : ""}
        </section>
      `
      : "";

    const proofSkeleton =
      p.status === "open" && p.statementModule && p.targetDecl
        ? `-- Proof submission for ${p.id}\n-- Credit: @<your-github-handle>\nimport ${p.statementModule}\n\ntheorem MLOpen.solution : type_of% @${p.targetDecl} := by\n  sorry\n`
        : null;

    const skeletonHtml = proofSkeleton
      ? `
        <section class="detail-section">
          <h2>Submit a Machine-Verifiable Proof PR</h2>
          <p style="margin: 0 0 12px; color: var(--ink-muted); font-size: 14px;">
            Create a single new file at <code>proofs/${escapeHtml(p.id)}.lean</code> (do not modify <code>statements/${escapeHtml(p.id)}.lean</code>), verify locally via <code>bash tools/check.sh ${escapeHtml(p.id)}</code>, and open a PR to <code>main</code>. For a counterexample/refutation, prove <code>theorem MLOpen.disproof : ¬ (type_of% @${escapeHtml(p.targetDecl)})</code>. Once a verified proof is merged, submissions for this problem are permanently locked.
          </p>
          <div class="code-header">
            <span>proofs/${escapeHtml(p.id)}.lean (skeleton)</span>
            <button class="copy-btn" id="copy-skel-btn">Copy Skeleton</button>
          </div>
          <pre class="code-block"><code>${escapeHtml(proofSkeleton)}</code></pre>
        </section>
      `
      : "";

    const leanSection = leanCode
      ? `
        <section class="detail-section">
          <h2>Lean 4 Formal Statement</h2>
          <p style="margin: 0 0 12px; color: var(--ink-muted); font-size: 14px;">
            Pinned to <code>Lean 4.33.1</code> + Mathlib (module <code>${escapeHtml(p.statementModule || "")}</code>, target <code>${escapeHtml(p.targetDecl || "")}</code>).${p.status === "solved" ? " This problem is solved and locked on <code>main</code>." : ` Check locally via <code>bash tools/check.sh --statement ${escapeHtml(p.id)}</code>.`}
          </p>
          <div class="code-header">
            <span>${escapeHtml(p.statementPath)}</span>
            <button class="copy-btn" id="copy-lean-btn">Copy Lean 4</button>
          </div>
          <pre class="code-block" id="lean-code-pre"><code>${escapeHtml(leanCode)}</code></pre>
        </section>
        ${skeletonHtml}
      `
      : `
        <section class="detail-section">
          <h2>Lean 4 Formalization Status</h2>
          <p style="margin: 0; color: var(--ink-muted);">
            This problem is currently in <strong>Drafting Lean 4</strong> status. Contributions proposing a clean Mathlib-idiomatic statement PR are welcome—see <a href="join.txt">join.txt</a>.
          </p>
        </section>
      `;

    root.innerHTML = `
      <div class="breadcrumb"><a href="index.html">Problems</a> / <span>${escapeHtml(p.code)}</span></div>
      <div class="detail-header">
        <div class="card-meta">
          <span class="code-id">${escapeHtml(p.code)}</span>
          ${trackBadge(p)}
          ${statusBadge(p)}
          <span class="subtrack">${escapeHtml(p.subtrack)} · ${escapeHtml(p.difficulty)}</span>
        </div>
        <h1>${escapeHtml(p.title)}</h1>
        <div class="detail-source">
          Primary source: <a href="${escapeHtml(p.sourceUrl)}" target="_blank">${escapeHtml(p.source)}</a>
        </div>
      </div>

      ${solutionHtml}

      <section class="detail-section">
        <h2>Mathematical Statement</h2>
        <div class="statement-box">${statementParagraphs}</div>
      </section>

      <div class="two-col">
        <section class="detail-section">
          <h2>Why It Matters</h2>
          <p style="margin: 0; color: var(--ink-muted);">${escapeHtml(p.whyItMatters)}</p>
        </section>
        <section class="detail-section">
          <h2>What Is Known</h2>
          <p style="margin: 0; color: var(--ink-muted);">${escapeHtml(p.whatIsKnown)}</p>
        </section>
      </div>

      <section class="detail-section">
        <h2>${p.status === "solved" ? "Resolution & Remaining Questions" : "What Remains Open (Exact Gap)"}</h2>
        <p style="margin: 0; color: var(--ink-muted);">${escapeHtml(p.whatRemainsOpen)}</p>
      </section>

      ${leanSection}
    `;

    renderMath(root);

    const copyBtn = document.getElementById("copy-lean-btn");
    if (copyBtn && leanCode) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(leanCode);
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = "Copy Lean 4"), 1500);
        } catch (_) {
          copyBtn.textContent = "Copy failed";
        }
      });
    }

    const copySkelBtn = document.getElementById("copy-skel-btn");
    if (copySkelBtn && proofSkeleton) {
      copySkelBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(proofSkeleton);
          copySkelBtn.textContent = "Copied!";
          setTimeout(() => (copySkelBtn.textContent = "Copy Skeleton"), 1500);
        } catch (_) {
          copySkelBtn.textContent = "Copy failed";
        }
      });
    }
  }

  async function boot() {
    try {
      const res = await fetch(DATA_URL);
      const problems = await res.json();
      if (document.getElementById("problem-list")) {
        await initIndex(problems);
      } else if (document.getElementById("problem-detail")) {
        await initDetail(problems);
      }
    } catch (err) {
      const el = document.getElementById("problem-list") || document.getElementById("problem-detail");
      if (el) {
        el.innerHTML = `<div class="empty-state">Failed to load problems.json. Serve this repository over HTTP (e.g. <code>python3 -m http.server</code>).</div>`;
      }
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    // Wait briefly for deferred KaTeX scripts if needed
    if (typeof window.renderMathInElement === "function") {
      boot();
    } else {
      window.addEventListener("load", boot, { once: true });
    }
  });
})();
