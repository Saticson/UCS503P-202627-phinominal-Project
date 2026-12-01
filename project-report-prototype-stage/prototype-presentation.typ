#set page(paper: "presentation-16-9", margin: 1.8cm, fill: rgb("#FFFFFF"))
#set text(font: "Segoe UI", size: 14pt, fill: rgb("#0F172A"))

#let slide(title, body) = {
  pagebreak(weak: true)
  block(width: 100%, below: 0.6cm, stroke: (bottom: 1.5pt + rgb("#2563EB")), inset: (bottom: 6pt))[
    #text(size: 20pt, weight: "bold", fill: rgb("#0F172A"))[#title]
  ]
  body
}

#align(center + horizon)[
  #text(size: 28pt, weight: "bold")[Sukio: Prototype Stage Presentation]
  #v(0.4cm)
  #text(size: 16pt, fill: rgb("#475569"))[Realization & Empirical Validation of the AutoML Build Engine]
  #v(0.8cm)
  #text(size: 13pt)[Keshav Juneja (1024030692) | Satwik Sinha (1024030699) — Group 3CSED]
]

#slide("Prototype Scope: The Build Funnel")[
  - **Dataset Ingestion (`/datasets`):** CSV and Excel (`.xlsx`, `.xls`) parsing via Apache POI + 5 one-click benchmarks (`titanic`, `iris`, `mnist`, `california_housing`, `diabetes`).
  - **Quality & Leakage Diagnostics:** Automated missingness checks, duplicate flagging, and composite quality scoring.
  - **AutoML Training Studio (`/training`):** Async job execution (`@Async`) with live HTMX status polling.
  - **Leaderboard & Sandbox (`/models`, `/predict`):** Ranked candidate models, SHAP attributions, and real-time inference.
]

#slide("Control Plane Architecture")[
  - **Server-Driven UI:** Thymeleaf + HTMX delivers partial HTML swaps without Webpack/React build overhead.
  - **Zero-Dependency Local Mode:** `application-local.yml` runs on H2 in-memory DB + embedded ML fallback on port `8000`.
  - **Storage Tier:** Persists uploaded datasets, serialized model artifacts, and quality reports under `./storage/`.
]

#slide("Prototype Verification & TTS Results")[
  - **Time-to-Shortlist (TTS):** Median TTS <= 3.95s, well within the <= 60s target.
  - **Automated QA:** Playwright E2E test battery covering dataset ingestion, AutoML training, leaderboard ranking, and live prediction.
  - **Next Stage:** Expand into the **Buy** (Marketplace + ONNX Vision) and **Hire** (Expert Commission RFP) funnels with Smile 3.0 & XAI.
]
