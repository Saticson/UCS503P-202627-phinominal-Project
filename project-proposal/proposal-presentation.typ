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
  #text(size: 28pt, weight: "bold")[Sukio: A Marketplace for Machine Learning Solutions]
  #v(0.4cm)
  #text(size: 16pt, fill: rgb("#475569"))[UCS503P Project Proposal Presentation]
  #v(0.8cm)
  #text(size: 13pt)[Keshav Juneja (1024030692) | Satwik Sinha (1024030699) — Group 3CSED]
  #v(0.2cm)
  #text(size: 12pt, fill: rgb("#64748B"))[Thapar Institute of Engineering and Technology, Patiala]
]

#slide("Problem Statement & Motivation")[
  - Small engineering teams and students face high friction adopting ML: data cleaning, model selection, hyperparameter tuning, and deployment require specialized expertise.
  - Existing AutoML tools stop at raw leaderboards without connecting users to pre-verified models or domain experts.
  - **Goal:** Minimize **Time-to-Value (TTV)** and **Time-to-Shortlist (TTS < 60s)** via a unified **Build — Buy — Hire** funnel.
]

#slide("Proposed 3-Tier Solution Architecture")[
  1. **Build (AutoML Studio):** Upload CSV/Excel, run automated schema & leakage diagnostics, train ensemble baselines, inspect SHAP attributions.
  2. **Buy (Solutions Catalog):** Browse verified pre-trained models across Tabular, Vision, and NLP with benchmark metrics and artifact downloads.
  3. **Hire (Commission Board):** Escalate custom latency/domain requirements to verified ML engineers via scoped RFPs and proposal bids.
]

#slide("Technology Stack & Project Plan")[
  - **Control Plane:** Java 21, Spring Boot 3.3.4, Thymeleaf, HTMX (zero client-side build step).
  - **Data & Persistence:** Apache POI 5.2, H2 (local dev), PostgreSQL 16 (production), local artifact storage.
  - **ML & XAI:** Smile 3.0, ONNX Runtime, Optuna/SHAP (optional Python microservice).
  - **Milestones:** Weeks 1–4 Foundation → Weeks 5–6 Prototype → Weeks 7–10 Marketplace, Hire & SOTA XAI.
]
