#set page(paper: "presentation-16-9", margin: 1.6cm, fill: rgb("#FFFFFF"))
#set text(font: "Segoe UI", size: 13.5pt, fill: rgb("#0F172A"))

#let slide(title, body) = {
  pagebreak(weak: true)
  block(width: 100%, below: 0.5cm, stroke: (bottom: 1.5pt + rgb("#2563EB")), inset: (bottom: 6pt))[
    #text(size: 19pt, weight: "bold", fill: rgb("#0F172A"))[#title]
  ]
  body
}

#align(center + horizon)[
  #text(size: 28pt, weight: "bold")[Sukio: ML Solutions Marketplace & AutoML Platform]
  #v(0.4cm)
  #text(size: 16pt, fill: rgb("#475569"))[UCS503P Final Project Presentation]
  #v(0.8cm)
  #text(size: 13pt)[Keshav Juneja (1024030692) | Satwik Sinha (1024030699) — Group 3CSED]
  #v(0.2cm)
  #text(size: 12pt, fill: rgb("#64748B"))[Thapar Institute of Engineering and Technology, Patiala]
]

#slide("1. Introduction")[
  - **Sukio** is a full-stack Machine Learning ecosystem engineered for **UCS503P Software Engineering**.
  - Unifies three operational workflows in one server-driven platform:
    1. **Build:** Automated tabular & multimodal modeling with explainability.
    2. **Buy:** Curated marketplace of verified pre-trained models with artifact downloads.
    3. **Hire:** Scoped expert commission board with competitive proposal bidding.
  - **Primary Metric:** Time-to-Value (TTV) / Time-to-Shortlist (TTS <= 60s).
]

#slide("2. Background")[
  - Modern ML adoption requires orchestrating heterogeneous tools: spreadsheet/CSV parsers, feature encoders, tree ensembles, neural runtimes (ONNX), and explainability libraries (SHAP, Conformal Prediction, DiCE).
  - Traditional platforms separate AutoML experimentation from model marketplaces and freelance commissioning, forcing teams to rebuild pipelines from scratch.
  - Sukio consolidates these onto a **Java 21 / Spring Boot 3.3.4** control plane with **Thymeleaf + HTMX**, backed by **Smile 3.0**, **Microsoft ONNX Runtime**, and **H2 / PostgreSQL 16**.
]

#slide("3. Problem Statement")[
  - **Fragmented Tooling:** Student developers and small teams waste days wiring data ingestion, model training, and inference endpoints.
  - **Opaque Predictions:** Standard AutoML outputs point predictions without calibrated uncertainty guarantees or actionable recourse.
  - **Dead-End Baselines:** When a baseline model falls short on domain or edge latency constraints, users have no seamless path to acquire verified models or hire specialists.
]

#slide("4. Your Solution")[
  - **Embedded Java ML Engine (Smile 3.0):** Atomic `PipelineBundle` DAG fusing imputation, categorical encoding, and ensemble scoring—zero Python/Docker dependency required.
  - **Multimodal Inference (`/predict`):** Tabular JSON scoring, **ONNX Runtime** Computer Vision inference, and NLP Text Saliency.
  - **SOTA Explainability & Data-Centric AI:** Split Conformal Prediction Sets (90% finite-sample coverage), Actionable Counterfactual Recourse (DiCE), and Confident Learning label-noise detection.
  - **Buy & Hire Funnels (`/marketplace`, `/hire`):** 8 verified seeded listings, `.onnx`/`.bin` downloads, and multi-bidder RFP commissions.
]

#slide("5. Results")[
  - **Time-to-Shortlist (TTS):** Median baseline leaderboard generation in **<= 3.95s** (well under the 60s target).
  - **Automated Verification:** 7 Playwright integration suites covering datasets, AutoML training, leaderboard/SHAP, live prediction, marketplace, ONNX vision, hire RFP bidding, and SOTA XAI.
  - **Architecture & Deliverables:** 8 UML diagrams, Gantt schedule (W1–W10), Test Cases specification, LaTeX reports, and live deployed control plane on port `8000`.
]
