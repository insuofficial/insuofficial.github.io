---
title: 'CAPA: Convertibility-Aware Mixed-Precision Accelerator for Asymmetric GEMM in Weight-Only Quantized LLMs'

# Authors
# If you created a profile for a user (e.g. the default `admin` user), write the username (folder name) here
# and it will be replaced with their full name and linked to their profile.
authors:
  - Jihyun Moon
  - admin
  - Seungchan Lee
  - Joon-Sung Yang

# Author notes (optional)
# author_notes:
#   - 'Equal contribution'
#   - 'Equal contribution'

date: '2025-07-28T00:00:00Z'
doi: '10.1145/3770743.3804335'

# Schedule page publish date (NOT publication's date).
publishDate: '2026-07-08T00:00:00Z'

# Publication type.
# Accepts a single type but formatted as a YAML list (for Hugo requirements).
# Enter a publication type from the CSL standard.
publication_types: ['paper-conference']

# Publication name and optional abbreviated publication name.
publication: 2026 63rd ACM/IEEE Design Automation Conference (DAC)
publication_short: 2026 63rd ACM/IEEE Design Automation Conference (DAC)

abstract: 'Weight-only quantized large language models (LLMs) have emerged as a standard paradigm for memory-efficient deployment, motivating mixed-precision (FP-INT) arithmetic between integer (INT) quantized weights (Qweights) and floating-point (FP) activations. While FP–INT GEMM accelerators facilitate their execution, prior designs incur high accumulation overheads, underutilize the parallelism of low-precision Qweights, and lack versatility. To address this, we propose CAPA, a convertibility-aware accelerator optimized for asymmetric GEMM, where operands exhibit significant bit-wise precision differences. We introduce Hybrid Delta Block Floating Point (HDBFP), a novel format that converts FP activations to INT while preserving accuracy, thereby maximizing the efficiency of INT-based processing elements (PEs). In addition, our data decomposition scheme significantly enhances computation parallelism for low-precision Qweights within a unified hardware datapath. Together, the CAPA architecture ensures full versatility across common FP16/BF16–INT8/INT4 combinations. Extensive evaluations show that CAPA maintains high accuracy comparable to a GPU baseline across language evaluation benchmarks, improving area efficiency by 3.98× and power efficiency by 4.38× over the FP–FP baseline.'

# Summary. An optional shortened abstract.
summary: ''

tags: []

# Display this page in the Featured widget?
featured: true

# Custom links (uncomment lines below)
# links:
# - name: Custom Link
#   url: http://example.org

url_pdf: 'https://dl.acm.org/doi/epdf/10.1145/3770743.3804335'
url_code: ''
url_dataset: ''
url_poster: ''
url_project: ''
url_slides: ''
url_source: ''
url_video: ''

# Featured image
# To use, add an image named `featured.jpg/png` to your page's folder.
# image:
  # caption: ''
  # focal_point: ''
  # preview_only: false

# Associated Projects (optional).
#   Associate this publication with one or more of your projects.
#   Simply enter your project's folder or file name without extension.
#   E.g. `internal-project` references `content/project/internal-project/index.md`.
#   Otherwise, set `projects: []`.
projects: []
  # - 'exampel'

# Slides (optional).
#   Associate this publication with Markdown slides.
#   Simply enter your slide deck's filename without extension.
#   E.g. `slides: "example"` references `content/slides/example/index.md`.
#   Otherwise, set `slides: ""`.
slides: ''
---

<!-- {{% callout note %}}
Click the _Cite_ button above to demo the feature to enable visitors to import publication metadata into their reference management software.
{{% /callout %}}

{{% callout note %}}
Create your slides in Markdown - click the _Slides_ button to check out the example.
{{% /callout %}}

Add the publication's **full text** or **supplementary notes** here. You can use rich formatting such as including [code, math, and images](https://docs.hugoblox.com/content/writing-markdown-latex/). -->
