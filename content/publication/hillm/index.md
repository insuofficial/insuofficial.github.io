---
title: 'HiLLM: Heterogeneous CPU–GPU Inference for Interactive MoE LLM Serving on Local Systems'

# Authors
# If you created a profile for a user (e.g. the default `admin` user), write the username (folder name) here
# and it will be replaced with their full name and linked to their profile.
authors:
  - admin
  - Seungchan Lee
  - Joon-Sung Yang

# Author notes (optional)
# author_notes:
#   - 'Equal contribution'
#   - 'Equal contribution'

date: '2026-07-08T00:00:00Z'
doi: ''

# Schedule page publish date (NOT publication's date).
publishDate: '2026-07-08T00:00:00Z'

# Publication type.
# Accepts a single type but formatted as a YAML list (for Hugo requirements).
# Enter a publication type from the CSL standard.
publication_types: ['paper-conference']

# Publication name and optional abbreviated publication name.
publication: 2026 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)
publication_short: 2026 59th IEEE/ACM International Symposium on Microarchitecture (MICRO)

abstract: 'Scaling large language models (LLMs) with mixture-of-experts (MoE) architectures enables massive model capacity without a proportional increase in per-token computation. However, serving large MoE LLMs on local CPU–GPU systems remains challenging when the expert weights exceed the memory capacity of a single GPU, in which inactive experts must reside in host memory, making PCIe transfers, expert caching, and CPU–GPU scheduling critical performance bottlenecks. In this paper, we present HiLLM, a heterogeneous CPU–GPU inference framework for GPU-memory-constrained local MoE serving. HiLLM jointly manages expert residency, prefetching, and execution placement through an expert-cache architecture, an LTR replacement policy, and asynchronous prefetching with partial expert transfers. HiLLM further uses runtime scheduling and expert sharding to balance CPU execution with PCIe/GPU execution and shorten critical paths. Across diverse MoE LLMs and local CPU–GPU platforms, HiLLM improves throughput over HybriMoE by 1.17× on average and up to 1.43×.'

# Summary. An optional shortened abstract.
summary: ''

tags: []

# Display this page in the Featured widget?
featured: false

# Custom links (uncomment lines below)
# links:
# - name: Custom Link
#   url: http://example.org

url_pdf: ''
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
