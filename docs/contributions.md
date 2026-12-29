# Contributions and attribution

## Individual Contributions

**Nguyễn Tiến Đạt — Lead Researcher & System Developer**

- Built the Ubuntu lab and deployed Docker and SELKS.
- Integrated DGA detection into the DNS monitoring pipeline.
- Collected, preprocessed, and validated the research datasets.
- Fine-tuned the inherited CNN-LSTM across V1, V2, and V3.
- Evaluated candidates, selected thresholds, and verified the frozen model.
- Developed the monitoring interface and Kibana dashboards.
- Conducted experiments and analyzed detection performance.
- Prepared the research manuscript and graduation thesis.

[Nguyễn Tiến Đạt](https://github.com/fit-tiendat) maintains this repository. This account of his work does not exclude contributions by other team members or establish ownership of their work.

## Team, upstream, and publication credits

| Area | Credit and scope |
| --- | --- |
| HCRiffin upstream | The project inherits the CNN-LSTM design, a character encoder and the Legacy starting model. The [upstream notice](../LICENSES/HCRiffin_MIT_LICENSE.txt) is preserved. Weights are private. |
| Network stack | SELKS, Scirius, Suricata, Logstash, Elasticsearch and Kibana are upstream systems. The selected source illustrates integration with that stack. |
| Research team | Dataset preparation and exclusion rules, fine-tuning experiments, loss weighting, candidate and policy selection, frozen evaluation and work on the monitoring pipeline. |
| AI assistance | The project records AI assistance with implementation, review, documentation, submission tools and packaging. The offline CLI is a submission helper. It did not produce the historical training results. |
| Publication preparation | New prose, redacted extracts, the curated source map and an independent byte verifier were prepared with Codex assistance. |

The [model history](model-evolution.md) separates experiment order from the origin of the weights. The [component notices](../THIRD_PARTY_NOTICES.txt) identify the scope of the inherited license. The research team retained the existing architecture and encoder. Its work included group weighting, comparative fine-tuning, the frozen decision rule and the DNS query processing workflow.

## Rights in this edition

The [project license](../LICENSE.md) covers only material its rights holders have authorized. The references to a local copy and license status in the [preserved notices](../THIRD_PARTY_NOTICES.txt) describe the earlier review copy. The inherited MIT terms and other third-party rights remain in effect.

## Academic reference

haphuong do, DAT NGUYEN, BINH NGUYEN. [HUẤN LUYỆN TINH CHỈNH CNN–LSTM VỚI TRỌNG SỐ CÂN BẰNG THEO NHÓM ĐỂ PHÁT HIỆN TÊN MIỀN DGA TRONG GIÁM SÁT DNS](https://ssrc.fit.iuh.edu.vn/conf/article/view/496). *Hội thảo SSRC lần 2 năm 2026*, FIT.IUH, volume 2, issue 2, article 496. Published 9 December 2026.

The link points to the official conference abstract. The citation preserves the spelling and order shown by the venue. It identifies the authors of that publication. Academic authorship, repository maintenance, and rights in individual contributions are distinct. The conference abstract covers the research described there. The repository also documents engineering work beyond its scope.
