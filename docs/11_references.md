# References & course mapping
## Course materials (local; do not upload slides)
- course-introduction.pptx: CRISP-DM, learning outcomes.
- data-understanding.pdf / Data-understanding-vi.pdf: data types, EDA, distributions.
- Lect 4 data-preprocessing-and-preparation.pdf: cleaning, transformations, feature representation.
- distance-and-similarity.pptx / Lect 5 distance-and-similarity_vi.pdf: distances, similarity; ItemCF/Content.
- data-clustering (part I).pptx / (part II).pptx: exploratory user clustering (not standalone recommender).
- association-pattern-mining.pptx / Slide bài giảng Khai_phá_mẫu_kết_hợp.pdf: frequent patterns, FP-Growth, support/confidence/lift.
- recommender-systems.pptx slides 4–6 prediction vs ranking; 39–49 user-neighborhood; 51–58 item neighborhoods; 64 dimensionality reduction; 66 graph. Apply concepts, not claim exact BPR/LightGCN in slides.
## Papers (starting reading list, not an exhaustive survey)
- R1 Sarwar et al. (2001), Item-based Collaborative Filtering Recommendation Algorithms. https://doi.org/10.1145/371920.372071
- R2 Rendle et al. (2009), BPR: Bayesian Personalized Ranking from Implicit Feedback. https://proceedings.mlr.press/r7/rendle09a.html
- R3 Steck (2019), Embarrassingly Shallow Autoencoders for Sparse Data. https://arxiv.org/abs/1905.03375
- R4 He et al. (2020), LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. https://arxiv.org/abs/2002.02126
- R5 Han et al. (2000), Mining Frequent Patterns without Candidate Generation. https://doi.org/10.1145/342009.335372
- R6 Anelli et al. (2022), Top-N Recommendation Algorithms: A Quest for the State-of-the-Art. https://arxiv.org/abs/2203.01155
- R7 GroupLens dataset README links in 03_datasets.md.
- R8 Ji et al. (2022), A Critical Study on Data Leakage in Recommender System Offline Evaluation. https://arxiv.org/abs/2010.11060
- R9 Lops, de Gemmis, Semeraro, Content-based Recommender Systems: State of the Art and Trends. https://doi.org/10.1007/978-0-387-85820-3_3
- R10 Abdollahpouri et al. (2019), Managing Popularity Bias in Recommender Systems with Personalized Re-ranking. https://arxiv.org/abs/1901.07555
- R11 Han et al. (2004), Mining Frequent Patterns without Candidate Generation: A Frequent-Pattern Tree Approach (extended FP-Growth paper). https://hanj.cs.illinois.edu/pdf/dami04_fptree.pdf
Read source fully before implementation; record exact formula/table and protocol. R6 uses its own preprocessing and evaluation; numbers not target claims. Find additional content-based sources and recent fair-evaluation papers during method research. Track URL/DOI, year, contribution, dataset, split, metrics, code/license, limitations in method note.
