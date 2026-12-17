# AI Learning Notes

Learning exercises in statistics, classical ML, neural networks and NLP. These
files document algorithm understanding; they are not independently evaluated
production projects. Representative tested work belongs in the other five projects.

## Contents and approach

- learning_code: regression/classification, clustering and validation.
- DL_learning: tensor/autograd exercises, ANN, CNN and RNN.
- NLP: tokenization, embeddings and Word2Vec.

For supervised learning, empirical risk is `R_hat(f)=n^-1 Σ_i L(f(x_i),y_i)`.
Estimate generalization with independent held-out observations; temporal and
biological dependence require the corresponding blocked/grouped designs.
Normalization and feature fitting must occur inside the training partition.

No shared dataset or uniform experiment protocol exists across historical notes.
Run individual exercises only after inspecting their dependencies, paths and data
requirements. Do not present old logs/checkpoints as newly reproduced results.
Personal paths and potential identifiers must be reviewed before exporting notes.

Next: extract topic-specific explanations, minimal self-contained examples and
references; link to validated projects instead of duplicating their code or data.
