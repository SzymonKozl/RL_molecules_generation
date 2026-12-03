A custom Gymnasium-compatible sequential SMILES token-generation MDP pre-trained on ZINC-250k, paired with fast cheminformatics and bioactivity reward oracles from RDKit and Therapeutics Data Commons (TDC) for multi-objective property optimization (Logp, QED, Synthetic Accessibility, and target binding affinity such as GSK3B/JNK3).

What you will implement, and what you will measure

Plaintext

We will implement a Stack-Augmented GRU generator pre-trained on ZINC-250k and train it with REINFORCE under three multi-objective schemes: a static weighted- sum baseline, MoleGuLAR's fixed-period alternating rewards, and our extension combining adaptive (least-satisfied objective) reward scheduling with KL- divergence regularization toward the prior. Across 5 random seeds under an equal episode budget, we will measure and compare the multi-objective Joint Success Rate (% of molecules simultaneously meeting all target thresholds), mean target property scores, Validity, Uniqueness, Novelty, and Internal Tanimoto Diversity adainst the Prior, static weighted-sum RL, and original MoleCuLAR, plus ablations on switching period K and KL weight B.
