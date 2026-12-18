
# GNN-Based-QEC-Postselection

**Project Status: Experimental Prototype**

A spatiotemporal Graph Neural Network (GNN) for predicting logical failures and performing risk-based post-selection in the rotated surface code. Built with Stim, PyMatching, and PyTorch, this project explores machine-learning-assisted quantum error correction.

## Project Overview

This project investigates the use of Graph Neural Networks to estimate the risk of logical failures in quantum error correction (QEC).
The experiment uses a rotated surface-code memory circuit generated with Stim. PyMatching serves as the baseline decoder, while a GNN learns to classify detection-event patterns according to their associated logical failure risk.
The objective is to investigate whether high-risk shots can be identified and rejected through machine-learning-based post-selection.

## Technologies

- Python
- PyTorch
- Stim
- PyMatching
- NumPy
- Matplotlib
- Scikit-learn

## Experimental Configuration

| Parameter | Value |
|---|---|
| Code | Rotated surface code |
| Code distance | 5 |
| Measurement rounds | 3 |
| Physical noise probability | 0.003 |
| Total shots | 20,000 |
| Qubits | 64 |
| Detectors | 72 |
| GNN architecture | 3-layer Graph Convolutional Network |

## Methodology

1. Generate noisy surface-code memory circuits using Stim.
2. Simulate measurement outcomes and detector events.
3. Decode logical observables using PyMatching.
4. Construct a detector graph from detector coordinates.
5. Extract node features and build a normalized adjacency matrix.
6. Train a Graph Neural Network using PyTorch.
7. Estimate logical failure risk for each shot.
8. Apply risk-based post-selection and evaluate the retained samples.

## Preliminary Results

The following results were obtained from a single experimental run.

| Metric | Result |
|---|---:|
| Total simulated shots | 20,000 |
| Baseline logical failure rate (all shots) | 0.19% |
| Test ROC-AUC | 0.7249 |
| Test retention | 62.23% |
| Test rejection rate | 37.77% |
| Test post-selection logical failure rate | 0.1071% |

The baseline logical failure rate is calculated over the full dataset, whereas the retention and post-selection metrics are calculated on the test set.

These results are preliminary and should be interpreted cautiously because the experiment contains a relatively small number of logical failures. Further experiments are required to assess the reliability and generalization of the proposed approach.

## Limitations

- The experiment currently uses a single code distance and noise configuration.
- The number of observed logical failures is limited.
- Further experiments with multiple random seeds and larger shot counts are needed.
- Comparisons against random post-selection at equal retention are important.
- The GNN is used for logical failure risk prediction; PyMatching remains the decoder.

## Future Work

- Evaluate larger code distances.
- Increase the number of simulated shots.
- Test different physical noise levels.
- Perform multi-seed experiments.
- Investigate alternative GNN architectures.
- Compare GNN-based post-selection with random selection at matched retention.

## Author

**Nihed Zindaoui**

MSc Student in Quantum Computing

GitHub: [@zindaouinihed](https://github.com/zindaouinihed)

