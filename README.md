# Learning Robotic Handwriting from Human Demonstrations

**Machine Learning for Mechanical Systems, Politecnico di Milano (2026/27)**

This project trains sequence models to generate pen trajectories for handwritten characters, learned from human demonstrations. The long-term goal is a trajectory that a simulated robotic manipulator can follow. Given a character, the model generates its trajectory step by step. At each step it reads the current pen position and predicts how the pen moves next:

```math
\mathbf{p}_t = (x_t,\ y_t) \;\longrightarrow\; (\Delta x_t,\ \Delta y_t,\ s_{t+1}), \qquad \mathbf{p}_{t+1} = \mathbf{p}_t + (\Delta x_t,\ \Delta y_t)
```

Here pₜ = (xₜ, yₜ) is the absolute pen position, given to the model together with the character. (Δxₜ, Δyₜ) is the predicted displacement, and sₜ₊₁ is the predicted pen state (down, up or end of character). The new position pₜ₊₁ becomes the next input, and the LSTM's hidden state carries the history of earlier positions.

> **Status:** work in progress. The preprocessing pipeline and two LSTM generators are implemented. The baseline, the Transformer comparison, quantitative evaluation and robot execution are planned (see [Roadmap](#roadmap)).

---

## Dataset

[UJI Pen Characters v2](#references), from the UCI Machine Learning Repository. It is included in `notebooks/uji+pen+characters+version+2/`.

| Item | Detail |
|---|---|
| Writers | 60 (40 `trn_`, 20 `tst_`) |
| Character classes | 97 (lowercase and uppercase letters, digits, symbols) |
| Samples | 11,640 |
| Format | Each sample is one or more strokes of 2D tablet coordinates |

**Writer-disjoint split.** No writer appears in more than one split.

| Split | Writers | Samples |
|---|---|---|
| Training | 40 `trn_` writers | 7,760 |
| Validation | first 10 `tst_` writers (sorted) | 1,940 |
| Test | last 10 `tst_` writers (sorted) | 1,940 |

---

## 1. Preprocessing

Notebook: [`notebooks/Project_preprocessing_positions_deltas.ipynb`](notebooks/Project_preprocessing_positions_deltas.ipynb)

1. **Parse** the raw file into `data[writer][char]`, where each sample is a list of strokes.
2. **Flip the y axis**, because the tablet's y axis points down.
3. **Resample by arc length.** Every sample of a character gets the same number of points (the mean for that character over all writers). The points are shared between strokes in proportion to stroke length, with at least 2 per stroke, and placed evenly along each stroke. Repeated tablet points are removed first, so almost no zero-length steps remain (0.18% of pen-down steps, all from dots).
4. **Center** each character on its bounding-box center.
5. **Scale globally** by one number: the standard deviation of the training writers' coordinates (`POS_SCALE ≈ 226.2` tablet units). A single global factor keeps relative sizes (`.` stays smaller than `a`). Only training writers are used, so validation and test data do not leak into preprocessing.
6. **Build two aligned datasets**, where row `t` is the same time step in both:
   - `positions_scaled.pkl`: absolute positions `(x, y)`, used as model input
   - `deltas_scaled.pkl`: displacements `(dx, dy, pen)`, used as model target

Pen states: `0` = down, `1` = up (a jump to the start of a new stroke), `2` = end of character. Each sequence starts with a start token at `(0, 0)` and has 22 to 98 rows.

Three round-trip checks run over the whole dataset, and all report 0 errors:
- strokes → displacements reproduces the displacement dataset
- displacements → strokes reproduces the scaled strokes
- the running sum of the displacements reproduces the position dataset

---

## 2. Models

Two models are implemented: an LSTM with a deterministic displacement output trained with mean squared error, and an LSTM with a mixture density network (MDN) output trained with the mixture negative log-likelihood. Both share the same structure:

- **Input per step:** the current pen position (xₜ, yₜ) concatenated with a learned character embedding (`nn.Embedding`).
- **Backbone:** a multi-layer LSTM.
- **Displacement head:** predicts the movement (dx, dy). The next position is pₜ₊₁ = pₜ + (dx, dy).
- **Pen head:** 3 logits for down / up / end.

**Pen-state loss.** Pen-down steps vastly outnumber the other two states in the training set (450,018 down, 12,352 up, 7,760 end). A weighted cross entropy therefore uses class weights

```math
w_i = \left(\frac{\text{count}_{\max}}{\text{count}_i}\right)^{p}
```

with p = 0.5 (square-root weights) by default.

**Total loss:** coordinate loss on motion steps + λ · pen cross entropy on all valid steps.

### Training

- Teacher forcing: the ground-truth positions are fed as inputs.
- Adam optimizer (learning rate `1e-3`), gradient clipping (norm 1.0), batch size 256.
- `ReduceLROnPlateau` halves the learning rate after 8 epochs without validation improvement.
- Early stopping (patience 60). The best validation checkpoint is saved.
- Live previews of all 97 characters during training.
- Tracked metrics: validation loss, end-of-character recall and pen-up recall.

### Generation

Generation is autoregressive. The pen starts at `(0, 0)`. At each step the model reads the current position and the character, then predicts a displacement and a pen state. For the MDN, the displacement is the mean of the most likely Gaussian. The pen moves, and the new position becomes the next input. Generation stops when the model predicts the end state.

---

## Repository structure

```text
├── notebooks/
│   ├── Project_preprocessing_positions_deltas.ipynb      # preprocessing pipeline
│   ├── lstm_mse_handwriting_position_input.ipynb         # LSTM, deterministic (MSE)
│   ├── gaussian_mixture_handwriting_position_input.ipynb # LSTM + mixture density network
│   ├── gaussian_mixture_handwriting_position_input_simple.ipynb
│   ├── positions_scaled.pkl / deltas_scaled.pkl          # preprocessed datasets
│   ├── lstm_mse_posinput_layers3_weightpower0.5_256.pth  # LSTM-MSE checkpoint
│   ├── uji+pen+characters+version+2/                     # raw dataset
│   └── trials/
│       ├── run_saved_model_position_input.ipynb          # load and evaluate checkpoints
│       └── lstm_mdn_*.pth                                # LSTM-MDN checkpoints
├── baseline/                                             # placeholder for the baseline (not yet implemented)
└── ref/                                                  # project brief and reference papers
```

---

## Getting started

```bash
git clone https://github.com/ahmednabildo/Learning-Robotic-Handwriting-from-Human-Demonstrations.git
cd Learning-Robotic-Handwriting-from-Human-Demonstrations
pip install numpy torch matplotlib jupyter
jupyter notebook
```

1. Run `notebooks/Project_preprocessing_positions_deltas.ipynb` to rebuild `positions_scaled.pkl` and `deltas_scaled.pkl`. They are already included.
2. Open one of the model notebooks, set the hyperparameters, and run all cells. A CUDA GPU is used if one is available.
3. To evaluate a saved model, open `notebooks/trials/run_saved_model_position_input.ipynb`. Copy the hyperparameters from the training run, and set `CHECKPOINT_PATH` and the data file paths so they point to the right folders.

---

## Roadmap

Following the course project brief:

| Task | Status |
|---|---|
| Trajectory preprocessing (resampling, normalization, pen states) | ✅ Done |
| LSTM generator (MSE) | ✅ Implemented |
| LSTM generator with mixture density output | ✅ Implemented, tuning in progress |
| Baseline (e.g. average trajectory per character) | ⏳ Planned |
| Autoregressive Transformer and LSTM-vs-Transformer comparison | ⏳ Planned |
| Quantitative evaluation: RMSE, DTW, final-point error, smoothness (velocity / acceleration / jerk), model size, inference time | ⏳ Planned |
| Word generation (composing characters, spacing, pen-up moves) | ⏳ Optional |
| Mapping to a Cartesian robot trajectory [x(t), y(t), z(t)] and simulated execution (Robotics Toolbox for Python) | ⏳ Optional |

---

## References

- D. Llorens et al., *The UJIpenchars Database: a Pen-Based Database of Isolated Handwritten Characters*, LREC 2008. UJI Pen Characters v2, UCI Machine Learning Repository.
- A. Graves, *Generating Sequences With Recurrent Neural Networks*, arXiv:1308.0850, 2013.
- M. Maccarini, P. Franceschi, L. Roveda, *LiteHand: A lightweight autoregressive Transformer for real-time robotic handwriting via human demonstration*, Biomimetic Intelligence and Robotics, 2026. doi:10.1016/j.birob.2026.100376

---

## Author

**Ahmed Nabil Donia**, MSc Mechanical Engineering (Mechatronics), Politecnico di Milano
[GitHub](https://github.com/ahmednabildo) · [LinkedIn](https://linkedin.com/in/ahmed-nabil-8a409723b)
