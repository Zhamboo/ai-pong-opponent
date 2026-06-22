# AI Pong Opponent — Imitation Learning

A Pong game in which one paddle follows scripted rules and the other is driven by a small neural network trained to imitate those rules. The project builds the game, generates an imitation-learning dataset from the rule-based paddle, trains an MLP to reproduce its behaviour, deploys it via a perspective-shift trick, and evaluates learned-versus-scripted play in a headless simulator.

Built for the **Machine Learning in Practice II** course.

## Problem / Objective

Compare scripted and learned behaviour in a small interactive game: implement a playable Pong with scorekeeping, a rule-based baseline opponent, and a data-driven opponent, then measure the difference with concrete criteria (score, hit rate, rally length, movement smoothness).

## Method

- **Game** — Pong in `pygame` (600×400, 60 FPS). The baseline paddle is a perfect tracker (its Y follows the ball's Y).
- **Imitation dataset** — while the baseline plays, each frame is logged as features (ball X/Y position, ball X/Y velocity, paddle height) plus the action taken (0 = stay, 1 = up, 2 = down). The opponent ignores the ball 5% of the time during generation to avoid an endless deadlocked rally.
- **Model** — a scikit-learn `MLPClassifier`, two hidden layers of 32 neurons, ReLU activations, Adam optimiser, 80/20 train/test split. The trained model is exported to a `.pkl` file and loaded into the game loop.
- **Perspective shift** — the model is trained on left-paddle data, so to run it on the right paddle the game state is mirrored before prediction (horizontal position `(width - ball_x)/width`, horizontal velocity negated). This lets one network play either side.
- **Evaluation** — a headless re-implementation of the same physics (no display, no FPS cap) runs three configurations, 10 matches each, to first-to-5 or a 6000-frame cap.

## Key Results

- The MLP reached **97.88% test accuracy** on held-out frames.
- Across the headless matches, the AI's hit rate (**~99% on the left, ~100% on the right**) matched the rule-based baseline-vs-baseline control — the learned paddle is as effective as the scripted one.
- The **perspective shift works**: the AI performs the same on its native and mirrored sides, confirming the mirroring trick transfers the learned policy across paddles.
- Both paddles are smooth, with direction-reversal jitter of about **0.02–0.03 per 1,000 frames**. The remaining misses cluster near the paddle edges, where the action boundary is steepest.

## Repository Contents

```
ai-pong-opponent/
├── README.md
├── pong_ai_opponent.ipynb   # game, dataset generation, MLP training, deployment, headless evaluation
└── documentation.ipynb      # written walkthrough of the design, model, and evaluation
```

The code notebook is committed with its outputs (training accuracy, comparison table, charts), so the results are visible without running it.

## How to Run

```bash
pip install pygame scikit-learn pandas numpy matplotlib
```

Open `pong_ai_opponent.ipynb` and run the cells in order. The data-generation and live-game cells open a `pygame` window (they need a display); training writes `pong_ai_model.pkl`; the Stage 4 cells run the headless evaluation and reproduce the comparison table and charts.
