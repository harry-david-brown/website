# Can a model learn to take a guess back?

> WORKING DRAFT, 2026-12-12.

---

## The problem

Some problems can be solved by deduction alone. Each step follows from the last, and you never have to guess.

Others cannot. At some point nothing is forced. You have to pick something, follow it, and be ready to take it back when it turns out wrong. Hard Sudoku is like this. So is a large family of scheduling, planning and design problems.

Classical solvers handle this with backtracking: guess, check, undo. Neural networks mostly do not, and the reason is in how they produce an answer.

## Why today's models are bad at it

A language model writes left to right. Once a token is written it stays written. On a Sudoku that means filling the top-left cell before it has seen the rest of the board, and never revisiting it.

Masked diffusion is better. It starts from a blank grid and fills cells in whatever order it likes, most certain first. But a filled cell is still final. One wrong early cell and everything after it is built on a mistake.

Neither has an undo.

## The idea

Uniform diffusion trains differently. Alongside the blanks, the model is shown grids with some wrong entries in them, and has to learn which entries are wrong and what they should be. A model trained that way can, in principle, look at its own work and change it.

The framework I started from is GIDD (von Rütte et al., ICML 2025). It mixes blanks with a controlled share of random tokens. The paper shows on text that models trained with the random share can improve their own samples, and models trained on blanks alone cannot.

The paper does not test this on problems that need a guess. That was the gap this project set out to fill.

## The test

Take two models that are identical except for the wrong entries in training. If the idea is right, the one trained with them should solve more of the puzzles that need guessing, and it should be measurably able to repair its own mistakes.

Sudoku is the test bed because it is cheap, every answer can be checked exactly, and puzzles come graded by how much guessing a solver needs.

## What I found

The models below are the same small network: about 800 thousand parameters, four layers run in a loop that feeds its own predictions back in (a design from Cheng Lou's Sotaku). Each was trained on the same 12.8 million puzzle presentations, on one consumer graphics card. Scored on a random 2,000 puzzles from the whole Sudoku-Extreme test file, averaged over two training runs of each:

```
                                   Trained with     Trained with
                                   wrong entries    blanks only
Puzzles solved                     80%              42%
Early mistakes later fixed         63-76%           30-56%
Own mistakes it questions          about 1 in 5     fewer than 1 in 50
```

Both models are run the same way. The blanks-only model does somewhat better with a different way of reading out its answer; by difficulty band its best is 31–59% on puzzles that need guessing, against 68–80%.

The controlled comparison goes the way the idea predicts.

- **It replicates.** Two training runs of each model agree within four points on every difficulty band. A second pair, trained with the GIDD paper's own loss, points the same way.
- **It scales with the dose.** With none, a tenth, a fifth and three tenths of the noise as wrong entries, the solve rate on one hard band is about 19%, 49%, 68% and 67%. The rate of fixing early mistakes rises and levels off with it.
- **The mechanism is visible.** Reading the model's answer after each pass of the loop shows both models starting level. The blanks-only model then stops changing its mind. The other keeps going back over its answer.

## Where this stands against published work

I was not first. In October 2026 a group at ETH Zurich that includes GIDD's first author published the same comparison on the same dataset, with models of 43 million parameters and five training runs each (Casado Noguerales et al., *Binary Discrete Diffusion*). Uniform noise solved 95.5% of the test file and blanks 88.0%.

On their test sets my models are well behind in absolute terms, as a model one fiftieth the size should be. The direction is the same, and the gap is about five times larger at my scale: 38 points against their 7.5.

What this project adds to theirs is narrow:

- the comparison inside a looped network at very small scale, where the effect is large
- the pass-by-pass trace showing the gain comes from the model revising its own early answers
- the dose response in the share of wrong entries
- results split by difficulty rating and by the collection each puzzle came from

Other related work: looped networks trained by diffusion with continuous noise reach 99.90% on this dataset (Drozdova, Sirbu et al., 2026). Training a recursive model on masked targets was found to hurt on Sudoku (Cameron et al., ICML 2026), which matches my blanks-only result. Training on a model's own errors instead of random ones has been done (Kornhardt et al., 2026). Looped models drifting off correct answers is documented (Ren and Liu, NeurIPS 2026); I saw it too and use a stopping rule for it. The dataset is from the HRM paper (Wang et al., 2025).

## What it does not show

**That wrong entries are needed for revision.** A looped network trained with no diffusion at all also revises its answers, and it scores about level with the wrong-entry model overall (78% of the test file against 80%). The wrong-entry model is ahead by thirteen points on the low-clue boards the ETH paper uses as its hard set. The claim that holds is narrower: diffusion training with blanks alone loses most of the loop's ability to revise, and wrong entries keep it.

**That a loop is needed.** With one pass per step my wrong-entry model was worse than its blanks-only twin. The ETH models are not looped and show the opposite, so that result is about my model's size, not about the method.

**That the GIDD paper's loss matters.** In my port, plain cross-entropy did better. I have not ruled out an error in the port.

**Anything beyond one problem at one size.** The model also still repairs its own mistakes far less often than random ones.

## What this is not

It is not a better Sudoku solver. Classical solvers finish any 9×9 puzzle in milliseconds.

It is a test of one mechanism: whether a model can be trained to take a guess back. On this problem, at this scale, it can, and an independent group has found the same at a much larger one.

---

The working journal, with every wrong turn: [harrydavidbrown.com](/)

Code and trained models: [github.com/harry-david-brown/sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

Casado Noguerales, von Rütte, Schölkopf, Hofmann and Raoufi, *Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks*, 2026. [arxiv.org/abs/2610.28543](https://arxiv.org/abs/2610.28543)

Drozdova, Sirbu et al., *Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning*, 2026. [arxiv.org/abs/2609.01449](https://arxiv.org/abs/2609.01449)

Cameron et al., *One Step Forward and K Steps Back: Denoising Recursion Models*, ICML 2026. [arxiv.org/abs/2604.18839](https://arxiv.org/abs/2604.18839)

Kornhardt et al., *Self-Aware Markov Models for Discrete Reasoning*, 2026. [arxiv.org/abs/2603.16661](https://arxiv.org/abs/2603.16661)

Ren & Liu, *Are Your Reasoning Models Reasoning or Guessing?*, NeurIPS 2026. [arxiv.org/abs/2601.10679](https://arxiv.org/abs/2601.10679)

Wang et al., *Hierarchical Reasoning Model*, 2025. [arxiv.org/abs/2506.21734](https://arxiv.org/abs/2506.21734)

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)
