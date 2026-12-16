# the right model, same wall

---

[Post 5](/post5.html) ended with a plan: build the model the GIDD paper actually describes, check it against masked diffusion, then turn on the part that can take back a guess and run it at the hard puzzles. I said that if it failed I would at least have a negative result about the right model.

I have a result and it's worse than "no improvement", the sampler that can revise does worse than the one that can't.

---

## what i built

I ported from the authors' reference code rather than from my reading of the equations. Same encoder as before (4 layers, 128 dimensions, 839k parameters). The four things the old model was missing:

- one output head, a distribution over the true digit
- hybrid noise: mostly blanks, with a share $p_u$ of random digits
- the noise level as an input
- samplers that can change any unknown cell, including the paper's self-correction step

Two additions are mine and not the paper's. The network is told which cells are givens, so it knows which digits to trust. And the sampler ends with a clean-up pass, because the paper's sampler stops with a trace of noise still in the grid, which is fine for text and fatal for Sudoku.

Before training anything, 21 checks: the loss weights against the paper's Equation 13, the loss being zero at the right answer, and the samplers returning the solution when handed a perfect model.

---

## stage 1: does it reproduce masked diffusion?

The paper says that with $p_u = 0$ the whole thing reduces to masked diffusion. So that was the first run: 500,000 easy puzzles, 20 epochs, then 1,000 easy puzzles neither model had seen.

| Cells per round | New code, $p_u = 0$ | Old masked model |
|---|---|---|
| 5 | 100.0% | 100.0% |
| 81 (one shot) | 55.7% | 71.2% |

Iterative decoding matches. One-shot is lower. My best guess is the paper's loss weighting which at $p_u = 0$ gives almost no weight to nearly blank grids, which is where a one-shot solve starts. But I haven't tested that.

## stage 2: turn on the wrong digits

Same training with $p_u = 0.2$. On easy puzzles nothing broke, and the revising sampler got better:

| Sampler | $p_u = 0.2$ | $p_u = 0$ |
|---|---|---|
| Confidence, 5 cells per round | 99.8% | 100.0% |
| Paper's sampler, 32 rounds | 95.6% | 89.2% |
| Paper's sampler + self-correction | 96.4% | n/a |

Looks encouraging.

---

## the hard puzzles

The $p_u = 0.2$ model, fine-tuned on hard puzzles the same way as my best masked model, on 1,000 held-out hard puzzles:

```
                                Puzzle acc   Cell acc   Avg violations
Old masked, finetuned, k=1           1.50%        n/a             2.39

New model, confidence k=1            1.10%      38.27%            2.46
New model, confidence k=5            0.40%      37.59%            4.15
New model, one-shot                  0.00%      45.87%           25.98
New model, paper's sampler (64 rds)  0.00%      35.61%            5.50
  + self-correction                  0.10%      36.60%            4.15
```

With the old sampler, the new model is where the old one was: 11 puzzles in 1,000 against 15, on different samples. With the sampler it was built for, it solves nothing and leaves twice as many violated units.

Two follow-ups on the same 1,000 puzzles, no retraining:

- **Confidence ordering, then self-correction:** 1.1% → 1.3% solved, violations 2.46 → 2.26.
- **Four times as many rounds for the paper's sampler (256):** 0.0% solved, 5.39 violations; 4.02 after self-correction.

---

## what self-correction did do

It's not nothing. After the paper's sampler, the correction pass cut violations from 5.50 to 4.15 across 1,000 puzzles. The model does find and fix some of its own contradictions. It just ends up short of where plain confidence-ordered filling already was.

---

## why I think it went backwards

On hard puzzles, one-shot cell accuracy is about 46%. Every model trained lands between 36% and 47% there: autoregressive, masked, and now this one. (The two that never learned, post 1's uniform model and the two-head model, sit lower.)

Revision moves the grid toward what the network believes. If the network is wrong about more than half the cells, there is nothing reliable to revise toward. A model that can take back a guess is only useful if it can tell a good guess from a bad one.

In post 2 I wrote that masked diffusion "can not backtrack." The missing undo is real. But in a network that gets one pass per decision it doesn't help. An undo needs good judgment, and the judgment here is a single pass over a hard position.

---

## what I can and can't say

I can say that a faithful small GIDD model, at one noise setting, does not beat masked diffusion on hard Sudoku, and that its revising sampler does worse than confidence-ordered unmasking.

I can't say GIDD fails on Sudoku in general. This is one value of $p_u$, one run, one training recipe, and a model about 35 times smaller than the smallest in the paper, which itself reports that uniform noise costs small models the most.

---

## what comes next

[Sotaku](https://github.com/chenglou/sotaku) reports 99.12% on a benchmark drawn from this same dataset, balanced across difficulty ratings, with a model the same size as mine. It trains on hard puzzles first, then it runs the same network many times over before settling on an answer.

It seems like the approach goes at the thing the 46% is pointing to, so we'll test that next.

---

Hard puzzle dataset: [HuggingFace - imone/sudoku-hard-v2](https://huggingface.co/datasets/imone/sudoku-hard-v2)

Referenced: von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482). Reference code: [github.com/dvruette/gidd](https://github.com/dvruette/gidd)

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)

Code for this post: [sudoku/gidd.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/sudoku/gidd.py), [train/gidd_sudoku.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/train/gidd_sudoku.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
