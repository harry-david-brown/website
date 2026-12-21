# can a model learn to take a guess back?

---

## the problem

Some problems can be solved by deduction alone. Each step follows from the last and nothing ever has to be guessed.

Others can't. At some point no step is forced, so you pick one, follow it, and take it back if it leads to a contradiction. Hard Sudoku is like this, and so are many scheduling, planning and design problems. Classical solvers handle it with backtracking: guess, check, undo.

Neural networks mostly don't, and the reason is in how they produce an answer. A language model writes left to right and never changes a token once it's written. A masked diffusion model fills cells in any order it likes, but a filled cell is final there too. In both, one wrong early choice stays in the answer and everything after is built on it.

## terms

**diffusion model**: take a solved grid, corrupt some of the cells that weren't given, and train the network to recover the solution. The kinds of corruption are what this project compares.

- **Masked noise** replaces a cell with a blank.
- **Uniform noise** replaces a cell with a digit drawn uniformly at random, so the model sees grids with wrong digits in them.
- **GIDD** (von Rütte et al., ICML 2025) mixes the two. Its parameter, the **uniform share**, is the probability that a cell holds a random digit at the midpoint of the noise schedule. It falls to zero at both ends of the schedule. A share of 0% is masked diffusion. I tend to use the term "uniform diffusion" or "uniform model" to refer to this hybrid model that mixes the two noise types, in comparison to strict "masked diffusion".

A **looped network** runs the same layers many times on one puzzle. Each run is a **pass**. After every pass it has a prediction for every cell that wasn't given, and that prediction is fed into the next pass. Nothing is ever fixed in place, so any cell can change on any pass.

A puzzle's **rating** is the number of times a standard backtracking solver had to guess to solve it. A puzzle **needs guessing** if its rating is above zero.

## the hypothesis

The GIDD paper shows, on text, that a model trained with a uniform share can improve its own samples and a model trained with masked noise alone can't. It doesn't test problems that need guessing.

The hypothesis is that it carries over. Take two models that differ only in the noise they were trained with, masked for one and a uniform share for the other. Then:

1. the uniform model solves more of the puzzles that need guessing, and
2. the uniform model changes its own wrong cells to right ones more often than the masked model does.

Sudoku is the test because it's cheap, every answer can be checked exactly, and every puzzle has a rating.

## setup

**Network.** Four transformer layers, about 800 thousand parameters, run as a looped network with 16 passes in training. The design is from Cheng Lou's Sotaku. Each cell's input says whether the cell was given.

**Data.** Sudoku-Extreme (Wang et al., 2025): 3.8 million training puzzles and a test file of 422,786.

**Training.** 12.8 million puzzle presentations per model, on a consumer RTX 2060, with a cross-entropy loss on every cell that wasn't given. The masked model has a uniform share of 0% and the uniform model 20%. Nothing else differs between them.

**Solving.** Every model is run the same way. It starts with every cell that wasn't given blank, and loops for up to 256 passes, stopping early once its answer has been the same for 8 passes. No Sudoku rules are used and nothing is tuned.

**Seeds.** Each of the two models was trained twice. Numbers are the mean of the two unless I specify otherwise.

## results

The three rows of the table are measured like this.

- **Puzzles solved** is the share solved exactly, out of 2,000 drawn at random from the test file.
- **Early mistakes fixed** is, of the cells a model has wrong after pass 4, the share it has right at the end of 64 passes. The range is over four bands of rating, from 6-20 up to over 100.
- **Own mistakes questioned** comes from showing a model a finished grid of its own that has mistakes in it. It's the share of those mistakes to which the model gives low probability. This row is from one seed.

```
                                   Masked           Uniform
Puzzles solved                     41.8%            79.8%
Early mistakes fixed               30-56%           63-76%
Own mistakes questioned            about 2%         21-25%
```

Both parts of the hypothesis hold. The uniform model solves 38 points more of the test file, and it fixes its own early mistakes at roughly twice the rate.

Four things support reading it that way.

**It repeats across seeds.** The two seeds of each model are within four points of each other on every band of rating, against a gap between the models of 28 to 55 points.

**It holds under a second loss.** I trained the same two models with the GIDD paper's own loss in place of cross-entropy. Both score lower, and the uniform model is still far ahead: 44% against 1% on ratings 6-20.

**It follows the uniform share.** At a share of 0%, 10%, 20% and 30%, the solve rate on ratings 6-20 is 19%, 49%, 68% and 67%, and the share of early mistakes fixed is 30%, 52%, 63% and 64%. The two rise together and level off together. I didn't train above 30%.

**The gain comes after the first passes.** After pass 4 the two models have about the same share of cells right. From there the masked model's answer mostly stops changing and the uniform model's keeps improving.

## what the results don't show

**That uniform noise is what teaches revision.** A third model, the same looped network trained on the bare puzzle with no diffusion at all, also fixes its early mistakes (55% on ratings 6-20). On the test file it's level with the uniform model, 77.7% against 79.8%. By rating it's ahead above 50. The uniform model is ahead by 13 points on puzzles with 22 clues or fewer, 68.2% against 55.0%. What the results do show is narrower, masked diffusion training takes away most of the loop's revising, and a uniform share keeps it.

**That a loop is needed.** With one pass per step in place of the loop, my uniform model did worse than its masked twin. The ETH models below aren't looped and their uniform model wins.

**That the GIDD loss matters.** In my implementation cross-entropy did better. I haven't ruled out an error in my implementation of the paper's loss.

**That masked training can't be rescued.** I compared the two kinds of training under one way of solving, not each under its best. Zhou et al. (2026) take a masked model from 20% to 94% on hard Sudoku by re-masking random cells while it solves. My masked models weren't run that way.

**That revision is the cause.** The solve rate and the revising move together, which is what the hypothesis predicts, but I haven't intervened on one to see the other change. Wang and Chen (2026) give a different account, in which uniform noise carries information over a wider range of noise levels than masked noise, and that would produce a gain with no revising at all.

**That the model is particularly good at it.** Shown its own finished grid, the uniform model fixes 6% to 9% of its mistakes. It fixes about 90% of wrong digits placed at random. The model is fairly confident in its final answers. This does imply that the guesses that the model does submit are at least plausible. Compared to random wrong digits, which almost certainly violate obvious constraints.

**Anything beyond one problem at one model size.**

## published work

This comparison has since been published at a much larger size. Casado Noguerales, von Rütte et al. (*Binary Discrete Diffusion*, October 2026) train 43-million-parameter models on the same dataset, five seeds each, and report 95.5% for uniform noise and 88.0% for masked on their test set. Scored on their two test sets, my uniform model solves 84% and 76% as many puzzles as theirs. The direction is the same, and the gap between uniform and masked is about five times larger at my size, 38 points against 7.5.

Zhang et al. (*Corrective Diffusion Language Models*, first posted December 2025) showed that mixing uniform noise into a masked language model teaches it to tell wrong tokens from right ones, mainly on code.

What this project adds to those two:

- the comparison inside a looped network at a very small size, where the effect is large
- the pass-by-pass record of where the gain comes from
- the uniform share varied from 0% to 30%
- results by rating and by the collection each puzzle came from

Other work that bears on the results:

- Looped networks trained with noise do far better than mine on this dataset: 99.90% with continuous noise (Drozdova, Sirbu et al., 2026), and 99.4% with a learned energy and 1.8 million parameters (Chen et al., 2026).
- Cameron et al. (ICML 2026) also find that masked training hurts a looped network on Sudoku, 20% against their baseline's 88%. A variant of theirs that carries its state forward recovers to 86%.
- Kornhardt et al. (2026) train on a model's own errors in place of random ones.
- Ren and Liu (NeurIPS 2026) document looped models leaving correct answers when run for many passes. I saw the same, which is what the stopping rule is for.

## what this is

A test of one mechanism, whether a model can be trained to take a guess back. On this problem, at this size, training with a uniform share does that, whereas masked training doesn't, and a separate group has found the same at fifty times the size.

---

The working journal: [harrydavidbrown.com](/)

Code and trained models: [github.com/harry-david-brown/sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

Casado Noguerales, von Rütte, Schölkopf, Hofmann and Raoufi, *Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks*, 2026. [arxiv.org/abs/2610.28543](https://arxiv.org/abs/2610.28543)

Drozdova, Sirbu et al., *Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning*, 2026. [arxiv.org/abs/2609.01449](https://arxiv.org/abs/2609.01449)

Cameron et al., *One Step Forward and K Steps Back: Denoising Recursion Models*, ICML 2026. [arxiv.org/abs/2604.18839](https://arxiv.org/abs/2604.18839)

Kornhardt et al., *Self-Aware Markov Models for Discrete Reasoning*, 2026. [arxiv.org/abs/2603.16661](https://arxiv.org/abs/2603.16661)

Zhang et al., *Corrective Diffusion Language Models*, NeurIPS 2026. [arxiv.org/abs/2512.15596](https://arxiv.org/abs/2512.15596)

Chen et al., *Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model*, 2026. [arxiv.org/abs/2611.08977](https://arxiv.org/abs/2611.08977)

Zhou, Wu and Zanette, *Random Remasking Scales Masked Diffusion Inference*, 2026. [arxiv.org/abs/2610.30744](https://arxiv.org/abs/2610.30744)

Wang and Chen, *Parallelism, critical windows, and separations among diffusion language models*, 2026. [arxiv.org/abs/2609.20539](https://arxiv.org/abs/2609.20539)

Ren & Liu, *Are Your Reasoning Models Reasoning or Guessing?*, NeurIPS 2026. [arxiv.org/abs/2601.10679](https://arxiv.org/abs/2601.10679)

Wang et al., *Hierarchical Reasoning Model*, 2025. [arxiv.org/abs/2506.21734](https://arxiv.org/abs/2506.21734)

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)
