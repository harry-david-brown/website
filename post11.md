# What Held Up

> DRAFT, 2026-12-03.

---

[Post 10](/post10.html) ended with a result and a list of things I couldn't say. This post goes back over that list. Two of the things I did say were wrong. One thing I said I couldn't claim, I now partly can. And most of what I found in the last three posts had been published by other people this year, which I did not know until I looked.

It also closes the question these posts have been chasing since Post 2.

---

## The looped model does not always settle

In Post 10 I wrote that Post 9's looped model revises its answer and then settles, and that the model trained on wrong digits keeps churning and breaks easy puzzles when run too long. I read that as a cost of the wrong digits.

Then I trained Post 9's model a second time from a different seed.

At sixteen passes, the depth it was trained at, the two runs are the same model: within about three points on every band. Past about thirty-two passes the second run comes apart. At 64 passes it solves 5.6% of the easiest puzzles in the set. At 256 it solves none of anything. It finds the answer and then walks away from it.

So drifting off a solved grid is not something the wrong digits cause. Either kind of model can do it once it runs deeper than it was trained, and whether it does is down to the seed.

The fix is the one from the end of Post 10: stop when the answer has held still for eight passes. It uses no Sudoku rules. With it, the second run solves every easy puzzle and lands within four points of the first on the hard ones.

Every number below uses the same decoder for every model: up to 256 passes, stop when the answer holds still.

## Where each one wins

With that decoder, two runs each:

```
Solved, mean of two runs      Post 9 looped   Wrong digits
Rating 1-5                    91.6%           90.2%
Rating 6-20                   64.4%           68.3%
Rating 21-50                  71.4%           73.1%
Rating 51-100                 84.2%           79.7%
Rating >100                   87.9%           77.7%
```

Level up to rating 50, behind above it. That is what Post 10 said.

The dataset is a mix of collections, though, and they do not behave alike. Splitting by where each puzzle came from:

```
Solved, run 1 / run 2                  Post 9 looped     Wrong digits
Forum hardest, rating ~13              52.2 / 48.0       58.0 / 63.2
Forum hardest 11+, rating ~13          48.4 / 43.6       53.2 / 58.8
Forum hardest 11+, rating ~34          46.8 / 44.0       54.2 / 59.8
Main file, rating ~14                  94.4 / 92.2       86.0 / 85.0
Main file, rating ~117                 92.0 / 89.6       72.4 / 73.0
Forum hardest, rating ~117             92.4 / 90.2       81.6 / 83.4
```

On the low-rated puzzles from the forum "hardest" collections, both wrong-digit runs beat both looped runs, by about ten points. On the main file and on everything rated above 100, both looped runs win, by five to eighteen.

Those low-rated forum puzzles are the hardest thing in the dataset for every model I have. That also answers the question Post 9 left open: why the looped model does worse on ratings 6 to 50 than above 100. It is not the rating. The looped model is flat near 90% on the main file at every rating. The forum puzzles start near 50% and climb past 90% as the rating rises, and the middle bands happen to hold a lot of them. The rating counts a classical solver's backtracks. These collections were picked by people for being hard for people. I don't know why the two disagree in that direction.

So the two models have different strengths that cancel in the totals. It is the first place a diffusion model of mine beats the plain loop, and it is on the puzzles both find hardest. Two runs each, one training budget.

## How many wrong digits

Every model so far used one setting: a fifth of the noise as wrong digits. I had never tried another. Two more nights, one run each:

```
Solved                    None     0.1      0.2 (two runs)   0.3
Rating 6-20               18.6%    49.2%    68.3%            66.6%
Rating 21-50              18.4%    54.4%    73.1%            70.2%
Rating 51-100             33.2%    64.8%    79.7%            77.6%
Rating >100               49.4%    65.4%    77.7%            79.6%

Early mistakes fixed,
rating 6-20               30%      52%      63%              64%
```

Half the wrong digits gets 60 to 70% of the gain. Past 0.2 it is flat. The rate of fixing early mistakes rises and flattens at the same place the solve rate does, which is what Post 10's account of how these models win would predict.

("None" is the blanks-only twin looping without committing. It does better when it commits cells, 30% to 58%, and is still far behind.)

## Who got there first

Post 8 said I had not found the loop combined with diffusion on this problem, and that I had not searched hard enough to promise nobody had. Before sending any of this to anyone, I searched properly. They had. There is a lot, most of it from this year.

A group at Google trained a looped denoiser with no timestep input, the same shape as Post 10's model with continuous noise in place of wrong digits, and solves 99.90% of this dataset. Their model is told which cells share a row, column and box. Mine are not. It also stops when its answer holds still.

Kornhardt et al. train on grids containing the model's own mistakes, and reject random wrong digits for the reason I gave in Post 10: they are not mistakes the model would make. The idea I floated there was already a paper.

Ren and Liu show that HRM, the model this dataset was built for, corrupts answers it has already found. That is the drift at the top of this post.

Cameron et al. train a looped model on masked targets. It beats its baseline on other tasks and scores 20% on Sudoku against the baseline's 88%. That is Post 10's first table, found independently.

And the two-head model I spent Posts 3 to 5 on, one head to find the wrong cells and one to fix them, is a 2024 paper.

So I am not ahead of anyone. What I have not found elsewhere is narrow: a controlled comparison of wrong digits against blanks in a small looped model, repeated over two seeds and two losses, with a pass-by-pass trace of where the difference comes from, and the split by puzzle source.

---

## The verdict

Post 2 made a bet: that a model trained on wrong digits could learn to take a guess back, and that this is what hard puzzles need. Post 5 pinned the bet to one paper, GIDD, and its claim that training on wrong digits lets a model correct itself. Eleven posts in, here is where that stands.

**Supported.** Only the models trained on wrong digits repair any of their own mistakes. Every blanks-only model I built repairs almost none.

**Supported, with a condition the paper does not have.** On puzzles that need guessing, wrong digits are worth fourteen to thirty-three points over blanks. But only inside a looped network. With one pass per step, the wrong-digit model was the worse of the two.

**Not supported here.** The paper's loss was not needed and did worse than plain cross-entropy. I can't rule out an error in my port. The paper's note that small models prefer fewer wrong digits went the other way. And its separate self-correction step adds a few points at most; the correcting happens inside the loop.

One thing the paper never claimed, and I once hoped for, also did not happen: wrong digits do not beat a plain looped network trained with no diffusion at all. They draw level, and win on the hardest collection.

That is the end of the GIDD question at this size. Next I am going to implement the Google paper, since it is where this idea has actually been taken furthest, and see what of the above survives in it.

---

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

Drozdova, Sirbu et al., *Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning*, 2026. [arxiv.org/abs/2609.01449](https://arxiv.org/abs/2609.01449)

Kornhardt et al., *Self-Aware Markov Models for Discrete Reasoning*, 2026. [arxiv.org/abs/2603.16661](https://arxiv.org/abs/2603.16661)

Ren & Liu, *Are Your Reasoning Models Reasoning or Guessing?*, NeurIPS 2026. [arxiv.org/abs/2601.10679](https://arxiv.org/abs/2601.10679)

Cameron et al., *One Step Forward and K Steps Back: Denoising Recursion Models*, ICML 2026.

Liu et al., *Discrete Diffusion with Planned Denoising*, ICLR 2025.

Wang et al., *Hierarchical Reasoning Model*, 2025. [arxiv.org/abs/2506.21734](https://arxiv.org/abs/2506.21734)

Code for this post: [eval/eval_by_difficulty.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/eval/eval_by_difficulty.py), [train/looped_gidd_sudoku.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/train/looped_gidd_sudoku.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
