# papers!

---

Every model I've built so far solves Sudoku up to about the point where simple deduction runs out and then stops. Training order, training data and wrong-digit noise didn't help. Neither did the undo though I only ever tried that on the hardest puzzles.

Emulating Sotaku left one thing to try, more computation per move. Before building it I went and read some more about what other people have done. So this post has no new model in it, just a bunch of info.

---

## 1. the first post was already a paper

Ye et al., *Beyond Autoregression* (ICLR 2025), compare discrete diffusion with autoregressive models on Countdown, Sudoku and SAT. Their diffusion model solves 100% of Sudoku, a same size autoregressive model solves 20.7%.

They used the same Kaggle dataset I did. First 100,000 puzzles for training, the next thousand for testing. It's the same result from my post, published about a year and a half before I ran it by a group at the University of Hong Kong and Huawei.

My model is a seventh the size of theirs and landed on the same number on the same data, which is decent evidence the implementation is right. They also name the thing I was pointing at with the position gradient: *subgoal imbalance*. Some cells are harder than others and a left-to-right model has to take them in whatever order they come.

What they have that I don't: weight the loss toward the hard cells.

## 2. the order of filling matters more than I knew

Kim et al., *Train for the Worst, Plan for the Best* (ICML 2025), makes an argument in two halves. A masked diffusion model is trained on every possible pattern of blanks, and many of those are genuinely hard problems that it learns badly. But at solving time it is free to choose which cell to fill next, so it can route around the ones it is bad at.

My "k most confident cells per round" is one of their two rules. Their other rule looks at the gap between a cell's top two candidates instead of the top candidate alone. On their dataset that one change takes a model from 18.51% to 89.49%.

I tried it. On my hard set it did nothing, 0.8% against 1.2%.

The reason turned out to be the same as mine. Their "hard" set is every puzzle that seven standard solving strategies can't finish. Mine is the top tenth of a dataset ranked by backtracking. Their model is also seven times larger and trained fifteen times as many epochs.

## 3. uniform-noise has a price tag

von Rütte et al., *Scaling Behavior of Discrete Diffusion Language Models*. I had the venue wrong (it is ICLR 2026) and I hadn't read it closely.

Its finding is more specific than the slogan. Uniform diffusion wants more parameters and less data than masked diffusion to train efficiently, and it is worse at small scale. They confirm the trend with a ten-billion-parameter model.

My setup is 800 thousand parameters and half a million puzzles. Which is exactly where the paper says uniform noise does worst. In a one-pass model post 6 found it didn't help and post 7 found it hurt, the paper would've told me to expect that.

## 4. alphafold is not the destination I thought

I didn't know that AlphaFold 3 (2024) uses diffusion, so I read that too.

It's not my kind of diffusion. It denoises atom coordinates, continuous numbers, the way image models do. And the diffusion module is the last stage. It replaced the part of AlphaFold 2 that turned the network's internal picture into atom positions. The reasoning about the protein happens before it, in a 48-block trunk. The paper has no experiment isolating what diffusion contributed to accuracy. What I can say is that it probably added generality. One model for proteins, DNA, RNA and small molecules, because nothing in the output stage is specific to amino acids any more.

Later work has been cooler on it. A 2025 benchmark of 2,600 newer structures concluded these models largely reproduce ligand positions they saw in training.

There is a part of the protein world where discrete diffusion is used directly though, sequences. A protein is a string over twenty letters. EvoDiff and DPLM are masked diffusion models over those strings, the same family as everything we've been working on. If this project has a destination in biology, it's designing sequences not predicting structures.

## 5. the best small sudoku solver is not a diffusion model

Sotaku is the 800k-parameter network that solves nearly all of the dataset I cannot get past 2% on.

Nothing in it is masked, noised, or committed. It is one four-layer transformer run over and over. Each round it predicts every blank cell, then feeds those predictions back into itself and predicts again. It trains on sixteen rounds and can be run for a thousand.

I ported it and loaded the author's published weights into my version. My port has 796,937 parameters, which is the published figure, and at 128 rounds it solves 95 to 100% of every difficulty band on my test file, 40 puzzles per band.

Then I ran those same weights for different numbers of rounds, on puzzles rated 51 to 100:

```
Rounds   Solved   Cells correct
1        0%       46.0%
4        10%      70.8%
16       77%      89.4%
32       90%      95.4%
64       96%      97.8%
```

Look at the first row. One pass of the best Sudoku network I know of gets 46% of the cells. That's the number my own trained models have been producing on hard puzzles.

It wasn't my training, my loss, or my data. A single pass through four layers is worth 46%, the rest comes from going round again.

Its history has my cliff in it too. An early version, trained on easy puzzles, scored 98% at rating 0 and under 1% at rating 51 and up.

---

## what changes

**The wall is depth of computation.** Deduction fits in one pass, search doesn't. A network that gets one pass per move has nowhere to do it.

**The benchmark is by band,** from now on.

**Uniform noise has only been tried where it was least likely to work:** a one-pass network at the smallest scale. That wasn't a fair test of it.

**The next thing to build** is the loop inside a diffusion model. Sotaku loops, but it trains on nothing except the bare puzzle and never sees a wrong digit. GIDD trains on wrong digits, but gets one pass to deal with them. I haven't found the two combined on this problem, though I haven't searched hard enough to promise nobody has.

First though I need to show I can train the looped model myself, on a sliver of the compute the original used.

---

Ye et al., *Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning*, ICLR 2025. [arxiv.org/abs/2410.14157](https://arxiv.org/abs/2410.14157)

Kim et al., *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions*, ICML 2025. [arxiv.org/abs/2502.06768](https://arxiv.org/abs/2502.06768)

von Rütte et al., *Scaling Behavior of Discrete Diffusion Language Models*, ICLR 2026. [arxiv.org/abs/2512.10858](https://arxiv.org/abs/2512.10858)

Abramson et al., *Accurate structure prediction of biomolecular interactions with AlphaFold 3*, Nature 2024. [doi.org/10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w)

Škrinjar et al., *Have protein-ligand co-folding methods moved beyond memorisation?* (Runs N' Poses), 2025. [doi.org/10.1101/2025.02.03.636309](https://doi.org/10.1101/2025.02.03.636309)

Alamdari et al., *Protein generation with evolutionary diffusion* (EvoDiff). Wang et al., *Diffusion Language Models Are Versatile Protein Learners* (DPLM), [arxiv.org/abs/2402.18567](https://arxiv.org/abs/2402.18567)

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)

Wang et al., *Hierarchical Reasoning Model*, 2025. Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks*, 2025. [arxiv.org/abs/2510.04871](https://arxiv.org/abs/2510.04871)

Code for this post: [sudoku/looped.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/sudoku/looped.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
