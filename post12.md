# the same experiment, fifty times bigger

---

This whole project started from the GIDD paper by Dimitri von Rütte and others at ETH Zurich. It showed that a model trained with uniform noise can go back and fix its own samples, and in a blog post this February von Rütte used Sudoku as an example of a problem where that should matter. So I tested it.

I figured his group was probably working on the same thing, and they were. In October they posted a paper that trains diffusion models on the exact same dataset I've been using since post 2 (they call it Sudoku-Extreme) and compares masked noise against uniform noise. I found it after I already had my own results.

So this post is my results next to theirs. Uniform beats masked for both of us. My uniform model solves about 80% as many puzzles as theirs, with a network 50x smaller. After that I go through what's the same between the two experiments and what's different.

---

## what they did

The paper is really about a third kind of noise. In masked diffusion a noisy cell is blank. In uniform diffusion it holds a random digit. In theirs it holds a set of candidates, "one of 2, 7 or 9", and the model adds and removes candidates as it goes. That's their contribution and it's a cool idea.

They report two numbers for each. The first is how much of their test set it solves. Their test set is about half of the dataset's test file, and they use the other half for tuning. The second is how much it solves of the boards with 22 clues or fewer, which they use as their hard set.

```
Solved                  Whole file     22 clues or fewer
Masked                  88.0%          76.1%
Uniform                 95.5%          89.8%
Candidate sets          96.3%          92.7%
```

Uniform beats masked by 7.5 points on the whole file, and by nearly 14 points on the hardest puzzles. The five seeds agree to within a fraction of a point.

## my models on their test

They score their half of the test file and the low clue boards in it. I've been scoring by rating band, with the same number of puzzles from every band.

So to compare them I scored my models their way. 2,000 puzzles drawn at random from the whole file, and 2,000 of the puzzles with 22 clues or fewer. So it isn't the identical set of puzzles, but it's drawn from the same pool. Each of my numbers is the mean of two seeds, read off the same way as in the last post.

```
                              Whole file     22 clues or fewer
Mine, 0.8M parameters
  Masked + loop               41.8%          37.8%
  Uniform + loop              79.8%          68.2%
  Plain looped                77.7%          55.0%
Theirs, 43M parameters
  Masked                      88.0%          76.1%
  Uniform                     95.5%          89.8%
```

Their model is 50x the size of mine and saw 40x the training. My uniform model solves 79.8% of the whole file against their 95.5%, and 68.2% of the low clue puzzles against 89.8%. That's 84% and 76% of their solve rates. It fails about 4.5x as often on the whole file, and about 3x as often on the low clue puzzles, which is a less flattering way of saying the same thing.

But it's roughly the same proportional result. Masked against uniform on the same dataset, and uniform wins both times.

## what is the same

We use the same dataset and make the same comparison, one network trained twice with only the noise changed.

**They had to tell the model which cells were givens.** Without that, they say, the uniform model didn't train at all, because a clue looks the same as a cell holding noise. My early uniform models didn't have it and solved nothing. The first model that showed improvement was the one which added this.

**Nothing is final for them either.** Their best results come from samplers that go back and renoise cells that were already filled in, then predict them again. That's extremely similar to what my model does when it loops, nothing is written down between passes and every cell stays open. Though not literally equivalent, we can say it's equipotent.

## what's different

**Size.** Their network is 43 million parameters and mine is 800 thousand, and theirs saw 512 million presentations compared to my 12.8 million.

**Their uniform model is pure uniform.** It's trained on uniform noise alone. Mine is GIDD's mix, mostly masked noise with a 20% uniform share.

**They tune how each model is run.** A diffusion model has settings for how it solves a puzzle, separate from how it was trained. They search for the best settings for each kind of noise, and again for the low clue puzzles. With the plain untuned sampler their uniform model solves 76.7% and their masked model 70.3%, and the tuning is what gets uniform to 95.5%. I use one fixed procedure for all of my models with nothing tuned, and my uniform model solves 79.8%. Which is slightly better than their base model.

**They train with a diffusion loss.** Theirs comes out of the diffusion math, the same kind of loss GIDD uses. My main models use cross-entropy, and in post 10 the ones I trained with GIDD's loss did worse.

**They augment the training puzzles.** Each puzzle also gets shown with its digits relabelled and the board flipped or rotated. I trained on the puzzles as they were.

**The loop is not strictly necessary.** In post 7 my one-pass uniform model did worse than its masked twin, and uniform only started winning for me inside the loop, which made it look like uniform noise always needs one. Their model is not looped, it makes one pass per step, but uniform wins anyway. So what uniform noise needs is not a loop, it looks like it just needs enough computation. They get that from a big network and 256 steps. At the moment I try to get it from running four small layers over and over.

That fits a paper I cited back in post 8: uniform diffusion needs a bigger model than masked diffusion to do as well. My one-pass model was the smallest thing in this whole comparison, so it was never going to show it.

**The gap is five times bigger.** Uniform beats masked by 7.5 points for them and by 38 for me. At 43 million parameters a masked model is somewhat behind. At 800 thousand it barely works. It looks like a big model can absorb most of whatever masked training costs, and a small one can't.

## uniform against the plain loop, on their test sets

The table further up has a row for my plain looped model, the one with no diffusion in it. Their paper doesn't have anything like it. But scoring it on their two test sets gives a second look at what post 11 found.

In post 11 the two models were level up to rating 50, the plain looped model was ahead above that, and the uniform model was ahead on the puzzles both find hardest, the low rated ones from `forum_hardest_1905`.

Their test sets say the same thing. On the whole file the two models are level, 79.8% against 77.7%, which is inside seed noise. On the low clue puzzles the uniform model is ahead by 13 points, 68.2% against 55.0%, and both of its seeds beat both plain looped seeds.

That's because their low clue set is mostly those same puzzles. More than half of it comes from `forum_hardest_1905`, with a median rating of 15.

## what this adds to theirs

Masked against uniform with only the noise changed is their result now, with five seeds. There's also an earlier paper, first posted in December 2025 by Zhang et al., mixes uniform noise into a masked model and shows that the model learns to tell wrong tokens from right ones and fix them. It is mostly about code, with a small Sudoku experiment at the back. That was a year before mine.

What I have that those two don't:

- the same comparison inside a looped network, at a size where the gap is too big to miss
- the pass-by-pass trace from post 10, which shows where the gain comes from: the model going back and fixing its own early mistakes
- the uniform share tried at 0%, 10%, 20% and 30%, with the solve rate rising and then levelling off
- the split by rating and by collection

There's more related work than these two papers, and I go into it in this [post](/taking-a-guess-back.html).

---

## the whole thing, start to finish

In post 1 trained a uniform model on easy puzzles and it solved none. In posts 3 to 5 I built a version of it that turned out not to be the method at all. In post 6 I built the real one but it did no better than masked. In post 7 I found a cliff, past a certain difficulty no one-pass model of mine solved anything, whatever I trained it on. In post 8 I found why, one pass through a small network gets 46% of the cells on a hard puzzle, and the rest has to come from going round again. In post 9 I tested the plain loop and it got past the cliff. In post 10 I put uniform noise inside the loop, and for the first time it beat masked. In post 11 I repeated it with second seeds and found the puzzles where the uniform model beats a plain loop.

The idea was that a model trained on uniform noise can learn to take a guess back, and hard puzzles need that. Here is where that stands.

**Supported, twice.** On puzzles that need guessing, uniform noise beats masked noise. In my model it's worth 38 points on the whole file and 30 on the low clue puzzles. In ETH's model, fifty times the size, it's worth 7.5 and 14 (table earlier in this post).

**Supported.** When shown a finished grid with their own mistakes in it, only the models trained on uniform noise question any of them. The masked models question almost none.

**Not supported here.** The GIDD paper's loss was not needed and did worse than cross-entropy. It's either an error in my port or in trying to apply to my architecture. Its smaller models preferring a lower uniform share went the other way for me. And its separate self-correction step adds a few points at most. The majority of the correcting happens inside the loop.

**Did not happen.** I hoped the uniform model would beat the plain looped network trained with no diffusion at all. But overall it didn't. The two are level on the whole file, and the plain looped model is generally ahead. But the uniform model wins on the puzzles both find hardest, by 10-13 points.

---

Casado Noguerales, von Rütte, Schölkopf, Hofmann and Raoufi, *Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks*, 2026. [arxiv.org/abs/2610.28543](https://arxiv.org/abs/2610.28543)

Zhang et al., *Corrective Diffusion Language Models*, NeurIPS 2026. [arxiv.org/abs/2512.15596](https://arxiv.org/abs/2512.15596)

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

von Rütte et al., *Scaling Behavior of Discrete Diffusion Language Models*, ICLR 2026. [arxiv.org/abs/2512.10858](https://arxiv.org/abs/2512.10858)

Drozdova, Sirbu et al., *Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning*, 2026. [arxiv.org/abs/2609.01449](https://arxiv.org/abs/2609.01449)

Code for this post: [eval/eval_by_difficulty.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/eval/eval_by_difficulty.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
