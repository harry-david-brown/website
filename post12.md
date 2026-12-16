# they got there first

> DRAFT, 2026-12-14.

---

The last post ended with a verdict and a list of papers that had beaten me to most of it. Not long after I found one more, and it is the closest of all.

It is from ETH Zurich, posted in October. One of its authors is Dimitri von Rütte, who wrote the GIDD paper this whole project started from. It trains diffusion models on Sudoku-Extreme, the same dataset I have been using since post 1, and it compares blanks against wrong digits.

Wrong digits win.

---

## what they did

The paper's own subject is a third kind of noise. Instead of a cell being blank or holding a wrong digit, a noisy cell holds a set of candidates, "one of 2, 7 or 9", and the model adds and removes candidates as it goes. That is their contribution and it is a nice idea.

But to show it works they needed baselines, and the baselines are my project. Same network for every kind of noise, 43 million parameters, five training runs each, one attempt per puzzle:

```
Solved                  All puzzles    22 clues or fewer
Candidate sets          96.3%          92.7%
Wrong digits            95.5%          89.8%
Blanks                  88.0%          76.1%
```

Wrong digits beat blanks by seven and a half points, and by nearly fourteen on the hard ones. Five runs each, with error bars a fraction of a point wide. That is the bet from post 2, confirmed by the people best placed to confirm it.

## is it the same test?

No, and I nearly fooled myself here. Their numbers and mine are not measured on the same puzzles. They score the whole test file and the boards with 22 clues or fewer. I have been reporting eight difficulty bands. Their model is fifty times the size of mine and saw forty times the training.

So I scored my models on their two sets. Same file, same two cuts, 2,000 puzzles each, averaged over the two training runs I have of each model:

```
                              All puzzles    22 clues or fewer
Mine, 0.8M parameters
  Wrong digits + loop         79.8%          68.2%
  Plain looped                77.7%          55.0%
  Blanks + loop               41.8%          37.8%
Theirs, 43M parameters
  Wrong digits                95.5%          89.8%
  Blanks                      88.0%          76.1%
```

They are well ahead, as they should be. My best model fails more than four times as often as theirs. This is not a tie and I am not going to call it one.

What I will say is that it is the same result. A model one fiftieth the size, trained on one fortieth as much, on a gaming card, found the same thing they did, and found it larger.

## what is different at my size

**The gap is five times bigger.** Wrong digits beat blanks by seven and a half points for them and by thirty-eight for me. At 43 million parameters a model trained on blanks is somewhat behind. At 800 thousand it is crippled. Whatever blanks-only training costs, a big model can mostly absorb it and a small one can't. (My blanks model is run here the same way as the others, looping without writing anything down. Post 10 showed it does better when it commits cells, so the true gap is somewhat smaller.)

**I was wrong about the loop.** The last post said wrong digits help "only inside a looped network", because my one-pass model did worse with them. Their model is not looped. It makes one pass per step, and wrong digits win anyway, even with the plainest way of running it. So the loop was never the condition. Having enough computation was. They got it from size and from 256 steps. I got it from running four small layers over and over.

That also fits something I cited back in post 8 and then forgot: wrong-digit noise wants more capacity than blanks do. My one-pass model was the smallest thing in the whole comparison. It was never going to show it.

**The best way to run them is the same.** Their strongest results come from a sampler that predicts the whole grid, throws the grid away, re-noises it and predicts again. Nothing is kept. That is what my model does when it "just loops", which post 10 found beat every method that writes cells down.

**They had to tell the model which cells were clues.** Without that, they say, wrong-digit training did not work at all, because a clue looks the same as a corrupted cell. I added the same thing in post 6 without knowing it mattered. My uniform models in posts 1 through 5 did not have it. That is one more reason they scored zero.

## one thing their test showed me

In the last post I called my wrong-digit model and the plain looped model a draw overall, with the wrong-digit model ahead on the hardest collection of puzzles and behind elsewhere.

Their two test sets say the same, from a different direction. On the whole file the two are level: 79.8% against 77.7%, and each of my two training runs of one beats one run of the other. On the boards with 22 clues or fewer the wrong-digit model is ahead by thirteen points, 68.2% against 55.0%, and both of its runs beat both runs of the plain loop.

I looked at what those low-clue boards are. More than half come from the forum "hardest" collections, the same puzzles post 11 found the wrong-digit model was better at. So it is one finding seen twice, through my cut of the data and through theirs.

I nearly got this wrong. With one run of each model scored, the wrong-digit model looked four and a half points ahead on the whole file, and I had a paragraph written saying so. The second runs took it away.

## what is still mine

Less than a week ago. The controlled comparison of wrong digits against blanks, which I thought was the thing nobody had done, is now a five-run result from ETH.

What I have that they don't:

- the same comparison in a looped network, at a size where the effect is impossible to miss
- the pass-by-pass trace from post 10, which shows where the gain comes from: the model fixing its own early mistakes
- the dose response: no wrong digits, some, more, and the solve rate climbing with it until it levels off
- the split by where the puzzles came from

Those are footnotes to their result, and I am fine with that. A footnote somebody can check is worth having.

---

## the whole thing, start to finish

Post 1 trained a wrong-digit model on easy puzzles and it solved none. Posts 3 to 5 built a version of it that turned out not to be the method at all. Post 6 built the real one and it did no better than blanks. Post 7 found I had been measuring in the one place where nothing could show. Post 8 found that one pass through a small network is worth 46% of the cells no matter what you do to it. Post 9 added a loop and the wall came down. Post 10 put the wrong digits inside the loop, and for the first time they won. Post 11 checked it twice and found out who had been there before me.

Post 2 made the bet: a model trained on wrong digits can learn to take a guess back, and hard puzzles need that. It took ten more posts, most of them wrong turns, to get an answer I trust. The answer is yes. And the people who wrote the paper I started from have now said the same, with fifty times the model and five times the care.

I did not get there first. I got there on my own, on a laptop and a seven-year-old graphics card, and the two answers agree.

Next: the Google paper, which solves 99.9% of this dataset with a network the same width as mine.

---

Casado Noguerales, von Rütte, Schölkopf, Hofmann and Raoufi, *Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks*, 2026. [arxiv.org/abs/2610.28543](https://arxiv.org/abs/2610.28543)

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

von Rütte et al., *Scaling Behavior of Discrete Diffusion Language Models*, ICLR 2026. [arxiv.org/abs/2512.10858](https://arxiv.org/abs/2512.10858)

Drozdova, Sirbu et al., *Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning*, 2026. [arxiv.org/abs/2609.01449](https://arxiv.org/abs/2609.01449)

Code for this post: [eval/eval_by_difficulty.py](https://github.com/harry-david-brown/sudoku-diffusive-uniform/blob/main/eval/eval_by_difficulty.py), in [sudoku-diffusive-uniform](https://github.com/harry-david-brown/sudoku-diffusive-uniform)
