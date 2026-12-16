# the loop inside the diffusion

---

So we ended with a network that can work on a hard position but has never been shown a wrong digit. This post puts it inside the uniform diffusion model, which has been shown plenty of wrong digits but only ever had one pass to deal with them.

It's the first result in ten posts that's gone the way I hoped.

---

## what changed

Nothing on the diffusion side. Same GIDD noise, same loss, same samplers. The only change is the network that does the predicting. Four layers run sixteen times, feeding its own guesses back in, with the loss applied on every round.

One pass is the network reading the grid and gives every blank cell its odds for each possible digit. Those odds are fed back in and it reads the same grid again. Nothing is written down between passes and the grid stays where it was. What changes is the network's opinion about the blanks and it can change its mind about any of them.

Quick clarification: The loop and the diffusion are two different things. The loop is how the network runs and diffusion is how it's trained. The plain looped model technically isn't a diffusion model because it only ever sees the puzzle as set. I use the terms kinda interchangeably. 

## blanks only, first

Before the wrong digit uniform noise I wanted a baseline. The looped network trained on partly solved grids with blanks in them and regular cross-entropy loss. So just normal masked diffusion with a loop.

Cross-entropy is the plainest way to score a guess. For each blank cell the model spreads a bet over the nine digits. The loss is how little of that bet landed on the right one. That's all it looks at.

The only difference from the plain looped model is the training grid. That one always saw the starting puzzle, this one sees the solved puzzle with random cells blanked out.

Every number in this post is the model looping for 64 passes and reading its answer off at the end.

```
Solved                Plain looped     Masked diffusion
                                       + loop
Rating 6-20           64.2%            17.8%
Rating 21-50          72.0%            18.0%
Rating 51-100         83.4%            33.2%
Rating >100           87.2%            48.6%
```

Why the difference, when the only change is the training grid? My guess is that it comes down to practice. The plain looped model spends every training step on the hardest version of a puzzle, the one with nothing filled in. The masked model spends most of its steps on puzzles that are already partly finished for it, and only now and then sees an empty one. There's a second part to it that shows up further down, when I watch what the two do inside the loop.

## then GIDD

Now for GIDD, the paper's version, it changes two things.

The first is the loss. Cross-entropy asks whether the bet landed on the right digit, and asks it the same way of every cell. GIDD's loss comes out of the diffusion math and differs in two ways. It doesn't grade the bet directly: it takes the model's bet, noises it the same way the training grid was noised, and grades how well that matches. And it weighs cells unequally, depending on how noisy the grid is and on whether the cell is showing a blank, a right digit or a wrong one. The idea is that this is what a model has to get right to run the noising backwards step by step, which is how the paper generates.

The second is the noise. GIDD says some of it can be wrong digits instead of blanks. Set that share to zero and it's masked diffusion. Set it to a fifth and you get the uniform noise.

So, the GIDD model with blanks only, and its twin with a fifth of the noise as wrong digits.

```
Solved                GIDD,            GIDD,
                      masked           uniform
Rating 6-20            1.4%            44.2%
Rating 21-50           0.8%            40.6%
Rating 51-100          0.6%            44.8%
Rating >100            0.0%            45.2%
```

Huge improvement! Masked solves almost nothing while the wrong-digit model solves over 40% of every band.

## can it take a guess back?

But solving more puzzles isn't necessarily the same as undoing. So I measured it directly. Let the model solve a puzzle by committing cells, find the cells it got wrong, show it its own finished grid, and see what it does.

(Committing is the method from the earlier posts: write in the cells it's surest of, a few at a time, and keep them. It gives me a finished grid with real mistakes in it to test on.)

Three models: the one-pass GIDD model from post 6, which was trained with uniform noise, and the two looped GIDD models from the table above.

The last row is a separate procedure, the self-correction step from the GIDD paper that post 6 tried. It is run on a finished grid, after the solving is over: let the model change the one cell it most wants to change, and repeat until it stops wanting to. The row is how many more puzzles end up solved.

```
                               Uniform      Masked        Uniform
                               one pass     + loop        + loop
Own mistakes it questions      about 3%     about 2%      17-22%
Own mistakes it fixes          about 1%     under 1%      5-9%
Gain from self-correction      none         none          +1.5 to +5.5
```

Progress!

It's still a long way from being good at it. Less than 10% of its own mistakes get fixed. My guess is that because the model chose that wrong digit itself, if you just show it to the model again it most likely goes "yep, looks good."

For undo to work on its own errors something has to change between the first look and the second. So maybe more of the grid filled in, a contradiction surfacing later, or training that makes it more strongly doubt plausible looking digits.

## is it the uniform noise, or the loss?

But in the last table GIDD changed two things from my baseline, the loss and the noise. And the uniform model has both. So which one did the work?

To separate them I put the uniform noise on the cross-entropy loss. The first column is the baseline from the top of this post.

```
Solved                Cross-entropy,   Cross-entropy,   Plain looped
                      masked + loop    uniform + loop   (no diffusion)
Rating 6-20           17.8%            59.4%            64.2%
Rating 21-50          18.0%            67.4%            72.0%
Rating 51-100         33.2%            72.4%            83.4%
Rating >100           48.6%            73.4%            87.2%
```

Uniform beats masked when the loss is the same, so it is the noise. That is twice now, once under each loss. On the first band it's 1% to 44% with GIDD's loss and 18% to 59% with cross-entropy. Within each pair the loss is identical, so the loss can't be what makes the difference.

The loss matters as well. Hold the noise the same and cross-entropy beats GIDD's loss both times: 18% against 1% for masked, 59% against 44% for uniform. I don't know why. Post 6 had a hint of it. Its GIDD model with blanks only was worse at solving easy puzzles in one go than my older masked model, which was trained with cross-entropy, and I blamed the loss without testing that.

And look at the last column. The plain looped model, with no diffusion in it at all, is still ahead of everything here. I come back to that at the end.

The undo numbers hold up on this pair too: about a fifth of its own mistakes questioned with wrong digits, under 2% without.

## where the taking back happens

The self-correction step is something done to a finished grid, after the solving. It adds five points at most. And every solve rate in this post comes from the model just looping, where that step is never used. So whatever taking back the model does, it has to be happening inside the loop.

I traced the loop pass by pass on the cross-entropy pair, reading off the model's answer after each pass:

```
Rating 6-20                          Masked         Uniform
Cells right after pass 1             44.6%          38.2%
Cells right after pass 4             51.7%          54.1%
Cells right after pass 64            59.4%          77.1%

Wrong at pass 4, right by the end    30.2%          62.7%
Right at pass 4, wrong by the end    13.3%          10.6%
```

The uniform model's first guess is worse. But by the fourth pass the two are level. After that the masked model flattens out and stops moving, while the other one keeps going back over its answer, fixing its early mistakes at twice the rate and losing fewer good cells on the way.

That flattening is the second part of why the masked model does so badly. Its loop stops finding anything new after a few passes.

All of the advantage comes after the first guess. The model is taking guesses back. It does it inside the loop, one pass after another. The paper's self-correction step adds a little on top of that and no more.

Then I ran the same trace on the plain looped model, the one with no diffusion in it and no uniform noise anywhere in its training.

```
Rating 6-20                         Masked        Uniform       Plain looped
Cells right after pass 4            51.7%         54.1%         64.7%
Cells right after pass 64           59.4%         77.1%         80.8%

Wrong at pass 4, right by the end   30.2%         62.7%         54.7%
Right at pass 4, wrong by the end   13.3%         10.6%         4.9%

Still changing in the last quarter  5.8%          15.5%         4.4%
```

It revises about as much as the uniform model: 55% of its early mistakes fixed, against 63%. It breaks half as many good cells. And it comes to rest. In the last quarter of the passes only 4% of its cells are still changing from one pass to the next, against 16% for the uniform model. (In this run, that is. A second training run of the same model did not come to rest, which is in the next post.)

So going back over the answer is not something the uniform noise invents. A looped network with no diffusion in it already does it. What the table shows is what each kind of training does to that. Masked diffusion roughly halves it: 30% of early mistakes fixed, down from 55%. Add uniform noise and it is back, at 63%. I can't tell from this whether the uniform noise protects something the loop would have learned anyway, or teaches it some other way. Either way, with it the model revises, and without it the model mostly doesn't.

The uniform model differs from the plain loop in one way: it never quite comes to rest. One cell in six is still changing at the end. That can go either way. If it is still working, more passes should help, and they do: at 256 passes instead of 64 it goes from 59% to 68% on this band, level with the plain looped model, which barely moves. But a model that keeps changing cells can also change right ones, and it does that too. On easy puzzles it had already solved, it sometimes moves off the answer. Telling it to stop once its answer has held still for a few passes fixes that. I took all this for a cost of the uniform noise. It isn't, and the next post has why.

---

## what I can and can't say

I can say that with a looped network, training on uniform noise beats training on blanks on puzzles that need guessing. Only the models trained on uniform noise repair any of their own mistakes.

I can say how they win. The uniform model's first guess is no better than the masked model's. It wins afterwards, as the loop runs, by going back and fixing about twice as many of its early mistakes.

I can say it isn't a fluke of one training run. I trained both models of the cross-entropy pair a second time. Each landed within a few points of where it was the first time, with the same pattern in the trace, and the gap between them is more than twenty points on every band in these tables.

But I can't say the uniform noise teachs that because a looped network with no diffusion training revises as well.

I also can't say it beats the plain looped model, the one with no diffusion in it. In every table above the plain loop is ahead. Given more passes the uniform model catches up on the middle ratings and stays six to ten points behind on the hardest. The next post splits that by where the puzzles came from, and it changes the picture.

Two training runs each of the cross-entropy pair, one of everything else.

Post 2 bet that a model trained on uniform noise would learn to take a guess back, and that this is what hard puzzles need. Half of that held. Taking guesses back is what hard puzzles need, and inside diffusion the uniform noise are what make it possible. But the loop is where it happens, and the loop can do it without them.

---

von Rütte et al., *Generalized Interpolating Discrete Diffusion*, ICML 2025. [arxiv.org/abs/2503.04482](https://arxiv.org/abs/2503.04482)

Lou, *Sotaku*, 2026. [github.com/chenglou/sotaku](https://github.com/chenglou/sotaku)

All code: [github.com/harry-david-brown](https://github.com/harry-david-brown)
