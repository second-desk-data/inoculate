# INOCULATE: an interference forecasting API for continual learning

## The problem

Catastrophic forgetting is one of the oldest unsolved problems in AI
science. A neural network trained on a new task erodes what it learned
on earlier tasks, sometimes almost to nothing. Brains do not work this
way; they keep learning for a lifetime. Models mostly cannot, which is
why serious AI systems ship frozen and are replaced wholesale instead
of being taught. The known defenses each give something up. Freezing
or penalizing important weights (methods in the EWC family) slows
learning down. Rehearsal, mixing old examples into new training, works
but spends its small memory budget blindly: the examples are kept at
random, or by simple recency, with no idea which memories the new
lesson is actually about to damage.

## The idea

Forecast the collision, then vaccinate against it.

Before training on new data, score every old memory by predicted
interference. A training step moves the model along the negative
gradient of the new batch. To first order, the loss of an old example
changes by the dot product of its own gradient with that move. When
the two gradients point against each other, the step will raise the
old loss. That memory is threatened, measurably, before any damage is
done. The rehearsal dose is built from the most threatened memories,
at the same small budget a random rehearsal would get.

It is an immune system pattern applied to machine memory: do not
store everything, do not rehearse blindly, identify the specific
threat and administer a small targeted dose in advance.

## The method, including what failed first

The shipped method has three parts, and the first two exist because
simpler versions lost.

1. Gradient conflict scoring. Score of an old example is the negated
   dot product of its per example gradient with the mean gradient of
   the new batch. A probe scorer, which takes one real gradient step
   on the new batch and measures the actual loss rise per old example,
   agrees with the forecast on constructed cases and in spot checks,
   so the cheap forecast is the one used.

2. Per class coverage. The first prototype picked the pure top budget
   by conflict score and lost to random rehearsal, 0.634 against
   0.747 mean retention. The dose was concentrating on the single most
   threatened class and leaving the rest undefended. Splitting the
   budget across the classes in the pool, most threatened first inside
   each class, fixed the concentration failure. One shot selection
   with coverage reached 0.749, level with random.

3. Booster doses. The decisive change. A forecast is made against the
   model's current state, and training moves the model, so the threat
   moves too. Re-forecasting and re-picking the dose every 10 epochs
   of new training lifted retention to 0.950. Crucially, refreshed
   random controls were run as well: redrawing a random dose on the
   same schedule reached 0.905, and random with per class coverage
   reached 0.922. The interference forecast still beat the strongest
   random control at the same budget, so the gain is not only the
   refresh schedule. The scoring itself is doing work.

Selection therefore exposes a simple contract, implemented in
server.py: send the new batch and a memory pool, get back the dose,
and call again as training proceeds.

## The experiment

A numpy MLP, one hidden layer of 64 units, 10 outputs, trained with
full batch Adam. Task A is five Gaussian cluster classes in a 20
dimensional input space. Task B is five different cluster classes in
the same space, drawn with heavy overlap so the tasks genuinely
interfere. Per seed: train on A (500 examples), record A test
accuracy, then train on B (500 examples, 60 epochs) under each arm and
measure A retention on held out A data and B accuracy on held out B
data. The rehearsal buffer mixed into B training never exceeds 25 old
examples in any arm. Five seeds.

A accuracy before B training, mean across seeds: 0.977.

### Retention per seed (A accuracy after B training)

| seed | naive | random | inoculated one shot | random refreshed | random per class refreshed | inoculated |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.425 | 0.720 | 0.775 | 0.935 | 0.970 | 0.980 |
| 1 | 0.425 | 0.655 | 0.595 | 0.810 | 0.805 | 0.870 |
| 2 | 0.445 | 0.690 | 0.690 | 0.915 | 0.940 | 0.970 |
| 3 | 0.620 | 0.875 | 0.905 | 0.965 | 0.980 | 0.985 |
| 4 | 0.350 | 0.795 | 0.780 | 0.900 | 0.915 | 0.945 |

### Means across the five seeds

| arm | A retention | B accuracy |
| --- | --- | --- |
| naive | 0.453 (std 0.090) | 0.980 (std 0.018) |
| random | 0.747 (std 0.079) | 0.977 (std 0.017) |
| inoculated one shot | 0.749 (std 0.103) | 0.974 (std 0.020) |
| random refreshed | 0.905 (std 0.052) | 0.981 (std 0.014) |
| random per class refreshed | 0.922 (std 0.063) | 0.977 (std 0.011) |
| inoculated | 0.950 (std 0.042) | 0.976 (std 0.012) |

The win condition was that the inoculated arm beat random rehearsal
on A retention at the same budget without giving up B accuracy. It is
met: 0.950 against 0.747, with B accuracy 0.976 against 0.977. The
inoculated arm also beat both refreshed random controls on every
seed, and it has the lowest spread of any rehearsal arm.

## The API

server.py exposes GET /health and POST /inoculate on the Python
standard library, no framework. The request carries the old pool, the
new batch, and a budget. The response carries the selected indices,
their interference scores, and the applied budget. A demo mode runs
the naive, random, and inoculated arms on the caller's own data with
an internal split and returns measured retention per arm. The full
contract is in README.md. The intended production shape is a training
loop that calls the endpoint before a round of training and again
every few rounds, mixing each returned dose into the new data.

Tests: 8 of 8 pass. They cover the constructed threat case (a memory
sitting on ground the new batch is about to claim scores higher than
a safe memory, under both the forecast and the probe scorer, and a
budget of one picks the threatened memory), exact budget respect in
both selectors including per class coverage, and the live endpoint
shape for health, dose, and demo mode.

## Honest limits

This is a small synthetic demonstration, not proof at LLM scale. The
model is a one hidden layer MLP on Gaussian clusters with 20 features
and 500 training examples per task. Nothing here shows the effect
survives deep networks, real data distributions, or many task
sequences, and standard continual learning benchmarks (split and
permuted image tasks, sequential fine tuning of a language model)
remain untested. Two further caveats matter. First, refreshed arms
may draw fresh examples from the pool over time while the buffer in
the mix never exceeds budget; that matches the API deployment model,
where the pool stays available and the loop calls for new doses, but
under a hard rule that total distinct old examples across all of
training may never exceed budget, only the fixed dose arms apply, and
there the method ties random rather than beating it. Second, exact
per example gradients are affordable here and expensive at scale. A
production version would need approximations: last layer gradients,
low dimensional gradient sketches, or scoring on sampled sub batches,
each of which could weaken the forecast. What would be needed to test
this properly at scale is a real framework implementation with those
approximations, benchmark suites with many task orders, and
comparison against weight protection and gradient episodic memory
baselines, none of which is claimed here.
