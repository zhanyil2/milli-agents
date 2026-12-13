"""The RL core of milli-agents: environment, episodes, rewards, scoring and trainers.

The step-by-step environment over the replayed market (`env`), one-decision episodes
(`episodes`), the reward library (`rewards`) and the pattern report (`patterns`), what a
language model is asked (`prompts`) and what a policy is shown (`features`), which the agent
runtime uses too, scoring a model on single states and by sequential replay (`scoring`), and
the trainers of a round (`trainers`, which need the extras `rl-llm` or `rl-policy`). It is an
import package of its own so that a training job can use it without the runtime.
"""
