"""The RL core of milli-agents: environment, episodes, rewards and trainers.

Here so far: the step-by-step environment over the replayed market (`env`) and one-decision
episodes (`episodes`). Rewards and trainers come in later plan steps. It is an import package
of its own so that a training job can use it without the runtime.
"""
