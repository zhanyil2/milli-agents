"""Your own RL code for one slot (the `sizing` slot of the sample configuration).

milli-agents will call two functions. This version only checks that the file is
there; the calls themselves arrive with the round controller.

    train(context) -> artifact    learn from a round's episodes and return what to keep
    load(artifact) -> policy      a policy has act(observation) -> action
"""


def train(context):
    raise NotImplementedError("write your training here")


def load(artifact):
    raise NotImplementedError("return an object with act(observation)")
