from . import reasoning


def catalog():
    return reasoning.catalog("physics")


def run(ctx, chain_id):
    return reasoning.run(ctx, chain_id, "physics")


def score(ctx, chain_id, submissions):
    return reasoning.score(ctx, chain_id, submissions, "physics")
