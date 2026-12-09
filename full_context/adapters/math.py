from . import reasoning


def catalog():
    return reasoning.catalog("math")


def run(ctx, chain_id):
    return reasoning.run(ctx, chain_id, "math")


def score(ctx, chain_id, submissions):
    return reasoning.score(ctx, chain_id, submissions, "math")
