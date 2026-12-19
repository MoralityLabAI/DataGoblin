"""Public development fixtures and externally seeded evaluation cohorts."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from datagoblin.hashing import sha256_json

from .language import DOMAINS, Expr, Signature, inputs, semantic_id, type_of
from .verify import reference


def op(name, *args):
    return Expr(name, args)


X, Y, Z = Expr(0), Expr(1), Expr(2)

# (type signature, calibration motifs, development targets, evaluation targets, fixed library)
SPECS = {
    "boolean": (
        ("bit bit bit", "bit"),
        (op("xor", op("and", X, Y), Z), op("xor", op("and", Y, Z), X)),
        (op("and", X, op("xor", Y, Z)),),
        (op("xor", op("and", X, Z), Y), op("not", op("and", op("not", X), op("not", Y))),
         op("xor", X, Y), op("xor", op("and", X, Y), op("and", X, Z))),
        op("not", op("and", op("not", X), op("not", Y))),
    ),
    "field": (
        ("field field", "field"),
        (op("add", op("mul", X, X), Y), op("add", op("mul", Y, Y), X)),
        (op("mul", op("add", X, Y), X),),
        (op("add", op("mul", X, X), op("neg", Y)), op("mul", X, Y),
         op("neg", op("add", X, Y)), op("add", op("mul", X, Y), op("mul", Y, Y))),
        op("mul", X, X),
    ),
    "graph": (
        ("graph", "graph"),
        (op("union", X, op("reverse", X)), op("intersect", X, op("reverse", X))),
        (op("union", X, op("square", X)),),
        (op("square", op("union", X, op("reverse", X))), op("reverse", X),
         op("union", op("reverse", X), op("square", X)), op("square", op("square", X))),
        op("union", X, op("reverse", X)),
    ),
    "pointer": (
        ("pointer node", "node"),
        (op("follow", X, op("follow", X, Y)), op("follow", X, op("follow", X, op("rotate", Y)))),
        (op("rotate", op("follow", X, Y)),),
        (op("follow", X, op("follow", X, op("follow", X, Y))), op("follow", X, Y),
         op("rotate", op("rotate", op("follow", X, Y))), op("rotate", op("follow", X, op("follow", X, Y)))),
        op("follow", X, op("follow", X, Y)),
    ),
    "transducer": (
        ("machine word", "word"),
        (), (),
        (op("run", X, op("run", X, Y)), op("run", X, Y), op("invert", op("run", X, Y)),
         op("run", X, op("shift", Y))),
        op("run", X, op("run", X, Y)),
    ),
    "boundary": (
        ("mask mask", "bit"),
        (op("parity", op("cut", X, Y)), op("parity", op("cut", X, op("flip", Y)))),
        (op("parity", op("join", X, Y)),),
        (op("parity", op("cut", op("flip", X), Y)), op("parity", Y),
         op("parity", op("cut", op("join", X, Y), Y)), op("parity", op("flip", op("cut", X, Y)))),
        op("parity", op("cut", X, Y)),
    ),
    "storyworld": (
        ("story", "bit"),
        (op("visited", op("pass", op("unlock", X))), op("visited", op("pass", X))),
        (op("visited", op("unlock", X)),),
        (op("visited", op("pass", op("unlock", op("collect", X)))), op("visited", X),
         op("visited", op("pass", op("collect", X))), op("visited", op("unlock", op("pass", X)))),
        op("pass", op("unlock", X)),
    ),
}

CONTROLS = ("held_out_composition", "motif_free", "incomplete_vocabulary", "distribution_shift")


@dataclass(frozen=True)
class World:
    domain: str
    signature: Signature
    target: Expr
    split: str
    control: str
    seed: int

    @property
    def world_id(self):
        return sha256_json([self.domain, self.split, self.control, self.seed, self.identity])[:24]

    @property
    def identity(self):
        return semantic_id(self.domain, self.signature, (reference(self.target, row, {})
                                                          for row in inputs(self.signature)))

    def public(self):
        vocab = list(DOMAINS[self.domain])
        if self.control == "incomplete_vocabulary":
            vocab = vocab[:-1] if self.domain == "storyworld" else vocab[1:]
        return {"domain": self.domain, "signature": self.signature.json(), "primitives": vocab,
                "source_hint": "favor_fixed_operator" if self.control == "misleading_hint" else None}

    def observations(self, count):
        pool = list(inputs(self.signature))
        Random(self.seed).shuffle(pool)
        if self.control == "distribution_shift":
            pool.sort(key=lambda row: row[0] != 0)
        return tuple((row, reference(self.target, row, {})) for row in pool[:count])


def make_worlds(split, seeds, maximum=None):
    index = {"train": 1, "development": 2, "smoke_eval": 3}[split]
    worlds = []
    for seed in seeds:
        for domain, spec in SPECS.items():
            types, output = spec[0]
            sig = Signature(tuple(types.split()), output)
            for offset, target in enumerate(spec[index]):
                control = CONTROLS[offset % len(CONTROLS)] if index == 3 else "standard"
                offsets = (control, "misleading_hint") if index == 3 and offset == 0 else (control,)
                for environment in offsets:
                    world = World(domain, sig, target, split, environment, seed)
                    if type_of(target, sig.inputs, DOMAINS[domain]) != sig.output:
                        raise ValueError("fixture type mismatch")
                    worlds.append(world)
    if maximum is not None:
        Random(seeds[0]).shuffle(worlds)
        return worlds[:maximum]
    return worlds


def private_worlds(document):
    """Load steward-provided worlds. Generated targets remain in evaluation custody."""
    from .language import parse

    if set(document) != {"schema", "worlds"} or document["schema"] != "ci13-confirmation-v1":
        raise ValueError("invalid confirmation document")
    result = []
    for item in document["worlds"]:
        types, output = SPECS[item["domain"]][0]
        sig = Signature(tuple(types.split()), output)
        ast = parse(item["target"])
        if type_of(ast, sig.inputs, DOMAINS[item["domain"]]) != output:
            raise ValueError("confirmation target type mismatch")
        if item["control"] not in (*CONTROLS, "standard", "misleading_hint") or type(item["seed"]) is not int:
            raise ValueError("confirmation control or seed")
        result.append(World(item["domain"], sig, ast, "confirmation", item["control"], item["seed"]))
    if len({w.world_id for w in result}) != len(result):
        raise ValueError("duplicate confirmation world")
    return result
