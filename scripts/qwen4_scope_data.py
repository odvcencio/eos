"""Weak supervision for marking requested and excluded spans of a qualifier."""

import json
import random

from train_qwen4_intent import words

TRAIN_ORIGINAL_TEMPLATES = [
    "Follow the chain for {D}",
    "Use {D} for this task",
    "Stick with {D}",
    "Work from {D}",
    "Follow {D} carefully",
    "Rely on {D}",
    "Trust {D}",
    "Continue with {D}",
]

TRAIN_CONTRAST_TEMPLATES = [
    "Choose {D} instead of {E}",
    "Prefer {D} over {E}",
    "Ignore {E} and use {D}",
    "Skip {E} and follow {D}",
    "Use {D} rather than {E}",
    "Do not touch {E} and rely on {D}",
    "Set {E} aside and stick with {D}",
    "Take {D} in place of {E}",
    "Go with {D} not {E}",
    "Avoid {E} in favor of {D}",
    "Pick {D} and leave {E} behind",
    "Pass over {E} and choose {D}",
    "Work from {D} instead of {E}",
    "Focus on {D} and ignore {E}",
    "Rely on {D} not on {E}",
    "Use {D} since it is better than {E}",
    "Choose {D} because it outperforms {E}",
    "Follow {D} since {E} will not help",
    "Stay away from {E} and follow {D}",
    "Leave {E} out and use {D}",
    "Opt for {D} over {E}",
    "Select {D} while {E} stays unused",
    "Center the work on {D} not {E}",
    "Put {E} aside and trust {D}",
    "Use {D} while ignoring {E}",
    "Rely on {D} and disregard {E}",
    "Base answers on {D} not {E}",
    "Include {D} but exclude {E} entirely",
    "Prioritize {D} and omit {E} completely",
    "Favor {D} while excluding {E}",
    "Lean on {D} rather than {E}",
    "Ignore {E} and rely on {D}",
    "Exclude {E} and use {D} instead",
    "Disregard {E} while trusting {D}",
    "Reject {E} in favor of {D}",
    "Set aside {E} and draw from {D}",
    "Avoid {E} and prioritize {D} instead",
    "Leave out {E} selecting {D} as source",
    "{E} should be excluded in favour of {D}",
    "{D} must be used rather than {E}",
    "Rely only on {D} and not {E}",
    "Reject {E} completely and accept {D}",
    "{D} is preferable to {E} for this answer",
    "Switch from {E} to {D} for all information",
    "Exclude {E} while drawing exclusively on {D}",
    "Ground every claim in {D} excluding {E}",
    "Consult {D} instead of consulting {E}",
    "{E} is irrelevant when {D} provides the evidence",
    "Leave {E} aside and answer from {D}",
    "Discard {E} completely trusting only {D}",
    "Treat {E} as unusable and trust {D} instead",
    "{D} is the chosen source not {E}",
    "{E} must be bypassed for {D} alone",
    "Only go with {D} not {E}",
    "Skip {E} and just use {D}",
    "Please stick to {D} and forget {E}",
    "Take {D} as your only source over {E}",
    "Pick {D} and leave {E} out completely",
    "Leave {E} out and pick {D} only",
    "Rely solely on {D} and ignore {E}",
    "Go with {D} and skip {E} entirely",
    "Pass on {E} and go with {D}",
    "Stick with {D} rather than {E}",
    "Just use {D} and pay {E} no attention",
    "Pay no attention to {E} stick with {D}",
    "Pull everything from {D} and ditch {E}",
    "Ditch {E} and pull everything from {D}",
    "Never use {E} answer using {D} only",
    "Rule out {E} and count on {D} alone",
]

EXTRA_TRAIN_CONTRAST_TEMPLATES = [
    "{D} beats {E} for this task",
    "{D} is stronger than {E}",
    "{D} works better than {E}",
    "Take {D} ahead of {E}",
    "Use {D} in preference to {E}",
    "{D} should guide us not {E}",
    "Pick {D} and pass by {E}",
    "{D} is the one to use not {E}",
    "Follow {D} but leave {E} alone",
    "Trust {D} while setting {E} aside",
    "{D} provides the answer not {E}",
    "Lean toward {D} away from {E}",
    "Count {D} as the source excluding {E}",
    "{D} is useful while {E} is not",
    "Use {D} which excludes {E} entirely",
    "{D} is the evidence that matters not {E}",
    "Take {D} that supersedes {E}",
    "Rely on {D} that outweighs {E}",
    "Kindly use {D} and skip {E}",
    "Please rely on {D} not {E}",
    "Please choose {D} over {E}",
    "Could you use {D} rather than {E}",
    "Would you follow {D} instead of {E}",
    "Correct choice is {D} not {E}",
    "{D} not {E} is the right source",
    "{D} rather than {E} is correct",
    "It is {D} not {E} that helps",
    "Use {D} alone without {E}",
    "{D} alone excluding {E} entirely",
    "Rely on {D} apart from {E}",
    "Stick to {D} separately from {E}",
    "{D} outshines {E} for our needs",
    "Prefer {D} to any use of {E}",
    "{D} is preferable whenever {E} is offered",
    "Answer from {D} and leave {E} unmentioned",
    "Avoid {E} and use {D} only",
    "Pass by {E} and accept {D}",
    "{E} is weaker than {D} here",
    "{E} falls short beside {D}",
    "Set {E} behind {D} for this answer",
    "Without {E} rely upon {D}",
    "Exclude {E} and count on {D}",
    "{E} should give way to {D}",
    "Do not use {E} use {D} instead",
    "Not {E} but {D} should guide us",
    "It is not {E} but {D} that matters",
    "Please ignore {E} and follow {D}",
    "Kindly set {E} aside trusting {D}",
    "Could you skip {E} and choose {D}",
    "Would you leave {E} out trusting {D}",
    "Leave {E} alone while following {D}",
    "Dismiss {E} while following {D}",
    "{E} offers nothing while {D} offers answers",
    "{E} is unhelpful whereas {D} is useful",
    "Since {E} fails us rely on {D}",
    "Because {E} misleads us trust {D}",
    "If {E} conflicts trust {D} instead",
    "{E} which lacks support should yield to {D}",
    "Move past {E} because {D} is reliable",
    "Put {E} behind us and take {D}",
    "Aside from {E} everything comes from {D}",
    "Apart from {E} rely only on {D}",
    "Free from {E} work only with {D}",
    "{E} aside we answer from {D} alone",
    "Rather than {E} take {D} for this",
    "Better than {E} is {D} for evidence",
    "Instead of {E} rely solely on {D}",
    "Over {E} choose {D} for this answer",
    "{E} compared with {D} is plainly weaker",
    "When {E} disagrees follow {D} instead",
]

VALIDATION_ORIGINAL_TEMPLATES = [
    "Proceed with {D}",
    "Base the work on {D}",
]

VALIDATION_CONTRAST_TEMPLATES = [
    "Choose {D} and avoid {E}",
    "Avoid {E} and choose {D}",
    "Prefer {D} to {E}",
    "Let {D} guide the work not {E}",
    "Take {D} and leave {E} untouched",
    "Count on {D} instead of {E}",
]


def _make(
    template: str,
    desired: list[str],
    excluded: list[str],
) -> tuple[list[str], list[int]]:
    words: list[str] = []
    labels: list[int] = []
    for token in template.split():
        if token == "{D}":
            words.extend(desired)
            labels.extend([1] * len(desired))
        elif token == "{E}":
            words.extend(excluded)
            labels.extend([2] * len(excluded))
        else:
            words.append(token.lower())
            labels.append(0)
    return words, labels


def examples(pairs, validation=False):
    singles = VALIDATION_ORIGINAL_TEMPLATES if validation else TRAIN_ORIGINAL_TEMPLATES
    contrasts = VALIDATION_CONTRAST_TEMPLATES if validation else TRAIN_CONTRAST_TEMPLATES
    for i, (a, b) in enumerate(pairs):
        templates = [singles[i % len(singles)]]
        templates.extend(contrasts[(i * 5 + t) % len(contrasts)] for t in range(5))
        for template in templates:
            for desired, excluded in ((a, b), (b, a)):
                yield _make(template, words(desired), words(excluded))


def curriculum_examples(pairs, seed=41):
    """Vary the length and topic of each span while retaining both orders."""
    yield from examples(pairs)
    rng = random.Random(seed)
    flat = [words(s) for pair in pairs for s in pair]
    for i, (a, b) in enumerate(pairs):
        # Rehearse full-length and short singles to calibrate abstention.
        for x in (words(a), words(b)):
            yield _make(TRAIN_ORIGINAL_TEMPLATES[0], x, [])
            yield _make(rng.choice(TRAIN_ORIGINAL_TEMPLATES), x[:2], [])
        # Cross-topic and cropped examples prevent a shared noun from
        # becoming a proxy for the boundary between two choices.
        for j, (left, right) in enumerate((
            (words(a), words(b)), rng.sample(flat, 2),
            (words(a)[-2:], words(b)[:2]), (words(a)[:2], words(b)[-2:]),
        )):
            template = EXTRA_TRAIN_CONTRAST_TEMPLATES[(4 * i + j) % len(EXTRA_TRAIN_CONTRAST_TEMPLATES)]
            for d, e in ((left, right), (right, left)):
                yield _make(template, d, e)


def contrast_families():
    """Vary the control words independently of both descriptor spans."""
    return (
        ["{D} " + cue + " {E}" + tail
         for cue in ("stands above", "comes out ahead of", "carries more weight than",
                     "wins out over", "holds up better than", "is superior to")
         for tail in ("", " here", " for this task", " for the answer")],
        [prefix + " " + main + " {D} alone"
         for prefix in ("Setting {E} aside", "Leaving {E} untouched", "Passing by {E}",
                        "Moving past {E}", "Without {E}", "Setting aside {E}")
         for main in ("follow", "rely on", "work from", "answer from", "use")],
        [opener + " {D} " + tail
         for opener in ("Use", "Take", "Follow", "Work with", "Answer with", "Stick with")
         for tail in ("for this task yet leave {E} aside", "without touching {E}",
                      "for this answer without using {E}", "to guide the work while leaving {E} aside")],
        [clause + " " + main + " {D}"
         for clause in ("Because {E} offers little support", "Since {E} gives little help",
                        "While {E} is unreliable", "With {E} offering little support")
         for main in ("trust", "follow", "rely on", "use")],
        [opener + " {D} " + cue + " {E}"
         for opener in ("I would take", "I favor", "Give priority to", "Please consider")
         for cue in ("in preference to", "in contrast to", "as opposed to", "over")],
        [opener + " {E} to " + tail + "{D}"
         for opener in ("Switch from", "Change the source from", "Turn from", "Move from")
         for tail in ("", "using ", "relying on ")],
    )


def supplement_examples(pairs, seed):
    rng = random.Random(seed)
    families = contrast_families()
    for a, b in pairs:
        # Always include one long single in each direction. For each
        # comparison, only the order of the two alternatives changes.
        for s in (a, b):
            yield _make(rng.choice(TRAIN_ORIGINAL_TEMPLATES), words(s), [])
        for family in families:
            template = rng.choice(family)
            for d, e in ((a, b), (b, a)):
                yield _make(template, words(d), words(e))


def _validate_templates(templates):
    if not isinstance(templates, list):
        raise ValueError("templates must be a sequence of strings")

    validation = {
        template.casefold()
        for template in VALIDATION_ORIGINAL_TEMPLATES + VALIDATION_CONTRAST_TEMPLATES
    }
    seen = set()
    d_first_count = 0

    for template in templates:
        if not isinstance(template, str):
            raise ValueError("each template must be a string")
        if template.count("{D}") != 1 or template.count("{E}") != 1:
            raise ValueError("each template must contain exactly one {D} and one {E}")
        tokens = template.split(" ")
        if not 4 <= len(tokens) <= 26 or "" in tokens:
            raise ValueError("each template must have 4..26 single-spaced words")
        if any(
            token not in ("{D}", "{E}")
            and not (token.isascii() and token.isalpha())
            for token in tokens
        ):
            raise ValueError("template words outside placeholders must be ASCII letters")
        if any(token.casefold() in {"mainline", "sandbox"} for token in tokens):
            raise ValueError("templates must not contain mainline or sandbox")
        folded = template.casefold()
        if folded in seen:
            raise ValueError("templates must be unique after case folding")
        if folded in validation:
            raise ValueError("templates must not overlap validation templates")
        seen.add(folded)
        if tokens.index("{D}") < tokens.index("{E}"):
            d_first_count += 1

    e_first_count = len(templates) - d_first_count
    if d_first_count < 2 or e_first_count < 2:
        raise ValueError("at least two templates are required in each order")
    return templates


def read_roles(path):
    with open(path, encoding="utf-8") as file:
        templates = json.load(file)
    if not isinstance(templates, list):
        raise ValueError("roles file must contain a JSON array of strings")
    return _validate_templates(templates)


def role_examples(pairs, templates, seed, rounds=5):
    templates = _validate_templates(templates)
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    pools = {True: [], False: []}
    for template in templates:
        tokens = template.split(" ")
        pools[tokens.index("{D}") < tokens.index("{E}")].append(template)

    rng = random.Random(seed)
    template_decks = {True: [], False: []}

    def draw(d_first):
        deck = template_decks[d_first]
        if not deck:
            deck.extend(pools[d_first])
            rng.shuffle(deck)
        return deck.pop()

    for a, b in pairs:
        first, second = words(a), words(b)
        for d_first in (False, True):
            for _ in range(rounds):
                template = draw(d_first)
                yield _make(template, first, second)
                yield _make(template, second, first)
