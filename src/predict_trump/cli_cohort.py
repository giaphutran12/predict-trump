from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .cli_common import (
    add_leaf_common_flags,
    default_constitution_path,
    load_json_object,
    workspace,
)
from .cohort import ShadowCohort, fixture_status, load_constitution
from .contracts import OperatorError, terminal_receipt


def shadow_init(args: argparse.Namespace) -> dict[str, Any]:
    cohort = ShadowCohort(workspace(args))
    manifest = load_json_object(args.manifest)
    constitution = load_constitution(args.constitution)
    state = cohort.init(manifest=manifest, constitution=constitution)
    return terminal_receipt(
        run_id=state["cohort_id"],
        status="complete",
        receipt_path=cohort.state_path,
        next_command="predict-trump cohort poll --scheduled-cutoff <UTC> --fixture <path>",
        details={"cohort": state},
    )


def cohort_poll(args: argparse.Namespace) -> dict[str, Any]:
    fixture = None
    if args.fixture:
        fixture_path = args.fixture / "poll.json" if args.fixture.is_dir() else args.fixture
        fixture = load_json_object(fixture_path)
    cohort = ShadowCohort(workspace(args))
    poll = cohort.poll(fixture, scheduled_cutoff=args.scheduled_cutoff)
    return terminal_receipt(
        run_id=poll["cohort_id"],
        status=poll["status"],
        receipt_path=poll.get("poll_path"),
        next_command="predict-trump cohort status",
        details={"poll": poll},
    )


def cohort_status(args: argparse.Namespace) -> dict[str, Any]:
    if args.fixture:
        return fixture_status(args.fixture)
    cohort = ShadowCohort(workspace(args))
    state = cohort.status()
    return terminal_receipt(
        run_id=state["cohort_id"],
        status=state["status"],
        receipt_path=cohort.state_path,
        next_command="predict-trump cohort poll --scheduled-cutoff <UTC> --fixture <path>",
        details={"cohort": state},
    )


def freeze_model(args: argparse.Namespace) -> dict[str, Any]:
    cohort = ShadowCohort(workspace(args))
    result = cohort.freeze_model(load_json_object(args.manifest))
    return terminal_receipt(
        run_id=cohort.status()["cohort_id"],
        status="complete",
        receipt_path=result["path"],
        next_command=None,
        details={"freeze": result},
    )


def record_outcomes(args: argparse.Namespace) -> dict[str, Any]:
    payload = load_json_object(args.input)
    rows = payload.get("outcomes")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise TypeError("outcome input must contain an outcomes array of objects")
    result = ShadowCohort(workspace(args)).record_outcomes(rows)
    return terminal_receipt(
        run_id=result["cohort_id"],
        status="complete",
        receipt_path=result["outcome_path"],
        next_command="predict-trump cohort status",
        details=result,
    )


def scored_open(args: argparse.Namespace) -> dict[str, Any]:
    del args
    raise OperatorError(
        error_code="SCORED_COHORT_FORBIDDEN",
        problem="scored cohort enrollment is outside this release",
        cause="T0 through T5 authorize shadow collection only",
        fix="retain the shadow cohort until the project owner authorizes Release 2.5",
        exit_code=3,
        retryable=False,
    )


def cohort_score(args: argparse.Namespace) -> dict[str, Any]:
    del args
    raise OperatorError(
        error_code="SCORED_COHORT_FORBIDDEN",
        problem="cohort scoring is outside this release",
        cause="no scored cohort may be enrolled by T0 through T5",
        fix="use evaluation ablate for the frozen offline development comparison",
        exit_code=3,
        retryable=False,
    )


def register_cohort(subparsers: Any) -> None:
    cohort = subparsers.add_parser("cohort", help="operate the one-shot shadow cohort lifecycle")
    commands = cohort.add_subparsers(dest="cohort_command", required=True)
    shadow = commands.add_parser("shadow", help="initialize the non-scored shadow cohort")
    shadow_commands = shadow.add_subparsers(dest="shadow_command", required=True)
    init = shadow_commands.add_parser("init", help="initialize shadow state from a manifest")
    init.add_argument("--manifest", type=Path, required=True)
    init.add_argument("--constitution", type=Path, default=default_constitution_path())
    add_leaf_common_flags(init)
    init.set_defaults(handler=shadow_init)

    poll = commands.add_parser("poll", help="run one idempotent shadow poll")
    poll.add_argument("--scheduled-cutoff", required=True)
    poll.add_argument("--fixture", type=Path)
    add_leaf_common_flags(poll)
    poll.set_defaults(handler=cohort_poll)

    status = commands.add_parser("status", help="read cohort status without mutation")
    status.add_argument("--fixture", type=Path)
    add_leaf_common_flags(status)
    status.set_defaults(handler=cohort_status)

    freeze = commands.add_parser("freeze-model", help="freeze all model and artifact hashes")
    freeze.add_argument("--manifest", type=Path, required=True)
    add_leaf_common_flags(freeze)
    freeze.set_defaults(handler=freeze_model)

    outcomes = commands.add_parser(
        "record-outcomes", help="persist authoritative outcome joins without scoring"
    )
    outcomes.add_argument("--input", type=Path, required=True)
    add_leaf_common_flags(outcomes)
    outcomes.set_defaults(handler=record_outcomes)

    scored = commands.add_parser("scored", help="scored enrollment policy gate")
    scored_commands = scored.add_subparsers(dest="scored_command", required=True)
    open_parser = scored_commands.add_parser("open", help="attempt scored enrollment")
    add_leaf_common_flags(open_parser)
    open_parser.set_defaults(handler=scored_open)

    score = commands.add_parser("score", help="score a future authorized cohort")
    add_leaf_common_flags(score)
    score.set_defaults(handler=cohort_score)
