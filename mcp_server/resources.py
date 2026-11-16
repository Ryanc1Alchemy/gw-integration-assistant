"""Read-only reference material the assistant can look up.

Resources, unlike tools, cannot change anything. These two are served exactly as the trainer
supplied them: the glossary file byte for byte, and the ActivityCreate schema as it appears in
the trainer's OpenAPI file. The schema is guidance for drafting; the rules are enforced by the
``validate_activity`` tool, not by this resource.
"""

import json

from fastmcp import FastMCP

from data_pack.loaders import DATA_DIR, load_openapi

GLOSSARY_URI = "claimcenter://glossary"
ACTIVITY_SCHEMA_URI = "claimcenter://schemas/activity-create"


def register_resources(mcp: FastMCP) -> None:
    """Add the glossary and the activity schema to the server as read-only resources."""

    @mcp.resource(
        GLOSSARY_URI,
        name="glossary",
        description=(
            "The trainer's glossary of ClaimCenter terms (claim, activity, adjuster, activityType, "
            "X-GW-Release and more). Read it to explain a term in the trainer's own words."
        ),
        mime_type="text/markdown",
    )
    def glossary() -> str:
        # Read the bytes and decode them, so the text is exactly as supplied (including line endings).
        return (DATA_DIR / "glossary.md").read_bytes().decode("utf-8")

    @mcp.resource(
        ACTIVITY_SCHEMA_URI,
        name="activity_create_schema",
        description=(
            "The trainer's JSON schema for creating an activity: the fields allowed, which are "
            "required, the allowed values and the length limits. Read it before drafting an "
            "activity so you do not invent fields. It is guidance only: always call "
            "validate_activity, which is the authority."
        ),
        mime_type="application/json",
    )
    def activity_create_schema() -> str:
        schema = load_openapi()["components"]["schemas"]["ActivityCreate"]
        return json.dumps(schema, indent=2)
