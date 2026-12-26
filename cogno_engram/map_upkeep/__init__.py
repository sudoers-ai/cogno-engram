"""cogno_engram.map_upkeep: looking after a knowledge graph that is already there.

An extraction adds to the graph every day, and nothing it adds ever leaves by itself. This package is
what takes out: the clean-up (:mod:`.cleanup`: simulate, apply, undo), the limit of what each persona
keeps (:mod:`.limit`), the graph's part of erasing a person (:mod:`.purge`), and one person's verdict on
one relation (:mod:`.verdict`). :mod:`.said` is the proof all of them share, :mod:`.preview` a count
that changes nothing and :mod:`.undo_rows` the copy.

It deletes, so one order holds everywhere: the rows that will leave are COPIED, the copy is read back
and compared with the graph, the TRAIL is written, and only then they leave, in one transaction. A copy
or a trail that is absent, or that fails, refuses the change (:class:`UpkeepRefused`); neither has a
switch.

The caller brings the connection to the graph's own tables, the trail and the directory of contacts.
Nothing here opens a database, reads an environment variable or runs by itself. ``docs/MAP_UPKEEP.md``
is the contract."""

from cogno_engram.map_upkeep._common import (
    REFUSALS,
    Connect,
    Trail,
    TrailEntry,
    UndoCopy,
    UpkeepRefused,
)
from cogno_engram.map_upkeep.cleanup import (
    CLEANUP,
    LIMIT,
    PURGE,
    CleanupParts,
    CleanupRules,
    ContactScopes,
    Directory,
    GraphCleanup,
    read_code,
)
from cogno_engram.map_upkeep.limit import LimitRules, Marks, NightlyLimit, trim
from cogno_engram.map_upkeep.preview import Preview
from cogno_engram.map_upkeep.purge import (
    PurgeOutcome,
    purge_contact_edges,
    purge_contact_nodes,
    purge_listed,
)
from cogno_engram.map_upkeep.said import (
    HeardTurns,
    ProofRules,
    SearchName,
    said_filter,
    said_together,
)
from cogno_engram.map_upkeep.undo_rows import UndoRows, expiry_rider
from cogno_engram.map_upkeep.verdict import GraphVerdicts, set_verdict

__all__ = [
    "CLEANUP", "LIMIT", "PURGE", "REFUSALS",
    "CleanupParts", "CleanupRules", "Connect", "ContactScopes", "Directory", "GraphCleanup",
    "GraphVerdicts", "HeardTurns", "LimitRules", "Marks", "NightlyLimit", "Preview", "ProofRules",
    "PurgeOutcome", "SearchName", "Trail", "TrailEntry", "UndoCopy", "UndoRows", "UpkeepRefused",
    "expiry_rider", "purge_contact_edges", "purge_contact_nodes", "purge_listed", "read_code",
    "said_filter", "said_together", "set_verdict", "trim",
]
