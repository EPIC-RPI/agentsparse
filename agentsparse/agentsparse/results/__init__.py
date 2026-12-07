"""Evidence records: every number a study reports (docs/contracts/results.md).

```python
from agentsparse import results
rec = results.record(study_dir, link="cost", tier="route_fpga", metrics={"lut": 7409},
                     tools={"vivado": "2023.2.2"}, params={"K": 32})
results.append(study_dir, rec)
rows = results.load(study_dir)
print(results.table(results.vs_baseline(rows, "lut", tier="route_fpga")))
```
"""

from . import conventions
from .query import (
    KINDS,
    MODEL_PARAMS,
    clock_of,
    default_columns,
    fidelity,
    fidelity_summary,
    kind_of,
    point_key,
    projection_key,
    select,
    table,
    value,
    vs_baseline,
)
from .records import DEFAULT_UNITS, RECORDS_FILE, append, load, record, records_path, source
from .retracts import (
    active,
    is_migration,
    is_retraction,
    is_supersession,
    migrated_from,
    resolve,
    retract,
    retracted_by,
    retractions,
    supersede,
    superseded,
    where,
    withdrawn,
)
from .validate import REQUIRED, RecordError, enum, problems, schema, validate

__all__ = [
    "DEFAULT_UNITS",
    "KINDS",
    "MODEL_PARAMS",
    "RECORDS_FILE",
    "REQUIRED",
    "RecordError",
    "active",
    "append",
    "clock_of",
    "conventions",
    "default_columns",
    "enum",
    "fidelity",
    "fidelity_summary",
    "is_migration",
    "is_retraction",
    "is_supersession",
    "kind_of",
    "load",
    "migrated_from",
    "point_key",
    "problems",
    "projection_key",
    "record",
    "records_path",
    "resolve",
    "retract",
    "retracted_by",
    "retractions",
    "schema",
    "select",
    "source",
    "supersede",
    "superseded",
    "table",
    "validate",
    "value",
    "vs_baseline",
    "where",
    "withdrawn",
]
