import os

# Mem0 creates its telemetry client when ``mem0`` is first imported, so it has to be disabled
# before the test modules import it.
os.environ["MEM0_TELEMETRY"] = "False"
