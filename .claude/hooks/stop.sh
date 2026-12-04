#!/usr/bin/env bash
set -euo pipefail

jq '
  select(.stop_hook_active != true)
  | [
      ((.background_tasks // []) | select(length > 0)
       | "Active background tasks remain. Before finishing, use TaskStop to clean up unneeded tasks. Tasks: "
         + (map({id, type, status, description}) | tojson)),
      (select(any(.session_crons[]?; .recurring == false))
       | "If your work is complete and you set a fallback with ScheduleWakeup, cancel it with ScheduleWakeup({stop: true}).")
    ]
  | select(length > 0)
  | {decision: "block", reason: join("\n")}
'
