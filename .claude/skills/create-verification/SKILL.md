---
name: create-verification
description: Seed MLflow's empty feature map with its first user-facing features, each proven live on master. Use for /create-verification to bootstrap the map. After that, the map changes as its README's "Changing the map" section describes.
disable-model-invocation: true
---

# Seed the feature map

Write feature files for the [feature-verify](../feature-verify/SKILL.md) skill. Each file is a
recipe that a future agent will read cold, mid-task, without having seen the feature. Follow
every rule in [the feature map](../feature-verify/features/README.md), especially the feature
entry contract.

## 1. Choose the features

Work on an up-to-date checkout of master. If the map already lists features, stop and point the user
at "Changing the map" in the map's README. When the user names features, start there. Otherwise,
pick the top 3 to 5 user-facing features from UI routes, REST endpoints, CLI commands, and the docs.
Prefer features that changes touch often.

## 2. Interview the code, not the user

For each feature, answer these from the repository, and ask the user only what you can't
observe:

- **Entry points.** Every way a user reaches it: UI route, REST endpoint, CLI command, SDK call.
- **Paths.** The repository path prefixes whose changes affect it, for the `paths` front matter.
- **State.** The data it needs and the shortest real way to create it, such as an SDK script
  or REST calls against a fresh server.
- **Proof.** The observable result that shows each sub-feature works, and a second view that
  confirms any mutation.
- **Traps.** Debounces, caches, feature flags, theme or locale effects, and optional
  dependencies.

## 3. Write the entries

Write one `<feature-id>.md` per feature following the feature entry contract, and list each under
Features in the map's README as `- [<Title>](./<feature-id>.md): <one line>`. Use real commands,
routes, and accessible names from this repository, never placeholders. Generalized tool use —
the harness's flags, sessions, and init scripts — belongs in the map's Driving conventions or in
a script the skill ships, and entries call it, never inline. Feature-specific detail stays in the
entry even when it repeats. For an incident check, follow the incident format under "Changing
the map" in the README.

## 4. Prove every entry on master

Run each new feature file's checks end to end as the feature-verify skill describes: launch,
doctor, drive every sub-feature, capture evidence, clean up. Fix any step that fails and rerun
it. Never weaken a check to make it pass. A check that fails on master because the product is
broken is a product bug: report it to the user and leave it out of the map. Leave out any
sub-feature you couldn't run, such as UI checks when the frontend won't start, and tell the user,
because `last_proven` vouches for every check in the file. Then set `last_proven` to the master
commit you proved on and run:

```bash
uv run .claude/skills/feature-verify/scripts/feature_map.py validate
```

## 5. Hand off

Summarize the features added, the evidence for each, and anything you couldn't prove. Ask the
user before committing or opening a PR. Commits need DCO sign-off (`git commit -s`). Point the
user at "Changing the map" in the map's README for how the map changes from now on.
