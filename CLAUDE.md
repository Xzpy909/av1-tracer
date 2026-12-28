# Rules for working on this project

## Git
- Commits Claude makes are authored as Claude: `Claude <noreply@anthropic.com>`. They end with a co-author line.
- Whatever the identity: never the owner's real name or personal e-mail.
- Never put session links (`Claude-Session: …` or any other link to a chat or session) in commits, pull requests or anything pushed.

## Privacy: nothing personal in the repository
Applies to code, comments, tests, commit messages, README.md and every other file that is committed or pushed.
- No private information about the owner: real name, personal e-mail, local folder paths, machine details.
- No real names from the owner's library or from real life, real titles, authors, artists, circles, publishers, other real people.
  Use made-up names in tests, comments and examples ("Whiplash", "Moonforge", "Calypso"…), even when a bug was found on a real file.

## Versions
The rules are in docs/development.md. In short:
- Do not change the version number in a normal push. Only do it if the owner asks for a new version.
- If users would notice a change (feature, fix, clearly faster or smaller, anything that breaks), add one short line under "Unreleased" in CHANGELOG.md. Start it with "Breaking:" if they have to change something.
- Every new version gets a new codename, also if only the last number changes (`codename` in Cargo.toml and the title in CHANGELOG.md). The owner chooses it, so suggest a few.
- A release comes with programs for each system. The "Release" workflow builds them and makes a draft (docs/development.md). Publishing it is the owner's step.
- Tags, releases and crates.io are the owner's choice.

## Before pushing
Read through the diff for anything above.
