#!/usr/bin/env bash
# Run from the isolated results checkout. Only validated calendar filenames may leave it.
set -euo pipefail
[[ ${SLATE:?missing slate} =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]
[[ $(git branch --show-current) == nba-final-scores ]]
git diff --cached --quiet
for offset in 0 1 2; do
    file="$(date -u -d "$SLATE -$offset days" +%F).json"
    if [[ -f "$file" && ! -L "$file" ]]; then
        git add -- "$file"
    fi
done
if ! git diff --cached --quiet; then
    git -c user.name='github-actions[bot]' \
        -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
        commit -m "Refresh public NBA results through $SLATE"
fi
# A normal push also exercises authentication when the files were already current.
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' \
    push origin HEAD:refs/heads/nba-final-scores
published=$(git ls-remote --exit-code origin refs/heads/nba-final-scores | cut -f1)
[[ "$published" == "$(git rev-parse HEAD)" ]]
echo "Verified results branch at $published"
